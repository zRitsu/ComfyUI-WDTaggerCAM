"""ComfyUI node definitions for ComfyUI-WDTaggerCAM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageOps
import torch

from . import server_routes, tagger_engine

OVERLAY_MODE_CHOICES = [
    "both",
    "tint",
    "boxes",
    "heatmap_box",
    "heatmap",
    "all_boxes",
    "none",
]


def _parse_tagger_state(raw_state: Any) -> dict[str, Any]:
    if isinstance(raw_state, dict):
        return dict(raw_state)
    text = str(raw_state or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _parse_csv_tag_keys(raw_csv: str) -> set[str]:
    out: set[str] = set()
    for part in str(raw_csv or "").split(","):
        key = tagger_engine.normalize_tag_key(part)
        if key:
            out.add(key)
    return out


def _parse_csv_tag_key_list(raw_csv: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for part in str(raw_csv or "").split(","):
        key = tagger_engine.normalize_tag_key(part)
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _tensor_frame0_to_pil(image_tensor: Any) -> Image.Image | None:
    if image_tensor is None:
        return None
    if isinstance(image_tensor, torch.Tensor):
        arr = image_tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(image_tensor)
    if arr.ndim == 4:
        if arr.shape[0] <= 0:
            return None
        arr = arr[0]
    if arr.ndim != 3:
        return None
    arr_u8 = np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)
    if arr_u8.shape[2] == 1:
        arr_u8 = np.repeat(arr_u8, 3, axis=2)
    elif arr_u8.shape[2] >= 4:
        rgba = Image.fromarray(arr_u8[:, :, :4], mode="RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return Image.fromarray(arr_u8[:, :, :3], mode="RGB")


def _pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    rgb = pil_img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).to(torch.float32)


def _match_predictions_by_keys(
    predictions: list[tagger_engine.TagPrediction], target_keys: list[str]
) -> list[int]:
    if not target_keys:
        return []
    by_norm: dict[str, int] = {}
    for pred in predictions:
        raw_k = tagger_engine.normalize_tag_key(pred.raw_name)
        fmt_k = tagger_engine.normalize_tag_key(pred.formatted_name(replace_underscores=True))
        if raw_k and raw_k not in by_norm:
            by_norm[raw_k] = pred.index
        if fmt_k and fmt_k not in by_norm:
            by_norm[fmt_k] = pred.index

    matched: list[int] = []
    seen: set[int] = set()
    for key in target_keys:
        idx = by_norm.get(key)
        if idx is not None and idx not in seen:
            seen.add(idx)
            matched.append(idx)
    return matched


class WDTaggerCAMNode:
    """Interactive WD Tagger v3 with spatial CAM heatmaps, boxes, point inspection, and outputs."""

    CATEGORY = "WD Tagger CAM"
    DESCRIPTION = (
        "Interactive WD Tagger v3 with spatial CAM heatmaps, region boxes, "
        "point inspection, tag curation, and CAM mask/overlay outputs."
    )
    SEARCH_ALIASES = [
        "wd tagger",
        "tagger",
        "cam",
        "heatmap",
        "danbooru",
        "booru",
        "image tags",
        "mask",
    ]
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": (
                    list(tagger_engine.TAGGER_MODELS.keys()),
                    {
                        "default": tagger_engine.DEFAULT_TAGGER_MODEL,
                        "tooltip": "WD Tagger v3 backbone used for tagging and spatial CAM extraction.",
                    },
                ),
                "general_threshold": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.10,
                        "max": 0.95,
                        "step": 0.01,
                        "tooltip": "Minimum confidence score for general Danbooru tags.",
                    },
                ),
                "character_threshold": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.10,
                        "max": 0.98,
                        "step": 0.01,
                        "tooltip": "Minimum confidence score for character tags.",
                    },
                ),
                "replace_underscores": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Replace underscores with spaces in output tags (preserving kaomoji).",
                    },
                ),
                "include_characters": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include character tags above character_threshold in outputs.",
                    },
                ),
                "overlay_mode": (
                    OVERLAY_MODE_CHOICES,
                    {
                        "default": "both",
                        "tooltip": "Spatial visualization style rendered on overlay_image and in the CAM inspector.",
                    },
                ),
                "overlay_opacity": (
                    "FLOAT",
                    {
                        "default": 0.60,
                        "min": 0.05,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Opacity of spatial CAM region tints and thermal heatmaps.",
                    },
                ),
                "tagger_state": (
                    "STRING",
                    {
                        "default": "{}",
                        "multiline": True,
                        "widgetType": "WD_TAGGER_CAM_WIDGET",
                        "tooltip": "Interactive CAM preview, tag toggles, and pinned regions state.",
                    },
                ),
            },
            "optional": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": "Optional input image from upstream nodes. Overrides uploaded/pasted image when connected.",
                    },
                ),
                "prefix": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Optional text prepended before active_tags.",
                    },
                ),
                "suffix": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Optional text appended after active_tags.",
                    },
                ),
                "exclude_tags": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Comma-separated tags to exclude from active_tags (moved to inactive_tags).",
                    },
                ),
                "mask_tags": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional comma-separated tag names whose CAM heatmaps generate the output mask (defaults to pinned tags or top localized tag).",
                    },
                ),
                "mask_threshold": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "If > 0, binarize output mask at this CAM activation threshold.",
                    },
                ),
                "auto_download": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "Automatically download missing WD Tagger v3 weights into models/taggers/ on execution.",
                    },
                ),
                "keep_model_loaded": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "Keep model weights cached in memory between executions.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "MASK", "IMAGE")
    RETURN_NAMES = ("active_tags", "inactive_tags", "rating", "mask", "overlay_image")
    OUTPUT_TOOLTIPS = (
        "Active tags after thresholds, exclusions, and interactive toggles (with optional prefix/suffix).",
        "Filtered-out or unchecked tags (useful for negative prompts).",
        "Top predicted content rating (general, sensitive, questionable, or explicit).",
        "Combined spatial CAM mask for mask_tags, pinned tags, or the top localized active tag.",
        "Input image composited with spatial CAM heatmaps, region boxes, and labels.",
    )
    FUNCTION = "tag_and_render"

    def tag_and_render(
        self,
        model: str = tagger_engine.DEFAULT_TAGGER_MODEL,
        general_threshold: float = 0.35,
        character_threshold: float = 0.85,
        replace_underscores: bool = True,
        include_characters: bool = True,
        overlay_mode: str = "both",
        overlay_opacity: float = 0.60,
        tagger_state: str = "{}",
        image: Any = None,
        prefix: str = "",
        suffix: str = "",
        exclude_tags: str = "",
        mask_tags: str = "",
        mask_threshold: float = 0.0,
        auto_download: bool = True,
        keep_model_loaded: bool = True,
    ) -> dict[str, Any]:
        spec = tagger_engine.get_tagger_model_spec(model)
        model_key = spec["key"]
        state = _parse_tagger_state(tagger_state)

        pil_image: Image.Image | None = None
        image_path_str = ""
        image_info: dict[str, str] = {}
        image_url = ""
        image_hash = ""
        cached_session: dict[str, Any] | None = None

        # 1) Resolve source image (connected IMAGE overrides widget-stored image)
        tensor_pil = _tensor_frame0_to_pil(image)
        if tensor_pil is not None:
            pil_image = tensor_pil
            image_hash = server_routes.compute_image_hash(pil_image)
            cached_session = server_routes.find_session_by_hash_and_model(
                image_hash, model_key
            )
            if cached_session is not None and cached_session.get("image_url"):
                image_path_str = str(cached_session.get("image_path") or "")
                image_info = dict(cached_session.get("image_info") or {})
                image_url = str(cached_session.get("image_url") or "")
            else:
                path, info, url = server_routes.save_temp_preview_image(
                    pil_image, prefix="wd_tagger_input"
                )
                image_path_str = str(path)
                image_info = info
                image_url = url
        else:
            state_sid = str(state.get("session_id") or "").strip()
            sess = server_routes.get_session(state_sid) if state_sid else None
            if sess is not None:
                sess_path = Path(str(sess.get("image_path") or ""))
                if sess_path.is_file():
                    with Image.open(sess_path) as opened:
                        pil_image = ImageOps.exif_transpose(opened).convert("RGB")
                    image_path_str = str(sess_path)
                    image_info = dict(sess.get("image_info") or {})
                    image_url = str(sess.get("image_url") or "")
                    image_hash = str(
                        sess.get("image_hash")
                        or server_routes.compute_image_hash(pil_image)
                    )
                    res = sess.get("result")
                    if res is not None and res.model_key == model_key:
                        cached_session = sess

            if pil_image is None and isinstance(state.get("image"), dict):
                img_ref = state["image"]
                fname = str(img_ref.get("filename") or "").strip()
                sub = str(img_ref.get("subfolder") or "").strip()
                ftype = str(img_ref.get("type") or "temp").strip()
                resolved = server_routes.resolve_comfy_image_path(fname, sub, ftype)
                if resolved is not None:
                    with Image.open(resolved) as opened:
                        pil_image = ImageOps.exif_transpose(opened).convert("RGB")
                    image_path_str = str(resolved)
                    image_info = {
                        "filename": fname,
                        "subfolder": sub,
                        "type": ftype,
                    }
                    sub_q = f"&subfolder={quote(sub)}" if sub else ""
                    image_url = (
                        f"/view?filename={quote(fname)}{sub_q}&type={quote(ftype)}"
                    )
                    image_hash = server_routes.compute_image_hash(pil_image)
                    cached_session = server_routes.find_session_by_hash_and_model(
                        image_hash, model_key
                    )

        if pil_image is None:
            empty_mask = torch.zeros((1, 64, 64), dtype=torch.float32)
            empty_img = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
            return {
                "ui": {"wd_tagger_cam": [{"empty": True}]},
                "result": ("", "", "", empty_mask, empty_img),
            }

        # 2) Run or reuse inference
        if cached_session is not None:
            session_id = str(cached_session["session_id"])
            result: tagger_engine.TaggingResult = cached_session["result"]
        else:
            if not tagger_engine.is_model_downloaded(model_key):
                if auto_download:
                    ok = tagger_engine.download_tagger_model(model_key)
                    if not ok:
                        raise RuntimeError(
                            f"Download of WD Tagger model '{model_key}' did not complete."
                        )
                else:
                    model_dir = tagger_engine.get_tagger_model_dir(model_key)
                    raise FileNotFoundError(
                        f"WD Tagger model '{model_key}' is not downloaded at {model_dir}. "
                        "Download it from the WD Tagger CAM panel or enable auto_download."
                    )

            result = tagger_engine.tag_image(pil_image, model_key=model_key)
            session_id, _payload = server_routes.store_session(
                result,
                image_path=image_path_str,
                image_info=image_info,
                image_url=image_url,
                image_hash=image_hash,
            )
            if not keep_model_loaded:
                tagger_engine.unload_cached_model()

        # 3) Thresholding, exclusions, and interactive toggles
        filtered = result.filtered_tags(
            general_threshold=float(general_threshold),
            character_threshold=float(character_threshold),
            include_characters=bool(include_characters),
        )

        exclude_keys = _parse_csv_tag_keys(exclude_tags)
        same_image_state = bool(
            image_hash and str(state.get("image_hash") or "") == image_hash
        )
        unchecked_keys: set[str] = set()
        if same_image_state and isinstance(state.get("unchecked_tags"), list):
            for raw_item in state["unchecked_tags"]:
                key = tagger_engine.normalize_tag_key(str(raw_item))
                if key:
                    unchecked_keys.add(key)

        active_names: list[str] = []
        inactive_names: list[str] = []
        active_preds: list[tagger_engine.TagPrediction] = []

        for pred in filtered:
            fmt_name = pred.formatted_name(replace_underscores=bool(replace_underscores))
            norm_raw = tagger_engine.normalize_tag_key(pred.raw_name)
            norm_fmt = tagger_engine.normalize_tag_key(fmt_name)
            if (
                norm_raw in exclude_keys
                or norm_fmt in exclude_keys
                or norm_raw in unchecked_keys
                or norm_fmt in unchecked_keys
            ):
                inactive_names.append(fmt_name)
            else:
                active_names.append(fmt_name)
                active_preds.append(pred)

        parts: list[str] = []
        clean_prefix = str(prefix or "").strip()
        clean_suffix = str(suffix or "").strip()
        if clean_prefix:
            parts.append(clean_prefix)
        if active_names:
            parts.append(", ".join(active_names))
        if clean_suffix:
            parts.append(clean_suffix)
        active_tags_out = ", ".join(parts)
        inactive_tags_out = ", ".join(inactive_names)
        rating_out = result.ratings[0].raw_name if result.ratings else ""

        # 4) Select CAM indices for mask and overlay_image
        all_preds = result.all_predictions()
        explicit_mask_keys = _parse_csv_tag_key_list(mask_tags)
        pinned_keys: list[str] = []
        if same_image_state and isinstance(state.get("pinned_tags"), list):
            for item in state["pinned_tags"]:
                key = tagger_engine.normalize_tag_key(str(item))
                if key and key not in pinned_keys:
                    pinned_keys.append(key)

        if explicit_mask_keys:
            mask_indices = _match_predictions_by_keys(all_preds, explicit_mask_keys)
        elif pinned_keys:
            mask_indices = _match_predictions_by_keys(all_preds, pinned_keys)
        else:
            ranked_active = sorted(
                active_preds,
                key=lambda p: (p.localization_score, p.score),
                reverse=True,
            )
            mask_indices = [ranked_active[0].index] if ranked_active else []

        if overlay_mode == "all_boxes":
            ranked_active = sorted(
                active_preds,
                key=lambda p: (p.localization_score, p.score),
                reverse=True,
            )
            overlay_indices = [p.index for p in ranked_active[:10]]
        elif explicit_mask_keys or pinned_keys:
            overlay_indices = list(mask_indices)
        else:
            ranked_active = sorted(
                active_preds,
                key=lambda p: (p.localization_score, p.score),
                reverse=True,
            )
            overlay_indices = [p.index for p in ranked_active[:5]]

        # 5) Render MASK (1, H, W) and overlay IMAGE (1, H, W, 3)
        mask_np = tagger_engine.build_combined_mask(
            result, mask_indices, threshold=float(mask_threshold)
        )
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).to(torch.float32)

        overlay_pil = tagger_engine.render_overlay_image(
            pil_image,
            result,
            overlay_indices,
            overlay_mode=str(overlay_mode or "both"),
            opacity=float(overlay_opacity),
            replace_underscores=bool(replace_underscores),
        )
        overlay_tensor = _pil_to_tensor(overlay_pil)

        return {
            "ui": {
                "wd_tagger_cam": [
                    {
                        "session_id": session_id,
                        "image_url": image_url,
                        "image_info": image_info,
                        "image_hash": image_hash,
                        "model_key": result.model_key,
                        "elapsed_ms": round(float(result.elapsed_ms), 1),
                        "top_rating": rating_out,
                    }
                ]
            },
            "result": (
                active_tags_out,
                inactive_tags_out,
                rating_out,
                mask_tensor,
                overlay_tensor,
            ),
        }

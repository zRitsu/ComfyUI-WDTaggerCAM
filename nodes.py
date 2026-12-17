"""ComfyUI node definitions for ComfyUI-WDTaggerCAM."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageOps
import torch

from . import server_routes, tag_groups, tagger_engine

OVERLAY_MODE_CHOICES = [
    "both",
    "tint",
    "boxes",
    "heatmap_box",
    "heatmap",
    "all_boxes",
    "none",
]

_TAG_SPLIT_RE = re.compile(r"[,\r\n]+")


@dataclass(frozen=True)
class WDTaggerData:
    """Immutable data bundle passed between modular WD Tagger CAM nodes."""

    result: tagger_engine.TaggingResult | None
    pil_image: Image.Image | None
    session_id: str = ""
    image_path: str = ""
    image_info: dict[str, str] = field(default_factory=dict)
    image_url: str = ""
    image_hash: str = ""
    general_threshold: float = 0.35
    character_threshold: float = 0.85
    replace_underscores: bool = True
    include_characters: bool = True
    ignored_tags: frozenset[str] = field(default_factory=frozenset)
    excluded_tags: frozenset[str] = field(default_factory=frozenset)
    unchecked_tags: frozenset[str] = field(default_factory=frozenset)
    pinned_tags: tuple[str, ...] = field(default_factory=tuple)
    prefix: str = ""
    suffix: str = ""


def _parse_tag_keys(raw_text: str) -> set[str]:
    out: set[str] = set()
    for part in _TAG_SPLIT_RE.split(str(raw_text or "")):
        key = tagger_engine.normalize_tag_key(part)
        if key:
            out.add(key)
    return out


def _parse_tag_key_list(raw_text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for part in _TAG_SPLIT_RE.split(str(raw_text or "")):
        key = tagger_engine.normalize_tag_key(part)
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _parse_csv_tag_keys(raw_csv: str) -> set[str]:
    return _parse_tag_keys(raw_csv)


def _parse_csv_tag_key_list(raw_csv: str) -> list[str]:
    return _parse_tag_key_list(raw_csv)


def _is_tag_in_keyset(
    pred: tagger_engine.TagPrediction, keyset: set[str] | frozenset[str]
) -> bool:
    if not keyset:
        return False
    norm_raw = tagger_engine.normalize_tag_key(pred.raw_name)
    norm_fmt = tagger_engine.normalize_tag_key(
        pred.formatted_name(replace_underscores=True)
    )
    return norm_raw in keyset or norm_fmt in keyset


def _join_affix(*parts: str) -> str:
    cleaned = [str(p or "").strip() for p in parts]
    return ", ".join(p for p in cleaned if p)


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


def _resolve_source_image(
    image: Any, state: dict[str, Any], model_key: str
) -> tuple[Image.Image | None, str, dict[str, str], str, str, dict[str, Any] | None]:
    """Resolve source PIL image and optional matching session (connected IMAGE overrides widget)."""
    pil_image: Image.Image | None = None
    image_path_str = ""
    image_info: dict[str, str] = {}
    image_url = ""
    image_hash = ""
    cached_session: dict[str, Any] | None = None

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
        return pil_image, image_path_str, image_info, image_url, image_hash, cached_session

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
                sess.get("image_hash") or server_routes.compute_image_hash(pil_image)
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
            image_url = f"/view?filename={quote(fname)}{sub_q}&type={quote(ftype)}"
            image_hash = server_routes.compute_image_hash(pil_image)
            cached_session = server_routes.find_session_by_hash_and_model(
                image_hash, model_key
            )

    return pil_image, image_path_str, image_info, image_url, image_hash, cached_session


def _run_or_reuse_inference(
    pil_image: Image.Image,
    *,
    model_key: str,
    image_path_str: str,
    image_info: dict[str, str],
    image_url: str,
    image_hash: str,
    cached_session: dict[str, Any] | None,
    auto_download: bool,
    keep_model_loaded: bool,
) -> tuple[str, tagger_engine.TaggingResult]:
    """Return cached TaggingResult or run WD Tagger v3 inference and store a session."""
    if cached_session is not None:
        return str(cached_session["session_id"]), cached_session["result"]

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
    return session_id, result


def _extract_state_selections(
    state: dict[str, Any], image_hash: str
) -> tuple[bool, frozenset[str], tuple[str, ...]]:
    """Extract unchecked and pinned normalized tag keys when state matches image_hash."""
    same_image_state = bool(
        image_hash and str(state.get("image_hash") or "") == image_hash
    )
    if not same_image_state:
        return False, frozenset(), ()

    unchecked: set[str] = set()
    if isinstance(state.get("unchecked_tags"), list):
        for raw_item in state["unchecked_tags"]:
            key = tagger_engine.normalize_tag_key(str(raw_item))
            if key:
                unchecked.add(key)

    pinned: list[str] = []
    seen_pinned: set[str] = set()
    if isinstance(state.get("pinned_tags"), list):
        for raw_item in state["pinned_tags"]:
            key = tagger_engine.normalize_tag_key(str(raw_item))
            if key and key not in seen_pinned:
                seen_pinned.add(key)
                pinned.append(key)

    return True, frozenset(unchecked), tuple(pinned)


def _evaluate_tagger_data(data: WDTaggerData) -> dict[str, Any]:
    """Compute filtered outputs while completely dropping any tags in data.ignored_tags."""
    if data.result is None:
        return {
            "active_tags": "",
            "inactive_tags": "",
            "rating": "",
            "active_preds": [],
            "non_ignored_all_preds": [],
        }

    filtered = data.result.filtered_tags(
        general_threshold=float(data.general_threshold),
        character_threshold=float(data.character_threshold),
        include_characters=bool(data.include_characters),
    )

    inactive_keyset = data.excluded_tags | data.unchecked_tags
    active_names: list[str] = []
    inactive_names: list[str] = []
    active_preds: list[tagger_engine.TagPrediction] = []

    for pred in filtered:
        if _is_tag_in_keyset(pred, data.ignored_tags):
            continue
        fmt_name = pred.formatted_name(replace_underscores=bool(data.replace_underscores))
        if _is_tag_in_keyset(pred, inactive_keyset):
            inactive_names.append(fmt_name)
        else:
            active_names.append(fmt_name)
            active_preds.append(pred)

    active_csv = ", ".join(active_names)
    active_tags_out = _join_affix(data.prefix, active_csv, data.suffix)
    inactive_tags_out = ", ".join(inactive_names)
    rating_out = data.result.ratings[0].raw_name if data.result.ratings else ""

    non_ignored_all_preds = [
        pred
        for pred in data.result.all_predictions()
        if not _is_tag_in_keyset(pred, data.ignored_tags)
    ]

    return {
        "active_tags": active_tags_out,
        "inactive_tags": inactive_tags_out,
        "rating": rating_out,
        "active_preds": active_preds,
        "non_ignored_all_preds": non_ignored_all_preds,
    }


def _format_pinned_tags(
    data: WDTaggerData, non_ignored_all_preds: list[tagger_engine.TagPrediction]
) -> str:
    if not data.pinned_tags:
        return ""
    by_norm: dict[str, tagger_engine.TagPrediction] = {}
    for pred in non_ignored_all_preds:
        raw_k = tagger_engine.normalize_tag_key(pred.raw_name)
        fmt_k = tagger_engine.normalize_tag_key(pred.formatted_name(replace_underscores=True))
        if raw_k and raw_k not in by_norm:
            by_norm[raw_k] = pred
        if fmt_k and fmt_k not in by_norm:
            by_norm[fmt_k] = pred

    formatted: list[str] = []
    for key in data.pinned_tags:
        if key in data.ignored_tags:
            continue
        pred = by_norm.get(key)
        if pred is not None:
            formatted.append(
                pred.formatted_name(replace_underscores=bool(data.replace_underscores))
            )
        else:
            formatted.append(
                tagger_engine.format_tag_name(
                    key, replace_underscores=bool(data.replace_underscores)
                )
            )
    return ", ".join(formatted)


def _render_mask_and_overlay(
    data: WDTaggerData | None,
    *,
    overlay_mode: str = "both",
    overlay_opacity: float = 0.60,
    mask_tags: str = "",
    mask_threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if data is None or data.result is None or data.pil_image is None:
        empty_mask = torch.zeros((1, 64, 64), dtype=torch.float32)
        empty_img = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        return empty_mask, empty_img

    eval_out = _evaluate_tagger_data(data)
    active_preds: list[tagger_engine.TagPrediction] = eval_out["active_preds"]
    non_ignored_all_preds: list[tagger_engine.TagPrediction] = eval_out[
        "non_ignored_all_preds"
    ]

    explicit_mask_keys = [
        k for k in _parse_tag_key_list(mask_tags) if k not in data.ignored_tags
    ]
    pinned_keys = [k for k in data.pinned_tags if k not in data.ignored_tags]

    mask_indices: list[int] = []
    if explicit_mask_keys:
        mask_indices = _match_predictions_by_keys(
            non_ignored_all_preds, explicit_mask_keys
        )
    elif pinned_keys:
        mask_indices = _match_predictions_by_keys(non_ignored_all_preds, pinned_keys)

    used_target_selection = bool(mask_indices)
    if not mask_indices:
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
    elif used_target_selection:
        overlay_indices = list(mask_indices)
    else:
        ranked_active = sorted(
            active_preds,
            key=lambda p: (p.localization_score, p.score),
            reverse=True,
        )
        overlay_indices = [p.index for p in ranked_active[:5]]

    mask_np = tagger_engine.build_combined_mask(
        data.result, mask_indices, threshold=float(mask_threshold)
    )
    mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).to(torch.float32)

    overlay_pil = tagger_engine.render_overlay_image(
        data.pil_image,
        data.result,
        overlay_indices,
        overlay_mode=str(overlay_mode or "both"),
        opacity=float(overlay_opacity),
        replace_underscores=bool(data.replace_underscores),
    )
    overlay_tensor = _pil_to_tensor(overlay_pil)
    return mask_tensor, overlay_tensor


def _build_ui_payload(data: WDTaggerData, rating_out: str) -> dict[str, Any]:
    assert data.result is not None
    return {
        "session_id": data.session_id,
        "image_url": data.image_url,
        "image_info": dict(data.image_info),
        "image_hash": data.image_hash,
        "model_key": data.result.model_key,
        "elapsed_ms": round(float(data.result.elapsed_ms), 1),
        "top_rating": rating_out,
        "general_threshold": float(data.general_threshold),
        "character_threshold": float(data.character_threshold),
        "replace_underscores": bool(data.replace_underscores),
        "include_characters": bool(data.include_characters),
        "ignored_tags": sorted(data.ignored_tags),
        "excluded_tags": sorted(data.excluded_tags),
    }


class WDTaggerAnalyzeNode:
    """Run WD Tagger v3 inference on an image and output reusable WD_TAGGER_DATA plus tags."""

    CATEGORY = "WD Tagger CAM"
    DESCRIPTION = (
        "Run WD Tagger v3 inference with spatial CAM extraction and output a lightweight "
        "WD_TAGGER_DATA bundle alongside formatted tags and content rating."
    )
    SEARCH_ALIASES = ["wd tagger", "tagger", "danbooru", "booru", "image tags"]
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": (
                    "IMAGE",
                    {"tooltip": "Input image to analyze with WD Tagger v3."},
                ),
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
            },
            "optional": {
                "ignore_tags": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "Tags to ignore (comma or newline separated)",
                        "tooltip": "Comma- or newline-separated tags completely ignored from outputs, UI, and CAM.",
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

    RETURN_TYPES = ("WD_TAGGER_DATA", "STRING", "STRING")
    RETURN_NAMES = ("tagger_data", "tags", "rating")
    OUTPUT_TOOLTIPS = (
        "Analyzed tagging & CAM bundle for WD Tagger Filter, CAM Inspector, and CAM Mask & Overlay.",
        "Active tags after thresholds and ignore_tags filtering.",
        "Top predicted content rating (general, sensitive, questionable, or explicit).",
    )
    FUNCTION = "analyze"

    def analyze(
        self,
        image: Any,
        model: str = tagger_engine.DEFAULT_TAGGER_MODEL,
        general_threshold: float = 0.35,
        character_threshold: float = 0.85,
        replace_underscores: bool = True,
        include_characters: bool = True,
        ignore_tags: str = "",
        auto_download: bool = True,
        keep_model_loaded: bool = True,
    ) -> tuple[WDTaggerData, str, str]:
        spec = tagger_engine.get_tagger_model_spec(model)
        model_key = spec["key"]

        (
            pil_image,
            image_path_str,
            image_info,
            image_url,
            image_hash,
            cached_session,
        ) = _resolve_source_image(image, {}, model_key)

        if pil_image is None:
            return WDTaggerData(result=None, pil_image=None), "", ""

        session_id, result = _run_or_reuse_inference(
            pil_image,
            model_key=model_key,
            image_path_str=image_path_str,
            image_info=image_info,
            image_url=image_url,
            image_hash=image_hash,
            cached_session=cached_session,
            auto_download=bool(auto_download),
            keep_model_loaded=bool(keep_model_loaded),
        )

        data = WDTaggerData(
            result=result,
            pil_image=pil_image,
            session_id=session_id,
            image_path=image_path_str,
            image_info=image_info,
            image_url=image_url,
            image_hash=image_hash,
            general_threshold=float(general_threshold),
            character_threshold=float(character_threshold),
            replace_underscores=bool(replace_underscores),
            include_characters=bool(include_characters),
            ignored_tags=frozenset(_parse_tag_keys(ignore_tags)),
        )
        eval_out = _evaluate_tagger_data(data)
        return data, eval_out["active_tags"], eval_out["rating"]


class WDTaggerFilterNode:
    """Filter, ignore, exclude, and wrap WD_TAGGER_DATA tags with prefix/suffix."""

    CATEGORY = "WD Tagger CAM"
    DESCRIPTION = (
        "Filter WD_TAGGER_DATA with ignore_tags (completely removed), exclude_tags "
        "(moved to inactive_tags), optional prefix/suffix, and optional threshold overrides."
    )
    SEARCH_ALIASES = ["wd tagger filter", "ignore tags", "exclude tags", "tag filter"]
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "tagger_data": (
                    "WD_TAGGER_DATA",
                    {"tooltip": "Tagging bundle from WD Tagger or WD Tagger CAM Inspector."},
                ),
            },
            "optional": {
                "ignore_tags": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "Tags to ignore (comma or newline separated)",
                        "tooltip": "Comma- or newline-separated tags completely removed from active_tags, inactive_tags, UI, and CAM.",
                    },
                ),
                "exclude_tags": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "Tags to move to inactive_tags (comma or newline separated)",
                        "tooltip": "Comma- or newline-separated tags moved from active_tags into inactive_tags.",
                    },
                ),
                "prefix": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional text prepended before active_tags.",
                    },
                ),
                "suffix": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional text appended after active_tags.",
                    },
                ),
                "override_thresholds": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "advanced": True,
                        "tooltip": "When enabled, override general_threshold and character_threshold from upstream.",
                    },
                ),
                "general_threshold": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.10,
                        "max": 0.95,
                        "step": 0.01,
                        "advanced": True,
                        "tooltip": "Override minimum confidence score for general tags when override_thresholds is enabled.",
                    },
                ),
                "character_threshold": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.10,
                        "max": 0.98,
                        "step": 0.01,
                        "advanced": True,
                        "tooltip": "Override minimum confidence score for character tags when override_thresholds is enabled.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("WD_TAGGER_DATA", "STRING", "STRING")
    RETURN_NAMES = ("tagger_data", "active_tags", "inactive_tags")
    OUTPUT_TOOLTIPS = (
        "Updated WD_TAGGER_DATA bundle with accumulated ignores, exclusions, and affixes.",
        "Active tags after thresholds, ignores, exclusions, and interactive toggles.",
        "Excluded or unchecked tags (useful for negative prompts; excludes ignored tags).",
    )
    FUNCTION = "filter_tags"

    def filter_tags(
        self,
        tagger_data: WDTaggerData | None,
        ignore_tags: str = "",
        exclude_tags: str = "",
        prefix: str = "",
        suffix: str = "",
        override_thresholds: bool = False,
        general_threshold: float = 0.35,
        character_threshold: float = 0.85,
    ) -> tuple[WDTaggerData, str, str]:
        if tagger_data is None:
            empty = WDTaggerData(result=None, pil_image=None)
            return empty, "", ""

        merged_ignored = tagger_data.ignored_tags | frozenset(_parse_tag_keys(ignore_tags))
        merged_excluded = tagger_data.excluded_tags | frozenset(
            _parse_tag_keys(exclude_tags)
        )
        filtered_pinned = tuple(
            k for k in tagger_data.pinned_tags if k not in merged_ignored
        )

        new_data = replace(
            tagger_data,
            ignored_tags=merged_ignored,
            excluded_tags=merged_excluded,
            pinned_tags=filtered_pinned,
            prefix=_join_affix(tagger_data.prefix, prefix),
            suffix=_join_affix(tagger_data.suffix, suffix),
            general_threshold=(
                float(general_threshold)
                if override_thresholds
                else tagger_data.general_threshold
            ),
            character_threshold=(
                float(character_threshold)
                if override_thresholds
                else tagger_data.character_threshold
            ),
        )
        eval_out = _evaluate_tagger_data(new_data)
        return new_data, eval_out["active_tags"], eval_out["inactive_tags"]


class WDTaggerCategorySplitNode:
    """Split and filter WD_TAGGER_DATA tags into 8 semantic groups plus character and other."""

    CATEGORY = "WD Tagger CAM"
    DESCRIPTION = (
        "Split and filter WD_TAGGER_DATA tags into 8 semantic groups "
        "(subject, appearance, expression, pose, clothing, camera, background, style) "
        "plus character and other — ideal for character-swapping and reusable prompt templates."
    )
    SEARCH_ALIASES = [
        "wd tagger category",
        "category split",
        "tag groups",
        "appearance",
        "pose",
        "clothing",
        "swap character",
        "split tags",
    ]
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "tagger_data": (
                    "WD_TAGGER_DATA",
                    {"tooltip": "Tagging bundle from WD Tagger, Filter, or CAM Inspector."},
                ),
                "preset": (
                    list(tag_groups.CATEGORY_PRESETS.keys()),
                    {
                        "default": "custom",
                        "tooltip": (
                            "Quick category selection preset. 'custom' uses the individual "
                            "include_* toggles below; presets like 'swap_character' or "
                            "'pose_and_scene' override the toggles for selected_tags."
                        ),
                    },
                ),
                "include_subject": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include subject/count tags (1girl, solo, 1boy, etc.) in selected_tags.",
                    },
                ),
                "include_appearance": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include physical appearance tags (hair, eyes, body, animal ears, etc.) in selected_tags.",
                    },
                ),
                "include_expression": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include facial expression & gaze tags (smile, blush, looking_at_viewer, etc.) in selected_tags.",
                    },
                ),
                "include_pose": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include posture, gesture, action, undressing, and intimate exposure tags (sitting, standing, undressing, clothes_lift, nipples, etc.) in selected_tags.",
                    },
                ),
                "include_clothing": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include clothing, headwear, footwear, and accessories in selected_tags.",
                    },
                ),
                "include_camera": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include camera framing, angles, and depth tags (upper_body, from_behind, etc.) in selected_tags.",
                    },
                ),
                "include_background": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include background, location, and lighting tags (outdoors, simple_background, etc.) in selected_tags.",
                    },
                ),
                "include_style": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include art style, medium, comic, and meta tags (monochrome, comic, etc.) in selected_tags.",
                    },
                ),
                "include_character": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include named character tags (Danbooru category 4) in selected_tags.",
                    },
                ),
                "include_other": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Include uncategorized prop/creature/misc tags in selected_tags.",
                    },
                ),
            },
            "optional": {
                "prefix": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional text prepended before selected_tags (e.g. target character trigger or appearance).",
                    },
                ),
                "suffix": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional text appended after selected_tags.",
                    },
                ),
                "order_by_group": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "advanced": True,
                        "tooltip": "Order selected_tags by semantic group (subject -> appearance -> expression -> pose -> clothing -> camera -> background -> style) instead of confidence score.",
                    },
                ),
                "unselected_behavior": (
                    ["exclude", "ignore"],
                    {
                        "default": "exclude",
                        "advanced": True,
                        "tooltip": "How filtered-out categories are stored in output tagger_data: 'exclude' moves them to inactive/excluded tags; 'ignore' hides them completely downstream.",
                    },
                ),
            },
        }

    RETURN_TYPES = (
        "WD_TAGGER_DATA",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
    )
    RETURN_NAMES = (
        "tagger_data",
        "selected_tags",
        "filtered_out_tags",
        "subject_tags",
        "appearance_tags",
        "expression_tags",
        "pose_tags",
        "clothing_tags",
        "camera_tags",
        "background_tags",
        "style_tags",
        "character_tags",
        "other_tags",
    )
    OUTPUT_TOOLTIPS = (
        "Updated WD_TAGGER_DATA reflecting filtered-out categories and optional affixes.",
        "Active tags belonging to the enabled semantic groups (with optional prefix/suffix).",
        "Active tags filtered out by the current preset/group toggles.",
        "Subject & count tags (1girl, solo, 1boy, etc.).",
        "Physical appearance tags (hair, eyes, body, animal features, etc.).",
        "Facial expression & gaze tags (smile, blush, looking_at_viewer, etc.).",
        "Posture, gesture, action, undressing, and intimate exposure tags (sitting, standing, undressing, clothes_lift, nipples, etc.).",
        "Clothing, headwear, footwear, and accessory tags.",
        "Camera framing, angle, and depth tags (upper_body, cowboy_shot, from_behind, etc.).",
        "Background, location, scenery, and lighting tags.",
        "Style, medium, comic, and meta tags.",
        "Named character tags (Danbooru category 4).",
        "Uncategorized prop, creature, or misc tags.",
    )
    FUNCTION = "split_and_filter"

    def split_and_filter(
        self,
        tagger_data: WDTaggerData | None,
        preset: str = "custom",
        include_subject: bool = True,
        include_appearance: bool = True,
        include_expression: bool = True,
        include_pose: bool = True,
        include_clothing: bool = True,
        include_camera: bool = True,
        include_background: bool = True,
        include_style: bool = True,
        include_character: bool = True,
        include_other: bool = True,
        prefix: str = "",
        suffix: str = "",
        order_by_group: bool = False,
        unselected_behavior: str = "exclude",
    ) -> tuple[Any, ...]:
        if tagger_data is None or tagger_data.result is None:
            empty = WDTaggerData(result=None, pil_image=None)
            return (empty,) + ("",) * 12

        eval_out = _evaluate_tagger_data(tagger_data)
        active_preds: list[tagger_engine.TagPrediction] = eval_out["active_preds"]
        replace_us = bool(tagger_data.replace_underscores)

        toggles = {
            "subject": bool(include_subject),
            "appearance": bool(include_appearance),
            "expression": bool(include_expression),
            "pose": bool(include_pose),
            "clothing": bool(include_clothing),
            "camera": bool(include_camera),
            "background": bool(include_background),
            "style": bool(include_style),
            "character": bool(include_character),
            "other": bool(include_other),
        }
        enabled_groups = tag_groups.resolve_enabled_groups(preset, toggles)

        by_group: dict[str, list[str]] = {key: [] for key in tag_groups.GROUP_KEYS}
        selected_items: list[tuple[str, tagger_engine.TagPrediction, str]] = []
        filtered_out_names: list[str] = []
        filtered_out_keys: set[str] = set()

        for pred in active_preds:
            grp = tag_groups.classify_tag(pred.raw_name, pred.category)
            if grp not in by_group:
                grp = "other"
            fmt_name = pred.formatted_name(replace_underscores=replace_us)
            by_group[grp].append(fmt_name)

            if grp in enabled_groups:
                selected_items.append((grp, pred, fmt_name))
            else:
                filtered_out_names.append(fmt_name)
                raw_k = tagger_engine.normalize_tag_key(pred.raw_name)
                fmt_k = tagger_engine.normalize_tag_key(
                    pred.formatted_name(replace_underscores=True)
                )
                if raw_k:
                    filtered_out_keys.add(raw_k)
                if fmt_k:
                    filtered_out_keys.add(fmt_k)

        if order_by_group:
            selected_items.sort(
                key=lambda item: (tag_groups.GROUP_INDEX.get(item[0], 99), -item[1].score)
            )

        merged_prefix = _join_affix(tagger_data.prefix, prefix)
        merged_suffix = _join_affix(tagger_data.suffix, suffix)
        selected_csv = ", ".join(item[2] for item in selected_items)
        selected_tags_out = _join_affix(merged_prefix, selected_csv, merged_suffix)
        filtered_out_out = ", ".join(filtered_out_names)

        if str(unselected_behavior or "exclude") == "ignore":
            merged_ignored = tagger_data.ignored_tags | frozenset(filtered_out_keys)
            merged_excluded = tagger_data.excluded_tags
            filtered_pinned = tuple(
                k for k in tagger_data.pinned_tags if k not in merged_ignored
            )
        else:
            merged_ignored = tagger_data.ignored_tags
            merged_excluded = tagger_data.excluded_tags | frozenset(filtered_out_keys)
            filtered_pinned = tagger_data.pinned_tags

        new_data = replace(
            tagger_data,
            ignored_tags=merged_ignored,
            excluded_tags=merged_excluded,
            pinned_tags=filtered_pinned,
            prefix=merged_prefix,
            suffix=merged_suffix,
        )

        return (
            new_data,
            selected_tags_out,
            filtered_out_out,
            ", ".join(by_group["subject"]),
            ", ".join(by_group["appearance"]),
            ", ".join(by_group["expression"]),
            ", ".join(by_group["pose"]),
            ", ".join(by_group["clothing"]),
            ", ".join(by_group["camera"]),
            ", ".join(by_group["background"]),
            ", ".join(by_group["style"]),
            ", ".join(by_group["character"]),
            ", ".join(by_group["other"]),
        )


class WDTaggerCAMInspectorNode:
    """Interactive CAM Inspector widget node (works connected to WD_TAGGER_DATA or standalone)."""

    CATEGORY = "WD Tagger CAM"
    DESCRIPTION = (
        "Interactive spatial CAM Inspector with inline preview, fullscreen modal, "
        "point inspection, tag toggles, and region pinning."
    )
    SEARCH_ALIASES = ["wd tagger cam inspector", "cam inspector", "inspect cam"]
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "overlay_mode": (
                    OVERLAY_MODE_CHOICES,
                    {
                        "default": "both",
                        "tooltip": "Spatial visualization style rendered inside the inline preview and CAM inspector.",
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
                "tagger_data": (
                    "WD_TAGGER_DATA",
                    {
                        "tooltip": "Optional WD_TAGGER_DATA from WD Tagger or WD Tagger Filter. Leave unconnected to upload/paste directly.",
                    },
                ),
                "model": (
                    list(tagger_engine.TAGGER_MODELS.keys()),
                    {
                        "default": tagger_engine.DEFAULT_TAGGER_MODEL,
                        "advanced": True,
                        "tooltip": "WD Tagger v3 backbone used when running standalone without upstream tagger_data.",
                    },
                ),
                "auto_download": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "Automatically download missing WD Tagger v3 weights in standalone mode.",
                    },
                ),
                "keep_model_loaded": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "Keep model weights cached in memory between standalone executions.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("WD_TAGGER_DATA", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("tagger_data", "active_tags", "inactive_tags", "pinned_tags")
    OUTPUT_TOOLTIPS = (
        "Updated WD_TAGGER_DATA carrying interactive unchecked and pinned tag selections.",
        "Active tags after thresholds, ignores, exclusions, and interactive toggles.",
        "Excluded or unchecked tags (useful for negative prompts).",
        "Comma-separated pinned tag names from the CAM inspector.",
    )
    FUNCTION = "inspect"

    def inspect(
        self,
        overlay_mode: str = "both",
        overlay_opacity: float = 0.60,
        tagger_state: str = "{}",
        tagger_data: WDTaggerData | None = None,
        model: str = tagger_engine.DEFAULT_TAGGER_MODEL,
        auto_download: bool = True,
        keep_model_loaded: bool = True,
    ) -> dict[str, Any]:
        del overlay_mode, overlay_opacity  # Used live by the frontend CAM widget.
        state = _parse_tagger_state(tagger_state)

        if tagger_data is not None and tagger_data.result is not None:
            same_image_state, unchecked_keys, state_pinned = _extract_state_selections(
                state, tagger_data.image_hash
            )
            raw_pinned = state_pinned if same_image_state else tagger_data.pinned_tags
            filtered_pinned = tuple(
                k for k in raw_pinned if k not in tagger_data.ignored_tags
            )
            new_data = replace(
                tagger_data,
                unchecked_tags=tagger_data.unchecked_tags | unchecked_keys,
                pinned_tags=filtered_pinned,
            )
        else:
            spec = tagger_engine.get_tagger_model_spec(model)
            model_key = spec["key"]
            (
                pil_image,
                image_path_str,
                image_info,
                image_url,
                image_hash,
                cached_session,
            ) = _resolve_source_image(None, state, model_key)

            if pil_image is None:
                empty_data = WDTaggerData(result=None, pil_image=None)
                return {
                    "ui": {"wd_tagger_cam": [{"empty": True}]},
                    "result": (empty_data, "", "", ""),
                }

            session_id, result = _run_or_reuse_inference(
                pil_image,
                model_key=model_key,
                image_path_str=image_path_str,
                image_info=image_info,
                image_url=image_url,
                image_hash=image_hash,
                cached_session=cached_session,
                auto_download=bool(auto_download),
                keep_model_loaded=bool(keep_model_loaded),
            )
            _same, unchecked_keys, pinned_keys = _extract_state_selections(
                state, image_hash
            )
            new_data = WDTaggerData(
                result=result,
                pil_image=pil_image,
                session_id=session_id,
                image_path=image_path_str,
                image_info=image_info,
                image_url=image_url,
                image_hash=image_hash,
                unchecked_tags=unchecked_keys,
                pinned_tags=pinned_keys,
            )

        eval_out = _evaluate_tagger_data(new_data)
        pinned_out = _format_pinned_tags(new_data, eval_out["non_ignored_all_preds"])
        ui_payload = _build_ui_payload(new_data, eval_out["rating"])
        return {
            "ui": {"wd_tagger_cam": [ui_payload]},
            "result": (
                new_data,
                eval_out["active_tags"],
                eval_out["inactive_tags"],
                pinned_out,
            ),
        }


class WDTaggerCAMMaskOverlayNode:
    """Render spatial CAM MASK and overlay IMAGE from WD_TAGGER_DATA."""

    CATEGORY = "WD Tagger CAM"
    DESCRIPTION = (
        "Generate a spatial CAM MASK and composited overlay IMAGE from WD_TAGGER_DATA "
        "using mask_tags, pinned tags, or the top localized active tag."
    )
    SEARCH_ALIASES = ["wd tagger cam mask", "cam mask", "cam overlay", "heatmap mask"]
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "tagger_data": (
                    "WD_TAGGER_DATA",
                    {"tooltip": "Tagging & CAM bundle from WD Tagger, Filter, or CAM Inspector."},
                ),
                "overlay_mode": (
                    OVERLAY_MODE_CHOICES,
                    {
                        "default": "both",
                        "tooltip": "Spatial visualization style rendered onto overlay_image.",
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
            },
            "optional": {
                "mask_tags": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional comma- or newline-separated tag names whose CAM heatmaps generate the output mask.",
                    },
                ),
                "mask_threshold": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "If > 0, binarize output mask at this CAM activation threshold.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("mask", "overlay_image")
    OUTPUT_TOOLTIPS = (
        "Combined spatial CAM mask for mask_tags, pinned tags, or the top localized active tag.",
        "Input image composited with spatial CAM heatmaps, region boxes, and labels.",
    )
    FUNCTION = "render"

    def render(
        self,
        tagger_data: WDTaggerData | None,
        overlay_mode: str = "both",
        overlay_opacity: float = 0.60,
        mask_tags: str = "",
        mask_threshold: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _render_mask_and_overlay(
            tagger_data,
            overlay_mode=overlay_mode,
            overlay_opacity=overlay_opacity,
            mask_tags=mask_tags,
            mask_threshold=mask_threshold,
        )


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
                        "tooltip": "Comma- or newline-separated tags to exclude from active_tags (moved to inactive_tags).",
                    },
                ),
                "mask_tags": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional comma- or newline-separated tag names whose CAM heatmaps generate the output mask (defaults to pinned tags or top localized tag).",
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
                "ignore_tags": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "Tags to ignore (comma or newline separated)",
                        "tooltip": "Comma- or newline-separated tags completely ignored from active_tags, inactive_tags, UI, and CAM outputs.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "MASK", "IMAGE")
    RETURN_NAMES = ("active_tags", "inactive_tags", "rating", "mask", "overlay_image")
    OUTPUT_TOOLTIPS = (
        "Active tags after thresholds, ignores, exclusions, and interactive toggles (with optional prefix/suffix).",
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
        ignore_tags: str = "",
    ) -> dict[str, Any]:
        spec = tagger_engine.get_tagger_model_spec(model)
        model_key = spec["key"]
        state = _parse_tagger_state(tagger_state)

        (
            pil_image,
            image_path_str,
            image_info,
            image_url,
            image_hash,
            cached_session,
        ) = _resolve_source_image(image, state, model_key)

        if pil_image is None:
            empty_mask = torch.zeros((1, 64, 64), dtype=torch.float32)
            empty_img = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
            return {
                "ui": {"wd_tagger_cam": [{"empty": True}]},
                "result": ("", "", "", empty_mask, empty_img),
            }

        session_id, result = _run_or_reuse_inference(
            pil_image,
            model_key=model_key,
            image_path_str=image_path_str,
            image_info=image_info,
            image_url=image_url,
            image_hash=image_hash,
            cached_session=cached_session,
            auto_download=bool(auto_download),
            keep_model_loaded=bool(keep_model_loaded),
        )

        _same, unchecked_keys, pinned_keys = _extract_state_selections(state, image_hash)
        ignored_keys = frozenset(_parse_tag_keys(ignore_tags))
        filtered_pinned = tuple(k for k in pinned_keys if k not in ignored_keys)

        data = WDTaggerData(
            result=result,
            pil_image=pil_image,
            session_id=session_id,
            image_path=image_path_str,
            image_info=image_info,
            image_url=image_url,
            image_hash=image_hash,
            general_threshold=float(general_threshold),
            character_threshold=float(character_threshold),
            replace_underscores=bool(replace_underscores),
            include_characters=bool(include_characters),
            ignored_tags=ignored_keys,
            excluded_tags=frozenset(_parse_tag_keys(exclude_tags)),
            unchecked_tags=unchecked_keys,
            pinned_tags=filtered_pinned,
            prefix=str(prefix or "").strip(),
            suffix=str(suffix or "").strip(),
        )

        eval_out = _evaluate_tagger_data(data)
        mask_tensor, overlay_tensor = _render_mask_and_overlay(
            data,
            overlay_mode=overlay_mode,
            overlay_opacity=overlay_opacity,
            mask_tags=mask_tags,
            mask_threshold=mask_threshold,
        )
        ui_payload = _build_ui_payload(data, eval_out["rating"])

        return {
            "ui": {"wd_tagger_cam": [ui_payload]},
            "result": (
                eval_out["active_tags"],
                eval_out["inactive_tags"],
                eval_out["rating"],
                mask_tensor,
                overlay_tensor,
            ),
        }

"""Pure-PyTorch WD Tagger v3 inference, spatial CAM extraction, overlay rendering, and downloader."""

from __future__ import annotations

import base64
from collections import OrderedDict
import csv
from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage

from . import tag_groups

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent


def get_default_taggers_dir() -> Path:
    """Return ComfyUI's `models/taggers` directory, or a local fallback outside ComfyUI."""
    try:
        import folder_paths  # type: ignore

        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            return Path(models_dir) / "taggers"
    except Exception:
        pass
    return ROOT / "models" / "taggers"


TAGGER_MODELS: "OrderedDict[str, dict[str, Any]]" = OrderedDict(
    [
        (
            "wd-convnext-tagger-v3",
            {
                "key": "wd-convnext-tagger-v3",
                "label": "WD ConvNeXt v3 (Best localization)",
                "repo_id": "SmilingWolf/wd-convnext-tagger-v3",
                "arch": "convnext_base",
                "input_size": 448,
                "num_classes": 10861,
                "approx_size_mb": 395,
                "files": ("config.json", "selected_tags.csv", "model.safetensors"),
            },
        ),
        (
            "wd-vit-tagger-v3",
            {
                "key": "wd-vit-tagger-v3",
                "label": "WD ViT v3 (28x28 grid)",
                "repo_id": "SmilingWolf/wd-vit-tagger-v3",
                "arch": "vit_base_patch16_448",
                "input_size": 448,
                "num_classes": 10861,
                "approx_size_mb": 378,
                "files": ("config.json", "selected_tags.csv", "model.safetensors"),
            },
        ),
    ]
)

DEFAULT_TAGGER_MODEL = "wd-convnext-tagger-v3"

STRENGTH_TIERS: tuple[dict[str, Any], ...] = (
    {
        "min_score": 0.85,
        "key": "very_high",
        "label": "Very strong (>=85%)",
        "accent": "#22c55e",
        "bg": "#15803d",
        "bg_hover": "#166534",
        "border": "#4ade80",
        "border_hover": "#86efac",
        "inactive_border": "#22c55e",
    },
    {
        "min_score": 0.65,
        "key": "high",
        "label": "Strong (65-84%)",
        "accent": "#06b6d4",
        "bg": "#0e7490",
        "bg_hover": "#155e75",
        "border": "#22d3ee",
        "border_hover": "#67e8f9",
        "inactive_border": "#06b6d4",
    },
    {
        "min_score": 0.45,
        "key": "medium",
        "label": "Medium (45-64%)",
        "accent": "#f59e0b",
        "bg": "#b45309",
        "bg_hover": "#92400e",
        "border": "#fbbf24",
        "border_hover": "#fcd34d",
        "inactive_border": "#f59e0b",
    },
    {
        "min_score": 0.25,
        "key": "low",
        "label": "Moderate (25-44%)",
        "accent": "#f97316",
        "bg": "#c2410c",
        "bg_hover": "#9a3412",
        "border": "#fb923c",
        "border_hover": "#fdba74",
        "inactive_border": "#f97316",
    },
    {
        "min_score": 0.00,
        "key": "very_low",
        "label": "Weak (<25%)",
        "accent": "#ef4444",
        "bg": "#b91c1c",
        "bg_hover": "#991b1b",
        "border": "#f87171",
        "border_hover": "#fca5a5",
        "inactive_border": "#ef4444",
    },
)


def strength_tier_for_score(score: float) -> dict[str, Any]:
    """Return the strength color/label descriptor matching a tag confidence score."""
    val = float(score or 0.0)
    for tier in STRENGTH_TIERS:
        if val >= float(tier["min_score"]):
            return tier
    return STRENGTH_TIERS[-1]


KAOMOJI: frozenset[str] = frozenset(
    {
        "0_0",
        "(o)_(o)",
        "+_+",
        "+_-",
        "._.",
        "<o>_<o>",
        "<|>_<|>",
        "=_=",
        ">_<",
        "3_3",
        "6_9",
        ">_o",
        "@_@",
        "^_^",
        "o_o",
        "u_u",
        "x_x",
        "|_|",
        "||_||",
        "0_o",
        "o_0",
        "n_n",
        "-_-",
        ";_;",
        "T_T",
        "Q_Q",
        "X_X",
        "U_U",
    }
)

RATING_CATEGORIES: frozenset[int] = frozenset({9})
GENERAL_CATEGORIES: frozenset[int] = frozenset({0})
CHARACTER_CATEGORIES: frozenset[int] = frozenset({4})


@dataclass(frozen=True)
class PadInfo:
    """Mapping between original image dimensions and padded square input."""

    orig_w: int
    orig_h: int
    max_dim: int
    pad_left: int
    pad_top: int
    target_size: int


@dataclass(frozen=True)
class DetectedRegion:
    """Normalized [0, 1] bounding box and peak inside the unpadded original image."""

    x1: float
    y1: float
    x2: float
    y2: float
    peak_x: float
    peak_y: float
    peak_score: float
    area_fraction: float


@dataclass
class TagPrediction:
    """Single predicted tag with confidence, localization sharpness, and regions."""

    index: int
    raw_name: str
    category: int
    score: float
    localization_score: float = 0.0
    regions: list[DetectedRegion] = field(default_factory=list)

    def formatted_name(self, replace_underscores: bool = True) -> str:
        """Return display/output tag string respecting kaomoji underscores."""
        return format_tag_name(self.raw_name, replace_underscores=replace_underscores)


@dataclass
class TaggingResult:
    """Full inference result including raw spatial CAM grids for interactive inspection."""

    image_path: str
    orig_size: tuple[int, int]
    pad_info: PadInfo
    model_key: str
    elapsed_ms: float
    ratings: list[TagPrediction]
    characters: list[TagPrediction]
    general: list[TagPrediction]
    raw_cams: dict[int, np.ndarray] = field(default_factory=dict)
    _heatmap_cache: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    _region_cache: dict[tuple[int, float], list[DetectedRegion]] = field(
        default_factory=dict, repr=False
    )

    def all_predictions(self) -> list[TagPrediction]:
        """Return all cached general + character predictions sorted by score descending."""
        combined = list(self.general) + list(self.characters)
        combined.sort(key=lambda item: item.score, reverse=True)
        return combined

    def get_prediction(self, tag_index: int) -> TagPrediction | None:
        """Find a prediction by vocabulary index."""
        for item in self.general:
            if item.index == tag_index:
                return item
        for item in self.characters:
            if item.index == tag_index:
                return item
        for item in self.ratings:
            if item.index == tag_index:
                return item
        return None

    def get_heatmap(self, tag_index: int, out_long_side: int = 224) -> np.ndarray | None:
        """Return unpadded 2D float32 heatmap in [0, 1] matching original image aspect."""
        if out_long_side == 224 and tag_index in self._heatmap_cache:
            return self._heatmap_cache[tag_index]
        raw = self.raw_cams.get(tag_index)
        if raw is None:
            return None
        hm = unpad_cam_to_image_aspect(raw, self.pad_info, out_long_side=out_long_side)
        if out_long_side == 224:
            self._heatmap_cache[tag_index] = hm
        return hm

    def get_regions(
        self,
        tag_index: int,
        threshold: float = 0.45,
        min_area_fraction: float = 0.004,
        max_regions: int = 3,
    ) -> list[DetectedRegion]:
        """Return extracted bounding boxes for a tag in normalized [0, 1] image coords."""
        key = (int(tag_index), round(float(threshold), 3))
        if key in self._region_cache:
            return self._region_cache[key]
        hm = self.get_heatmap(tag_index)
        if hm is None:
            return []
        regions = extract_regions_from_heatmap(
            hm,
            threshold=threshold,
            min_area_fraction=min_area_fraction,
            max_regions=max_regions,
        )
        self._region_cache[key] = regions
        return regions

    def filtered_tags(
        self,
        general_threshold: float = 0.35,
        character_threshold: float = 0.85,
        include_characters: bool = True,
    ) -> list[TagPrediction]:
        """Filter character and general predictions by active thresholds."""
        out: list[TagPrediction] = []
        if include_characters:
            for item in self.characters:
                if item.score >= character_threshold:
                    out.append(item)
        for item in self.general:
            if item.score >= general_threshold:
                out.append(item)
        out.sort(key=lambda item: item.score, reverse=True)
        return out

    def tags_at_point(
        self,
        nx: float,
        ny: float,
        *,
        general_threshold: float = 0.35,
        character_threshold: float = 0.85,
        include_characters: bool = True,
        min_local_activation: float = 0.30,
        top_k: int = 12,
    ) -> list[tuple[TagPrediction, float]]:
        """Return tags whose spatial CAM activates strongly at normalized image point (nx, ny)."""
        nx_c = float(np.clip(nx, 0.0, 1.0))
        ny_c = float(np.clip(ny, 0.0, 1.0))
        candidates = self.filtered_tags(
            general_threshold=general_threshold,
            character_threshold=character_threshold,
            include_characters=include_characters,
        )
        hits: list[tuple[TagPrediction, float]] = []
        for pred in candidates:
            hm = self.get_heatmap(pred.index)
            if hm is None or hm.size == 0:
                continue
            h, w = hm.shape[:2]
            py = int(np.clip(round(ny_c * (h - 1)), 0, h - 1))
            px = int(np.clip(round(nx_c * (w - 1)), 0, w - 1))
            y0 = max(0, py - 1)
            y1 = min(h, py + 2)
            x0 = max(0, px - 1)
            x1 = min(w, px + 2)
            local_val = float(hm[y0:y1, x0:x1].max())
            if local_val >= min_local_activation:
                hits.append((pred, local_val))
        hits.sort(
            key=lambda pair: (pair[1] * (0.45 + 0.55 * pair[0].score), pair[0].score),
            reverse=True,
        )
        if top_k > 0:
            hits = hits[:top_k]
        return hits


def format_tag_name(raw_name: str, replace_underscores: bool = True) -> str:
    """Format a Danbooru tag name, preserving kaomoji underscores."""
    name = str(raw_name or "").strip()
    if not replace_underscores or not name or name in KAOMOJI:
        return name
    return name.replace("_", " ")


def normalize_tag_key(tag: str) -> str:
    """Normalize a tag string for case- and underscore-insensitive comparisons."""
    return str(tag or "").strip().lower().replace("_", " ")


def get_tagger_model_spec(model_key: str) -> dict[str, Any]:
    """Return metadata specification for a supported tagger model."""
    key = str(model_key or DEFAULT_TAGGER_MODEL).strip()
    if key not in TAGGER_MODELS:
        raise ValueError(f"Unknown tagger model: {key}")
    return dict(TAGGER_MODELS[key])


def get_tagger_model_dir(model_key: str, base_dir: Path | str | None = None) -> Path:
    """Return local folder `<models_dir>/taggers/<model_key>`."""
    spec = get_tagger_model_spec(model_key)
    root = Path(base_dir) if base_dir is not None else get_default_taggers_dir()
    return root / spec["key"]


def is_model_downloaded(model_key: str, base_dir: Path | str | None = None) -> bool:
    """Return True when weights and vocabulary CSV are present locally."""
    try:
        model_dir = get_tagger_model_dir(model_key, base_dir=base_dir)
    except ValueError:
        return False
    weights = model_dir / "model.safetensors"
    tags_csv = model_dir / "selected_tags.csv"
    return (
        weights.is_file()
        and weights.stat().st_size > 1_000_000
        and tags_csv.is_file()
        and tags_csv.stat().st_size > 100
    )


def get_model_download_items(
    model_key: str, base_dir: Path | str | None = None
) -> list[dict[str, Any]]:
    """Return list of missing files to download for the selected tagger model."""
    spec = get_tagger_model_spec(model_key)
    model_dir = get_tagger_model_dir(model_key, base_dir=base_dir)
    repo_id = spec["repo_id"]
    items: list[dict[str, Any]] = []
    for filename in spec["files"]:
        dest = model_dir / filename
        min_bytes = 1_000_000 if filename == "model.safetensors" else 50
        if dest.is_file() and dest.stat().st_size >= min_bytes:
            continue
        items.append(
            {
                "filename": filename,
                "dest": dest,
                "url": f"https://huggingface.co/{repo_id}/resolve/main/{filename}?download=true",
            }
        )
    return items


def download_file_with_resume(
    url: str,
    dest: Path | str,
    *,
    stop_event: threading.Event | None = None,
    progress_callback=None,
    log_callback=None,
    prefix: str = "",
    filename: str = "",
    expected_size: int = 0,
    timeout: int = 30,
    max_retries: int = 15,
    chunk_size: int = 1024 * 1024,
) -> bool:
    """Download a file to dest using a .part file, HTTP Range resume, and automatic retries."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    display_name = filename or dest.name
    consecutive_failures = 0

    while True:
        if stop_event is not None and stop_event.is_set():
            return False

        existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
        if expected_size > 0 and existing_bytes > expected_size:
            try:
                part_path.unlink(missing_ok=True)
            except OSError:
                pass
            existing_bytes = 0

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "*/*",
            "Accept-Encoding": "identity",
        }
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"
            if log_callback and consecutive_failures == 0:
                log_callback(
                    f"Resuming {display_name} from {existing_bytes / (1024 * 1024):.1f} MB..."
                )

        req = urllib.request.Request(url, headers=headers)
        try:
            try:
                resp_ctx = urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as http_err:
                if http_err.code == 416 and existing_bytes > 0:
                    if expected_size > 0 and existing_bytes < expected_size:
                        part_path.unlink(missing_ok=True)
                        continue
                    if dest.exists():
                        dest.unlink(missing_ok=True)
                    part_path.replace(dest)
                    return True
                raise

            bytes_in_session = 0
            with resp_ctx as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                content_len = int(resp.headers.get("content-length") or 0)
                if status == 206 and existing_bytes > 0:
                    mode = "ab"
                    done = existing_bytes
                    content_range = resp.headers.get("Content-Range") or ""
                    if "/" in content_range:
                        try:
                            total = int(content_range.rsplit("/", 1)[-1].strip())
                        except ValueError:
                            total = (
                                (existing_bytes + content_len)
                                if content_len > 0
                                else expected_size
                            )
                    else:
                        total = (
                            (existing_bytes + content_len)
                            if content_len > 0
                            else expected_size
                        )
                else:
                    mode = "wb"
                    done = 0
                    total = content_len or expected_size or 0

                with open(part_path, mode) as fh:
                    while True:
                        if stop_event is not None and stop_event.is_set():
                            return False
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        bytes_in_session += len(chunk)
                        if bytes_in_session >= 2 * 1024 * 1024:
                            consecutive_failures = 0
                        if progress_callback:
                            mb_done = done / (1024 * 1024)
                            tag_prefix = f"{prefix} " if prefix else ""
                            if total > 0:
                                mb_total = total / (1024 * 1024)
                                pct = int(done * 100 / max(total, 1))
                                msg = (
                                    f"{tag_prefix}{display_name}: "
                                    f"{mb_done:.1f} / {mb_total:.1f} MB ({pct}%)"
                                )
                            else:
                                msg = f"{tag_prefix}{display_name}: {mb_done:.1f} MB"
                            progress_callback(done, total, msg)

                if total > 0 and done < total:
                    raise IOError(
                        f"Connection closed before completion ({done}/{total} bytes)"
                    )

            if dest.exists():
                dest.unlink(missing_ok=True)
            part_path.replace(dest)
            return True

        except Exception as exc:
            if stop_event is not None and stop_event.is_set():
                return False
            consecutive_failures += 1
            if consecutive_failures > max_retries:
                raise RuntimeError(
                    f"Failed to download {display_name} after {max_retries} attempts: {exc}"
                ) from exc
            wait_s = min(15, 2 * consecutive_failures)
            if log_callback:
                log_callback(
                    f"Temporary failure downloading {display_name} ({exc}). "
                    f"Retry {consecutive_failures}/{max_retries} in {wait_s}s..."
                )
            end_wait = time.monotonic() + wait_s
            while time.monotonic() < end_wait:
                if stop_event is not None and stop_event.is_set():
                    return False
                time.sleep(0.25)


def download_tagger_model(
    model_key: str,
    *,
    base_dir: Path | str | None = None,
    stop_event: threading.Event | None = None,
    progress_callback=None,
    log_callback=None,
) -> bool:
    """Download missing files for a WD Tagger v3 model into `<models_dir>/taggers/<model_key>`."""
    spec = get_tagger_model_spec(model_key)
    model_dir = get_tagger_model_dir(model_key, base_dir=base_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    items = get_model_download_items(model_key, base_dir=base_dir)
    if not items:
        if log_callback:
            log_callback(f"Model {spec['label']} is already ready at {model_dir}.")
        return True

    total = len(items)
    for idx, item in enumerate(items, start=1):
        if stop_event is not None and stop_event.is_set():
            return False
        if log_callback:
            log_callback(f"[{idx}/{total}] Downloading {item['filename']} from {spec['repo_id']}...")
        ok = download_file_with_resume(
            item["url"],
            item["dest"],
            stop_event=stop_event,
            progress_callback=progress_callback,
            log_callback=log_callback,
            prefix=f"[{idx}/{total}]",
            filename=item["filename"],
        )
        if not ok:
            return False
    if log_callback:
        log_callback(f"Model {spec['label']} downloaded successfully.")
    return True


def load_selected_tags(csv_path: Path | str) -> list[dict[str, Any]]:
    """Parse SmilingWolf `selected_tags.csv` into ordered tag descriptors."""
    path = Path(csv_path)
    tags: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            name = str(row.get("name") or "").strip()
            try:
                cat = int(row.get("category") or 0)
            except ValueError:
                cat = 0
            try:
                count = int(row.get("count") or 0)
            except ValueError:
                count = 0
            tags.append(
                {
                    "index": idx,
                    "name": name,
                    "category": cat,
                    "count": count,
                }
            )
    return tags


def preprocess_image(
    image_or_path: Path | str | Image.Image, target_size: int = 448
) -> tuple[np.ndarray, PadInfo]:
    """Pad image onto a white square, resize bicubic, convert RGB->BGR, and normalize."""
    if isinstance(image_or_path, Image.Image):
        img = image_or_path.copy()
    else:
        with Image.open(Path(image_or_path)) as opened:
            img = opened.copy()

    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[3])
        rgb = canvas
    else:
        rgb = img.convert("RGB")

    orig_w, orig_h = rgb.size
    max_dim = max(orig_w, orig_h, 1)
    pad_left = (max_dim - orig_w) // 2
    pad_top = (max_dim - orig_h) // 2

    square = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
    square.paste(rgb, (pad_left, pad_top))

    if max_dim != target_size:
        square = square.resize((target_size, target_size), Image.Resampling.BICUBIC)

    arr = np.asarray(square, dtype=np.float32) / 255.0
    # SmilingWolf WD v3 models expect BGR channel order (OpenCV convention).
    bgr = arr[..., ::-1]
    norm = (bgr - 0.5) / 0.5
    nchw = np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None, ...], dtype=np.float32)

    pad_info = PadInfo(
        orig_w=orig_w,
        orig_h=orig_h,
        max_dim=max_dim,
        pad_left=pad_left,
        pad_top=pad_top,
        target_size=target_size,
    )
    return nchw, pad_info


def normalize_raw_cam(
    raw_cam: np.ndarray, suppress_outliers: bool = False
) -> tuple[np.ndarray, float]:
    """Normalize a 2D spatial activation grid to [0, 1] and compute localization sharpness."""
    cam = np.asarray(raw_cam, dtype=np.float32)
    if cam.size == 0:
        return np.zeros((1, 1), dtype=np.float32), 0.0

    pos = np.maximum(cam, 0.0)
    if float(pos.max()) <= 1e-8:
        shifted = cam - float(cam.min())
        pos = np.maximum(shifted, 0.0)

    if suppress_outliers and pos.size >= 16:
        p95 = float(np.percentile(pos, 95))
        vmax = float(pos.max())
        if p95 > 1e-6 and vmax > 2.5 * p95:
            pos = np.minimum(pos, 2.5 * p95)

    vmax = float(pos.max())
    if vmax <= 1e-8:
        return np.zeros_like(pos, dtype=np.float32), 0.0

    norm = np.clip(pos / vmax, 0.0, 1.0).astype(np.float32)
    localization_score = float(np.clip(1.0 - float(norm.mean()), 0.0, 1.0))
    return norm, localization_score


def unpad_cam_to_image_aspect(
    cam_grid: np.ndarray, pad_info: PadInfo, out_long_side: int = 224
) -> np.ndarray:
    """Upsample a square CAM grid, smooth slightly, and crop to the unpadded image aspect."""
    grid = np.asarray(cam_grid, dtype=np.float32)
    if grid.ndim != 2 or grid.size == 0:
        return np.zeros((1, 1), dtype=np.float32)

    out_long_side = max(int(out_long_side), 32)
    u8 = np.clip(grid * 255.0, 0.0, 255.0).astype(np.uint8)
    upsampled = Image.fromarray(u8, mode="L").resize(
        (out_long_side, out_long_side), Image.Resampling.BICUBIC
    )
    arr = np.asarray(upsampled, dtype=np.float32) / 255.0
    arr = ndimage.gaussian_filter(arr, sigma=1.15)

    scale = out_long_side / float(max(pad_info.max_dim, 1))
    x0 = int(np.floor(pad_info.pad_left * scale))
    y0 = int(np.floor(pad_info.pad_top * scale))
    x1 = int(np.ceil((pad_info.pad_left + pad_info.orig_w) * scale))
    y1 = int(np.ceil((pad_info.pad_top + pad_info.orig_h) * scale))

    x0 = max(0, min(out_long_side - 1, x0))
    y0 = max(0, min(out_long_side - 1, y0))
    x1 = max(x0 + 1, min(out_long_side, x1))
    y1 = max(y0 + 1, min(out_long_side, y1))

    cropped = arr[y0:y1, x0:x1]
    cmax = float(cropped.max()) if cropped.size else 0.0
    if cmax <= 1e-6:
        return np.zeros_like(cropped, dtype=np.float32)
    return np.clip(cropped / cmax, 0.0, 1.0).astype(np.float32)


def extract_regions_from_heatmap(
    heatmap: np.ndarray,
    *,
    threshold: float = 0.45,
    min_area_fraction: float = 0.004,
    max_regions: int = 3,
) -> list[DetectedRegion]:
    """Extract top connected activation bounding boxes in normalized [0, 1] coordinates."""
    hm = np.asarray(heatmap, dtype=np.float32)
    if hm.ndim != 2 or hm.size == 0:
        return []
    h, w = hm.shape
    vmax = float(hm.max())
    if vmax < 0.05:
        return []

    eff_thresh = min(float(threshold), vmax * 0.85)
    mask = hm >= eff_thresh
    if not np.any(mask):
        return []

    labeled, num_features = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if num_features <= 0:
        return []

    total_px = float(h * w)
    peak_flat = int(np.argmax(hm))
    global_peak_y, global_peak_x = divmod(peak_flat, w)
    global_peak_label = int(labeled[global_peak_y, global_peak_x])

    regions: list[DetectedRegion] = []
    fallback_region: DetectedRegion | None = None
    for comp_id in range(1, num_features + 1):
        ys, xs = np.where(labeled == comp_id)
        if xs.size == 0:
            continue
        area_frac = float(xs.size) / total_px
        comp_vals = hm[ys, xs]
        best_local_idx = int(np.argmax(comp_vals))
        peak_score = float(comp_vals[best_local_idx])
        px = float(xs[best_local_idx] + 0.5) / float(w)
        py = float(ys[best_local_idx] + 0.5) / float(h)
        reg = DetectedRegion(
            x1=float(xs.min()) / float(w),
            y1=float(ys.min()) / float(h),
            x2=float(xs.max() + 1) / float(w),
            y2=float(ys.max() + 1) / float(h),
            peak_x=float(np.clip(px, 0.0, 1.0)),
            peak_y=float(np.clip(py, 0.0, 1.0)),
            peak_score=peak_score,
            area_fraction=area_frac,
        )
        if comp_id == global_peak_label:
            fallback_region = reg
        if area_frac >= min_area_fraction:
            regions.append(reg)

    if not regions and fallback_region is not None:
        regions.append(fallback_region)

    regions.sort(key=lambda r: (r.peak_score, r.area_fraction), reverse=True)
    if max_regions > 0:
        regions = regions[:max_regions]
    return regions


def _build_convnext_model(num_classes: int = 10861):
    """Build exact timm-compatible ConvNeXt-Base architecture matching WD ConvNeXt v3."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LayerNorm2d(nn.LayerNorm):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.permute(0, 2, 3, 1)
            x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
            return x.permute(0, 3, 1, 2)

    class ConvNeXtMLP(nn.Module):
        def __init__(self, dim: int, mlp_ratio: int = 4):
            super().__init__()
            hidden = int(dim * mlp_ratio)
            self.fc1 = nn.Linear(dim, hidden)
            self.act = nn.GELU(approximate="tanh")
            self.fc2 = nn.Linear(hidden, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.act(self.fc1(x)))

    class ConvNeXtBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.conv_dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
            self.norm = nn.LayerNorm(dim, eps=1e-6)
            self.mlp = ConvNeXtMLP(dim, mlp_ratio=4)
            self.gamma = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            shortcut = x
            x = self.conv_dw(x)
            x = x.permute(0, 2, 3, 1)
            x = self.norm(x)
            x = self.mlp(x)
            x = x * self.gamma
            x = x.permute(0, 3, 1, 2)
            return shortcut + x

    class ConvNeXtStage(nn.Module):
        def __init__(self, in_chs: int, out_chs: int, depth: int, downsample: bool):
            super().__init__()
            if downsample:
                self.downsample = nn.Sequential(
                    LayerNorm2d(in_chs, eps=1e-6),
                    nn.Conv2d(in_chs, out_chs, kernel_size=2, stride=2),
                )
            else:
                self.downsample = nn.Identity()
            self.blocks = nn.Sequential(*[ConvNeXtBlock(out_chs) for _ in range(depth)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.blocks(self.downsample(x))

    class ConvNeXtHead(nn.Module):
        def __init__(self, dim: int, classes: int):
            super().__init__()
            self.norm = nn.LayerNorm(dim, eps=1e-6)
            self.fc = nn.Linear(dim, classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pooled = x.mean(dim=(-2, -1))
            return self.fc(self.norm(pooled))

    class WDConvNeXtModel(nn.Module):
        def __init__(self, classes: int = 10861):
            super().__init__()
            dims = (128, 256, 512, 1024)
            depths = (3, 3, 27, 3)
            self.stem = nn.Sequential(
                nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
                LayerNorm2d(dims[0], eps=1e-6),
            )
            stages = []
            prev_dim = dims[0]
            for idx, (dim, depth) in enumerate(zip(dims, depths)):
                stages.append(
                    ConvNeXtStage(prev_dim, dim, depth=depth, downsample=(idx > 0))
                )
                prev_dim = dim
            self.stages = nn.Sequential(*stages)
            self.head = ConvNeXtHead(dims[-1], classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.stages(self.stem(x)))

        def forward_with_features(
            self, x: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            feat = self.stages(self.stem(x))
            spatial = feat[0].permute(1, 2, 0)
            pooled = spatial.mean(dim=(0, 1))
            pooled_std = torch.sqrt(
                pooled.var(unbiased=False) + self.head.norm.eps
            )
            logits = self.head.fc(self.head.norm(pooled.unsqueeze(0)))[0]
            return logits, spatial, pooled_std

        def compute_cams(
            self,
            spatial: torch.Tensor,
            pooled_std: torch.Tensor,
            tag_indices: list[int],
        ) -> torch.Tensor:
            if not tag_indices:
                return torch.empty((spatial.shape[0], spatial.shape[1], 0))
            idx_t = torch.as_tensor(tag_indices, dtype=torch.long, device=spatial.device)
            fc_w = self.head.fc.weight.index_select(0, idx_t)
            u = (self.head.norm.weight.unsqueeze(0) * fc_w) / pooled_std
            u = u - u.mean(dim=-1, keepdim=True)
            return torch.einsum("hwc,kc->hwk", spatial, u)

    return WDConvNeXtModel(classes=num_classes)


def _build_vit_model(
    num_classes: int = 10861,
    img_size: int = 448,
    patch_size: int = 16,
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
):
    """Build exact timm-compatible ViT-Base-448 (no class_token, avg pool) for WD ViT v3."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class PatchEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x).flatten(2).transpose(1, 2)

    class ViTAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            self.qkv = nn.Linear(embed_dim, embed_dim * 3)
            self.proj = nn.Linear(embed_dim, embed_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, chs = x.shape
            qkv = (
                self.qkv(x)
                .reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv.unbind(0)
            attn_out = F.scaled_dot_product_attention(q, k, v)
            attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, chs)
            return self.proj(attn_out)

    class ViTMLP(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = embed_dim * 4
            self.fc1 = nn.Linear(embed_dim, hidden)
            self.act = nn.GELU(approximate="tanh")
            self.fc2 = nn.Linear(hidden, embed_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.act(self.fc1(x)))

    class ViTBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
            self.attn = ViTAttention()
            self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
            self.mlp = ViTMLP()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            x = x + self.mlp(self.norm2(x))
            return x

    class WDViTModel(nn.Module):
        def __init__(self):
            super().__init__()
            num_patches = (img_size // patch_size) ** 2
            self.patch_embed = PatchEmbed()
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            self.blocks = nn.Sequential(*[ViTBlock() for _ in range(depth)])
            self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
            self.head = nn.Linear(embed_dim, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            tokens = self.norm(self.blocks(self.patch_embed(x) + self.pos_embed))
            return self.head(tokens.mean(dim=1))

        def forward_with_features(
            self, x: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, None]:
            tokens = self.norm(self.blocks(self.patch_embed(x) + self.pos_embed))[0]
            grid = int(round(tokens.shape[0] ** 0.5))
            spatial = tokens.reshape(grid, grid, -1)
            logits = self.head(tokens.mean(dim=0))
            return logits, spatial, None

        def compute_cams(
            self,
            spatial: torch.Tensor,
            _unused: Any,
            tag_indices: list[int],
        ) -> torch.Tensor:
            if not tag_indices:
                return torch.empty((spatial.shape[0], spatial.shape[1], 0))
            idx_t = torch.as_tensor(tag_indices, dtype=torch.long, device=spatial.device)
            w = self.head.weight.index_select(0, idx_t)
            return torch.einsum("hwc,kc->hwk", spatial, w)

    return WDViTModel()


def build_tagger_model(model_key: str, num_classes: int | None = None):
    """Instantiate the PyTorch model architecture for `model_key`."""
    spec = get_tagger_model_spec(model_key)
    classes = int(num_classes or spec["num_classes"])
    arch = spec["arch"]
    if arch == "convnext_base":
        return _build_convnext_model(num_classes=classes)
    if arch == "vit_base_patch16_448":
        return _build_vit_model(num_classes=classes, img_size=int(spec["input_size"]))
    raise ValueError(f"Unsupported architecture: {arch}")


_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: dict[str, Any] = {
    "key": None,
    "dir": None,
    "model": None,
    "tags": None,
    "device": None,
}


def _select_torch_device():
    import torch

    try:
        import comfy.model_management as mm  # type: ignore

        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unload_cached_model() -> None:
    """Release cached tagger weights from memory and encourage VRAM cleanup."""
    with _MODEL_LOCK:
        _CACHED_MODEL["key"] = None
        _CACHED_MODEL["dir"] = None
        _CACHED_MODEL["model"] = None
        _CACHED_MODEL["tags"] = None
        _CACHED_MODEL["device"] = None

    try:
        import comfy.model_management as mm  # type: ignore

        mm.soft_empty_cache()
        return
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _get_loaded_model(model_key: str, base_dir: Path | str | None = None):
    """Load (and cache) PyTorch model + vocabulary CSV from `<models_dir>/taggers/<model_key>`."""
    from safetensors.torch import load_file

    spec = get_tagger_model_spec(model_key)
    model_dir = get_tagger_model_dir(model_key, base_dir=base_dir)
    if not is_model_downloaded(model_key, base_dir=base_dir):
        raise FileNotFoundError(
            f"Model '{spec['label']}' not found in {model_dir}. Please download the model files first."
        )

    with _MODEL_LOCK:
        if (
            _CACHED_MODEL["model"] is not None
            and _CACHED_MODEL["key"] == spec["key"]
            and _CACHED_MODEL["dir"] == str(model_dir)
        ):
            return _CACHED_MODEL["model"], _CACHED_MODEL["tags"], _CACHED_MODEL["device"]

        tags = load_selected_tags(model_dir / "selected_tags.csv")
        model = build_tagger_model(spec["key"], num_classes=len(tags))
        state = load_file(str(model_dir / "model.safetensors"), device="cpu")
        model.load_state_dict(state, strict=True)
        device = _select_torch_device()
        model.to(device)
        model.eval()

        _CACHED_MODEL["key"] = spec["key"]
        _CACHED_MODEL["dir"] = str(model_dir)
        _CACHED_MODEL["model"] = model
        _CACHED_MODEL["tags"] = tags
        _CACHED_MODEL["device"] = device
        return model, tags, device


def tag_image(
    image_or_path: Path | str | Image.Image,
    model_key: str = DEFAULT_TAGGER_MODEL,
    *,
    base_dir: Path | str | None = None,
    floor_threshold: float = 0.10,
    max_cached_cams: int = 250,
) -> TaggingResult:
    """Run WD Tagger v3 inference and compute spatial CAM grids for all candidate tags."""
    import torch

    t0 = time.perf_counter()
    spec = get_tagger_model_spec(model_key)
    model, tags, device = _get_loaded_model(spec["key"], base_dir=base_dir)

    arr, pad_info = preprocess_image(image_or_path, target_size=int(spec["input_size"]))
    tensor = torch.from_numpy(arr).to(device)

    with torch.inference_mode():
        logits, spatial, aux = model.forward_with_features(tensor)
        probs = torch.sigmoid(logits).detach().cpu().numpy()

    ratings: list[TagPrediction] = []
    candidate_entries: list[tuple[int, dict[str, Any], float]] = []

    for idx, tag_info in enumerate(tags):
        score = float(probs[idx])
        cat = int(tag_info["category"])
        if cat in RATING_CATEGORIES:
            ratings.append(
                TagPrediction(
                    index=idx,
                    raw_name=tag_info["name"],
                    category=cat,
                    score=score,
                )
            )
        elif score >= floor_threshold and (
            cat in GENERAL_CATEGORIES or cat in CHARACTER_CATEGORIES
        ):
            candidate_entries.append((idx, tag_info, score))

    ratings.sort(key=lambda item: item.score, reverse=True)
    candidate_entries.sort(key=lambda item: item[2], reverse=True)
    if max_cached_cams > 0 and len(candidate_entries) > max_cached_cams:
        candidate_entries = candidate_entries[:max_cached_cams]

    cam_indices = [item[0] for item in candidate_entries]
    with torch.inference_mode():
        cams_tensor = model.compute_cams(spatial, aux, cam_indices)
        cams_np = cams_tensor.detach().cpu().numpy()

    suppress_outliers = spec["arch"].startswith("vit")
    raw_cams: dict[int, np.ndarray] = {}
    characters: list[TagPrediction] = []
    general: list[TagPrediction] = []

    for pos_idx, (tag_idx, tag_info, score) in enumerate(candidate_entries):
        norm_cam, loc_score = normalize_raw_cam(
            cams_np[:, :, pos_idx], suppress_outliers=suppress_outliers
        )
        raw_cams[tag_idx] = norm_cam
        pred = TagPrediction(
            index=tag_idx,
            raw_name=tag_info["name"],
            category=int(tag_info["category"]),
            score=score,
            localization_score=loc_score,
        )
        if pred.category in CHARACTER_CATEGORIES:
            characters.append(pred)
        else:
            general.append(pred)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    image_path = "" if isinstance(image_or_path, Image.Image) else str(image_or_path)
    return TaggingResult(
        image_path=image_path,
        orig_size=(pad_info.orig_w, pad_info.orig_h),
        pad_info=pad_info,
        model_key=spec["key"],
        elapsed_ms=elapsed_ms,
        ratings=ratings,
        characters=characters,
        general=general,
        raw_cams=raw_cams,
    )


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Parse a `#RRGGBB` string into an RGB tuple."""
    val = str(hex_color or "#22c55e").strip().lstrip("#")
    if len(val) == 3:
        val = "".join(ch * 2 for ch in val)
    if len(val) != 6:
        return (34, 197, 94)
    return (int(val[0:2], 16), int(val[2:4], 16), int(val[4:6], 16))


def lighten_rgb(rgb: tuple[int, int, int], factor: float = 1.35) -> tuple[int, int, int]:
    """Scale RGB brightness cleanly to match Qt's QColor.lighter(135)."""
    return tuple(int(min(255, round(c * factor))) for c in rgb)  # type: ignore[return-value]


def render_single_color_region_rgba(
    heatmap: np.ndarray, hex_color: str, opacity: float
) -> np.ndarray:
    """Convert a [0, 1] heatmap into a translucent single-color region tint with crisp contour."""
    hm = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    h, w = hm.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    t = np.clip((hm - 0.24) / 0.26, 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    core = 0.72 + 0.28 * np.clip((hm - 0.45) / 0.55, 0.0, 1.0)
    op = float(np.clip(opacity, 0.05, 1.0))
    alpha = smooth * core * (op * 0.80)

    r, g, b = hex_to_rgb(hex_color)
    rgba[..., 0] = r
    rgba[..., 1] = g
    rgba[..., 2] = b
    rgba[..., 3] = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)

    mask = hm >= 0.42
    if np.any(mask):
        eroded = ndimage.binary_erosion(mask, iterations=2)
        border = mask & ~eroded
        if np.any(border):
            lr, lg, lb = lighten_rgb((r, g, b), 1.35)
            border_alpha = int(round(min(1.0, op + 0.30) * 255.0))
            rgba[border, 0] = lr
            rgba[border, 1] = lg
            rgba[border, 2] = lb
            rgba[border, 3] = np.maximum(rgba[border, 3], border_alpha)

    return rgba


def render_turbo_colormap_rgba(heatmap: np.ndarray, opacity: float) -> np.ndarray:
    """Convert a 2D [0, 1] float32 heatmap into a transparent thermal RGBA uint8 array."""
    hm = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    h, w = hm.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    t = np.clip((hm - 0.16) / 0.84, 0.0, 1.0)
    r = np.clip(1.6 * t - 0.35, 0.0, 1.0)
    g = np.clip(np.sin(np.pi * np.power(t, 0.85)) * 1.15, 0.0, 1.0)
    b = np.clip(1.0 - 1.7 * t, 0.0, 1.0) * (t > 0.0)
    alpha = np.power(t, 0.85) * float(np.clip(opacity, 0.05, 1.0))

    rgba[..., 0] = (r * 255.0).astype(np.uint8)
    rgba[..., 1] = (g * 255.0).astype(np.uint8)
    rgba[..., 2] = (b * 255.0).astype(np.uint8)
    rgba[..., 3] = (alpha * 255.0).astype(np.uint8)
    return rgba


def build_combined_mask(
    result: TaggingResult,
    tag_indices: list[int],
    *,
    threshold: float = 0.0,
) -> np.ndarray:
    """Build a (orig_h, orig_w) float32 [0, 1] mask from selected tag CAM heatmaps."""
    orig_w, orig_h = result.orig_size
    orig_w = max(int(orig_w), 1)
    orig_h = max(int(orig_h), 1)

    heatmaps: list[np.ndarray] = []
    for idx in tag_indices:
        hm = result.get_heatmap(int(idx))
        if hm is not None and hm.size > 0:
            heatmaps.append(hm)

    if not heatmaps:
        return np.zeros((orig_h, orig_w), dtype=np.float32)

    combined = np.maximum.reduce(heatmaps)
    u8 = np.clip(combined * 255.0, 0.0, 255.0).astype(np.uint8)
    resized = Image.fromarray(u8, mode="L").resize(
        (orig_w, orig_h), Image.Resampling.BICUBIC
    )
    mask = np.clip(np.asarray(resized, dtype=np.float32) / 255.0, 0.0, 1.0)
    if threshold > 0.0:
        mask = (mask >= float(threshold)).astype(np.float32)
    return mask.astype(np.float32)


def _rects_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def render_overlay_image(
    pil_image: Image.Image,
    result: TaggingResult,
    tag_indices: list[int],
    *,
    overlay_mode: str = "both",
    opacity: float = 0.60,
    replace_underscores: bool = True,
) -> Image.Image:
    """Composite spatial CAM heatmaps, bounding boxes, and pill labels onto `pil_image`."""
    base = pil_image.convert("RGBA")
    orig_w, orig_h = base.size
    mode = str(overlay_mode or "both")
    if mode == "none" or not tag_indices:
        return base.convert("RGB")

    entries: list[dict[str, Any]] = []
    for idx in tag_indices:
        pred = result.get_prediction(int(idx))
        if pred is None:
            continue
        hm = result.get_heatmap(pred.index)
        regions = result.get_regions(pred.index)
        if hm is None and not regions:
            continue
        tier = strength_tier_for_score(pred.score)
        entries.append(
            {
                "label": pred.formatted_name(replace_underscores=replace_underscores),
                "score": pred.score,
                "accent": tier["accent"],
                "heatmap": hm,
                "regions": regions,
            }
        )

    if not entries:
        return base.convert("RGB")

    # 1) Spatial region tint / thermal heatmap composite
    if mode in ("both", "tint", "all_boxes"):
        scale = 0.55 if mode == "all_boxes" else 1.0
        for entry in entries:
            hm = entry["heatmap"]
            if hm is None:
                continue
            rgba = render_single_color_region_rgba(
                hm, entry["accent"], float(opacity) * scale
            )
            ov = Image.fromarray(rgba, mode="RGBA").resize(
                (orig_w, orig_h), Image.Resampling.BILINEAR
            )
            base = Image.alpha_composite(base, ov)
    elif mode in ("heatmap_box", "heatmap"):
        heatmaps = [e["heatmap"] for e in entries if e["heatmap"] is not None]
        if heatmaps:
            combined = np.maximum.reduce(heatmaps)
            rgba = render_turbo_colormap_rgba(combined, float(opacity))
            ov = Image.fromarray(rgba, mode="RGBA").resize(
                (orig_w, orig_h), Image.Resampling.BILINEAR
            )
            base = Image.alpha_composite(base, ov)

    # 2) Bounding boxes, corner ticks, and non-overlapping pill labels
    if mode in ("both", "boxes", "heatmap_box", "all_boxes"):
        box_layer = Image.new("RGBA", (orig_w, orig_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(box_layer, "RGBA")
        font = ImageFont.load_default()
        placed_pills: list[tuple[float, float, float, float]] = []

        for entry_idx, entry in enumerate(entries):
            regions = entry["regions"] or []
            if not regions:
                continue
            rgb = hex_to_rgb(entry["accent"])
            light_rgb = lighten_rgb(rgb, 1.35)
            is_active = entry_idx == len(entries) - 1
            label_text = f"{entry['label']} {int(round(entry['score'] * 100))}%"

            fill_alpha = (
                (14 if is_active else 8)
                if mode in ("both", "all_boxes")
                else (38 if is_active else 20)
            )
            pen_w = 3 if is_active else 2

            for reg_idx, reg in enumerate(regions):
                x1 = max(0.0, min(float(orig_w - 1), reg.x1 * orig_w))
                y1 = max(0.0, min(float(orig_h - 1), reg.y1 * orig_h))
                x2 = max(x1 + 8.0, min(float(orig_w), reg.x2 * orig_w))
                y2 = max(y1 + 8.0, min(float(orig_h), reg.y2 * orig_h))

                draw.rounded_rectangle(
                    [x1, y1, x2, y2],
                    radius=4,
                    fill=(*rgb, fill_alpha),
                    outline=(*rgb, 255),
                    width=pen_w,
                )

                tick = min(12.0, (x2 - x1) * 0.25, (y2 - y1) * 0.25)
                if tick >= 4.0:
                    tw = pen_w + 1
                    draw.line([(x1, y1), (x1 + tick, y1)], fill=(*light_rgb, 255), width=tw)
                    draw.line([(x1, y1), (x1, y1 + tick)], fill=(*light_rgb, 255), width=tw)
                    draw.line([(x2, y1), (x2 - tick, y1)], fill=(*light_rgb, 255), width=tw)
                    draw.line([(x2, y1), (x2, y1 + tick)], fill=(*light_rgb, 255), width=tw)
                    draw.line([(x1, y2), (x1 + tick, y2)], fill=(*light_rgb, 255), width=tw)
                    draw.line([(x1, y2), (x1, y2 - tick)], fill=(*light_rgb, 255), width=tw)
                    draw.line([(x2, y2), (x2 - tick, y2)], fill=(*light_rgb, 255), width=tw)
                    draw.line([(x2, y2), (x2, y2 - tick)], fill=(*light_rgb, 255), width=tw)

                if reg_idx > 0 and not is_active:
                    continue

                tb = draw.textbbox((0, 0), label_text, font=font)
                tw_px = float(tb[2] - tb[0]) + 14.0
                th_px = float(tb[3] - tb[1]) + 8.0
                px = min(max(2.0, x1), max(2.0, orig_w - tw_px - 2.0))
                py = y1 - th_px - 3.0
                if py < 2.0:
                    py = min(y1 + 4.0, max(2.0, orig_h - th_px - 2.0))

                pill = (px, py, px + tw_px, py + th_px)
                for _ in range(8):
                    if not any(_rects_intersect(pill, prev) for prev in placed_pills):
                        break
                    ny1 = pill[1] + th_px + 3.0
                    ny2 = ny1 + th_px
                    if ny2 > orig_h - 2.0:
                        ny1 = max(2.0, min(y1 + 4.0, orig_h - th_px - 2.0))
                        ny2 = ny1 + th_px
                        pill = (pill[0], ny1, pill[2], ny2)
                        break
                    pill = (pill[0], ny1, pill[2], ny2)
                placed_pills.append(pill)

                draw.rounded_rectangle(
                    [pill[0], pill[1], pill[2], pill[3]],
                    radius=5,
                    fill=(13, 17, 26, 225),
                    outline=(*rgb, 255),
                    width=1,
                )
                draw.text(
                    (pill[0] + 7.0, pill[1] + 4.0),
                    label_text,
                    fill=(248, 250, 252, 255),
                    font=font,
                )

        base = Image.alpha_composite(base, box_layer)

    return base.convert("RGB")


def serialize_tagging_result(
    result: TaggingResult,
    *,
    session_id: str = "",
    image_url: str = "",
    image_info: dict[str, Any] | None = None,
    image_hash: str = "",
) -> dict[str, Any]:
    """Serialize a TaggingResult and compact uint8 CAM grids into a JSON-ready dict."""
    preds = result.all_predictions()
    tags_out: list[dict[str, Any]] = []
    cam_planes: list[np.ndarray] = []
    grid_h = 0
    grid_w = 0

    for pred in preds:
        raw = result.raw_cams.get(pred.index)
        if raw is not None and raw.ndim == 2 and raw.size > 0:
            if grid_h == 0:
                grid_h, grid_w = int(raw.shape[0]), int(raw.shape[1])
            if raw.shape == (grid_h, grid_w):
                cam_planes.append(
                    np.clip(np.round(raw * 255.0), 0.0, 255.0).astype(np.uint8)
                )
            else:
                cam_planes.append(np.zeros((grid_h, grid_w), dtype=np.uint8))
        elif grid_h > 0 and grid_w > 0:
            cam_planes.append(np.zeros((grid_h, grid_w), dtype=np.uint8))

        regions = result.get_regions(pred.index)
        tags_out.append(
            {
                "index": int(pred.index),
                "raw_name": pred.raw_name,
                "category": int(pred.category),
                "group": tag_groups.classify_tag(pred.raw_name, pred.category),
                "score": round(float(pred.score), 5),
                "localization_score": round(float(pred.localization_score), 4),
                "regions": [
                    [
                        round(float(r.x1), 5),
                        round(float(r.y1), 5),
                        round(float(r.x2), 5),
                        round(float(r.y2), 5),
                        round(float(r.peak_x), 5),
                        round(float(r.peak_y), 5),
                        round(float(r.peak_score), 4),
                        round(float(r.area_fraction), 5),
                    ]
                    for r in regions
                ],
            }
        )

    if cam_planes and grid_h > 0 and grid_w > 0:
        stacked = np.ascontiguousarray(np.stack(cam_planes, axis=0), dtype=np.uint8)
        cams_b64 = base64.b64encode(stacked.tobytes()).decode("ascii")
    else:
        cams_b64 = ""
        grid_h = 0
        grid_w = 0

    return {
        "session_id": session_id,
        "image_url": image_url,
        "image_info": image_info or {},
        "image_hash": image_hash,
        "model_key": result.model_key,
        "elapsed_ms": round(float(result.elapsed_ms), 1),
        "orig_size": [int(result.orig_size[0]), int(result.orig_size[1])],
        "pad_info": {
            "orig_w": int(result.pad_info.orig_w),
            "orig_h": int(result.pad_info.orig_h),
            "max_dim": int(result.pad_info.max_dim),
            "pad_left": int(result.pad_info.pad_left),
            "pad_top": int(result.pad_info.pad_top),
            "target_size": int(result.pad_info.target_size),
        },
        "ratings": [
            {
                "index": int(r.index),
                "raw_name": r.raw_name,
                "score": round(float(r.score), 5),
            }
            for r in result.ratings
        ],
        "tags": tags_out,
        "cam_grid_size": [grid_h, grid_w],
        "cams_b64": cams_b64,
    }

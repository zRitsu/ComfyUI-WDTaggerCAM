"""ComfyUI HTTP API routes, session cache, and background downloader for WD Tagger CAM."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import hashlib
import io
import logging
from pathlib import Path
import tempfile
import threading
from typing import Any
from urllib.parse import quote
import uuid

from PIL import Image, ImageOps

from . import tagger_engine

logger = logging.getLogger(__name__)

MAX_SESSIONS = 24
_SESSION_LOCK = threading.Lock()
_SESSIONS: "OrderedDict[str, dict[str, Any]]" = OrderedDict()

_DOWNLOAD_LOCK = threading.Lock()
_DOWNLOAD_THREAD: threading.Thread | None = None
_DOWNLOAD_STOP_EVENT: threading.Event | None = None
_DOWNLOAD_STATUS: dict[str, Any] = {
    "running": False,
    "model_key": "",
    "downloaded": 0,
    "total": 0,
    "percent": 0,
    "message": "",
    "ok": None,
    "error": "",
}

_ROUTES_REGISTERED = False
_ALLOWED_FOLDER_TYPES = ("input", "temp", "output")


def _fallback_folder(folder_type: str) -> Path:
    base = Path(tempfile.gettempdir()) / "comfyui_wd_tagger_cam" / folder_type
    base.mkdir(parents=True, exist_ok=True)
    return base


def _get_folder_dir(folder_type: str) -> Path | None:
    if folder_type not in _ALLOWED_FOLDER_TYPES:
        return None
    try:
        import folder_paths  # type: ignore

        if folder_type == "input":
            return Path(folder_paths.get_input_directory())
        if folder_type == "temp":
            return Path(folder_paths.get_temp_directory())
        if folder_type == "output":
            return Path(folder_paths.get_output_directory())
    except Exception:
        pass
    return _fallback_folder(folder_type)


def resolve_comfy_image_path(
    filename: str, subfolder: str = "", folder_type: str = "temp"
) -> Path | None:
    """Safely resolve a ComfyUI image path within input/temp/output, blocking path traversal."""
    clean_name = str(filename or "").strip()
    if not clean_name or "\x00" in clean_name:
        return None
    if folder_type not in _ALLOWED_FOLDER_TYPES:
        return None

    base_dir = _get_folder_dir(folder_type)
    if base_dir is None:
        return None

    base_resolved = base_dir.resolve()
    clean_sub = str(subfolder or "").strip().lstrip("/\\")
    if "\x00" in clean_sub:
        return None

    candidate = (base_resolved / clean_sub / clean_name) if clean_sub else (base_resolved / clean_name)
    try:
        resolved = candidate.resolve()
    except OSError:
        return None

    if not resolved.is_relative_to(base_resolved):
        return None
    if not resolved.is_file():
        return None
    return resolved


def compute_image_hash(pil_image: Image.Image) -> str:
    """Compute a fast deterministic SHA-1 digest from a 64x64 RGB thumbnail."""
    thumb = ImageOps.exif_transpose(pil_image).convert("RGB").resize(
        (64, 64), Image.Resampling.BILINEAR
    )
    return hashlib.sha1(thumb.tobytes()).hexdigest()


def save_temp_preview_image(
    pil_image: Image.Image, prefix: str = "wd_tagger_cam"
) -> tuple[Path, dict[str, str], str]:
    """Save a preview PNG in ComfyUI's temp directory and return (path, info, /view url)."""
    temp_dir = _get_folder_dir("temp") or _fallback_folder("temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}_{uuid.uuid4().hex[:12]}.png"
    dest = temp_dir / name
    ImageOps.exif_transpose(pil_image).convert("RGB").save(dest, format="PNG")
    info = {"filename": name, "subfolder": "", "type": "temp"}
    url = f"/view?filename={quote(name)}&type=temp"
    return dest, info, url


def store_session(
    result: tagger_engine.TaggingResult,
    *,
    image_path: str = "",
    image_info: dict[str, Any] | None = None,
    image_url: str = "",
    image_hash: str = "",
) -> tuple[str, dict[str, Any]]:
    """Cache a TaggingResult and its serialized frontend payload under a fresh session ID."""
    session_id = uuid.uuid4().hex[:16]
    payload = tagger_engine.serialize_tagging_result(
        result,
        session_id=session_id,
        image_url=image_url,
        image_info=image_info,
        image_hash=image_hash,
    )
    entry = {
        "session_id": session_id,
        "result": result,
        "image_path": str(image_path or ""),
        "image_info": dict(image_info or {}),
        "image_url": str(image_url or ""),
        "image_hash": str(image_hash or ""),
        "payload": payload,
    }
    with _SESSION_LOCK:
        _SESSIONS[session_id] = entry
        _SESSIONS.move_to_end(session_id)
        while len(_SESSIONS) > MAX_SESSIONS:
            _SESSIONS.popitem(last=False)
    return session_id, payload


def get_session(session_id: str) -> dict[str, Any] | None:
    """Retrieve a cached tagging session by ID, refreshing LRU order."""
    sid = str(session_id or "").strip()
    if not sid:
        return None
    with _SESSION_LOCK:
        entry = _SESSIONS.get(sid)
        if entry is not None:
            _SESSIONS.move_to_end(sid)
        return entry


def find_session_by_hash_and_model(
    image_hash: str, model_key: str
) -> dict[str, Any] | None:
    """Find the most recent cached session matching both image hash and model key."""
    if not image_hash or not model_key:
        return None
    with _SESSION_LOCK:
        for sid in reversed(_SESSIONS):
            entry = _SESSIONS[sid]
            res = entry.get("result")
            if (
                entry.get("image_hash") == image_hash
                and res is not None
                and res.model_key == model_key
            ):
                _SESSIONS.move_to_end(sid)
                return entry
    return None


def clear_sessions() -> None:
    """Clear all cached tagging sessions (primarily for unit tests)."""
    with _SESSION_LOCK:
        _SESSIONS.clear()


def _download_snapshot() -> dict[str, Any]:
    with _DOWNLOAD_LOCK:
        return dict(_DOWNLOAD_STATUS)


def _emit_download_status() -> dict[str, Any]:
    snap = _download_snapshot()
    try:
        import server  # type: ignore

        ps = getattr(server.PromptServer, "instance", None)
        if ps is not None:
            ps.send_sync("wd_tagger_cam.download_progress", snap)
    except Exception:
        pass
    return snap


def _run_download_thread(model_key: str, stop_event: threading.Event) -> None:
    global _DOWNLOAD_THREAD, _DOWNLOAD_STOP_EVENT

    def _on_progress(downloaded, total, msg: str) -> None:
        dl = int(downloaded or 0)
        tot = int(total or 0)
        pct = int(min(100, round(dl * 100.0 / tot))) if tot > 0 else 0
        with _DOWNLOAD_LOCK:
            _DOWNLOAD_STATUS.update(
                {
                    "downloaded": dl,
                    "total": tot,
                    "percent": pct,
                    "message": str(msg or ""),
                }
            )
        _emit_download_status()

    def _on_log(msg: str) -> None:
        with _DOWNLOAD_LOCK:
            _DOWNLOAD_STATUS["message"] = str(msg or "")
        _emit_download_status()

    try:
        ok = tagger_engine.download_tagger_model(
            model_key,
            stop_event=stop_event,
            progress_callback=_on_progress,
            log_callback=_on_log,
        )
        with _DOWNLOAD_LOCK:
            _DOWNLOAD_STATUS.update(
                {
                    "running": False,
                    "ok": bool(ok),
                    "percent": 100 if ok else _DOWNLOAD_STATUS.get("percent", 0),
                    "message": "Model ready for use." if ok else "Download cancelled.",
                    "error": "",
                }
            )
    except Exception as exc:
        logger.exception("WD Tagger model download failed")
        with _DOWNLOAD_LOCK:
            _DOWNLOAD_STATUS.update(
                {
                    "running": False,
                    "ok": False,
                    "message": f"Download error: {exc}",
                    "error": str(exc),
                }
            )
    finally:
        with _DOWNLOAD_LOCK:
            _DOWNLOAD_THREAD = None
            _DOWNLOAD_STOP_EVENT = None
        _emit_download_status()


def start_model_download(model_key: str) -> dict[str, Any]:
    """Start a background model download if one is not already active."""
    global _DOWNLOAD_THREAD, _DOWNLOAD_STOP_EVENT
    spec = tagger_engine.get_tagger_model_spec(model_key)
    key = spec["key"]

    if tagger_engine.is_model_downloaded(key):
        return {
            "started": False,
            "already_ready": True,
            "status": _download_snapshot(),
        }

    with _DOWNLOAD_LOCK:
        if _DOWNLOAD_THREAD is not None and _DOWNLOAD_THREAD.is_alive():
            return {
                "started": False,
                "already_ready": False,
                "status": dict(_DOWNLOAD_STATUS),
            }
        stop_event = threading.Event()
        _DOWNLOAD_STOP_EVENT = stop_event
        _DOWNLOAD_STATUS.update(
            {
                "running": True,
                "model_key": key,
                "downloaded": 0,
                "total": 0,
                "percent": 0,
                "message": f"Starting download for {spec['label']}...",
                "ok": None,
                "error": "",
            }
        )
        thread = threading.Thread(
            target=_run_download_thread,
            args=(key, stop_event),
            name=f"wd-tagger-dl-{key}",
            daemon=True,
        )
        _DOWNLOAD_THREAD = thread
        thread.start()
        snap = dict(_DOWNLOAD_STATUS)

    _emit_download_status()
    return {"started": True, "already_ready": False, "status": snap}


def cancel_model_download() -> dict[str, Any]:
    """Request cancellation of the active model download thread, if any."""
    with _DOWNLOAD_LOCK:
        ev = _DOWNLOAD_STOP_EVENT
        if ev is not None:
            ev.set()
            _DOWNLOAD_STATUS["message"] = "Cancelling download..."
        snap = dict(_DOWNLOAD_STATUS)
    _emit_download_status()
    return {"cancelling": ev is not None, "status": snap}


def register_routes() -> bool:
    """Register HTTP endpoints on ComfyUI PromptServer when running inside ComfyUI."""
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return True

    try:
        from aiohttp import web  # type: ignore
        import server  # type: ignore
    except Exception:
        return False

    ps = getattr(server.PromptServer, "instance", None)
    if ps is None or getattr(ps, "routes", None) is None:
        return False

    routes = ps.routes

    @routes.get("/wd_tagger_cam/models")
    async def list_models(_request):
        models = []
        for key, spec in tagger_engine.TAGGER_MODELS.items():
            models.append(
                {
                    "key": key,
                    "label": spec["label"],
                    "approx_size_mb": spec["approx_size_mb"],
                    "downloaded": tagger_engine.is_model_downloaded(key),
                }
            )
        return web.json_response(
            {
                "models": models,
                "default_model": tagger_engine.DEFAULT_TAGGER_MODEL,
                "models_dir": str(tagger_engine.get_default_taggers_dir()),
                "download": _download_snapshot(),
            }
        )

    @routes.post("/wd_tagger_cam/download")
    async def download_model(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        model_key = str(body.get("model_key") or tagger_engine.DEFAULT_TAGGER_MODEL)
        try:
            res = start_model_download(model_key)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(res)

    @routes.post("/wd_tagger_cam/download/cancel")
    async def cancel_download(_request):
        return web.json_response(cancel_model_download())

    @routes.get("/wd_tagger_cam/download/status")
    async def download_status(_request):
        return web.json_response(_download_snapshot())

    @routes.post("/wd_tagger_cam/upload")
    async def upload_image(request):
        try:
            reader = await request.multipart()
        except Exception as exc:
            return web.json_response({"error": f"Invalid multipart request: {exc}"}, status=400)

        image_bytes: bytes | None = None
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "image":
                image_bytes = await part.read(decode=False)
                break

        if not image_bytes:
            return web.json_response({"error": "No image field provided."}, status=400)

        try:
            with Image.open(io.BytesIO(image_bytes)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(image_bytes)) as opened:
                pil_img = ImageOps.exif_transpose(opened).convert("RGB")
        except Exception as exc:
            return web.json_response({"error": f"Invalid image file: {exc}"}, status=400)

        img_hash = compute_image_hash(pil_img)
        _path, info, url = save_temp_preview_image(pil_img, prefix="wd_tagger_upload")
        return web.json_response(
            {
                "filename": info["filename"],
                "subfolder": info["subfolder"],
                "type": info["type"],
                "image_url": url,
                "image_hash": img_hash,
                "width": pil_img.width,
                "height": pil_img.height,
            }
        )

    @routes.post("/wd_tagger_cam/analyze")
    async def analyze_image(request):
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body."}, status=400)

        filename = str(body.get("filename") or "").strip()
        subfolder = str(body.get("subfolder") or "").strip()
        folder_type = str(body.get("type") or "temp").strip()
        model_key = str(body.get("model_key") or tagger_engine.DEFAULT_TAGGER_MODEL).strip()

        try:
            spec = tagger_engine.get_tagger_model_spec(model_key)
            model_key = spec["key"]
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

        image_path = resolve_comfy_image_path(filename, subfolder, folder_type)
        if image_path is None:
            return web.json_response(
                {"error": "Image not found or outside allowed ComfyUI directories."},
                status=404,
            )

        if not tagger_engine.is_model_downloaded(model_key):
            return web.json_response(
                {
                    "error": "model_not_downloaded",
                    "model_key": model_key,
                    "label": spec["label"],
                    "approx_size_mb": spec["approx_size_mb"],
                },
                status=409,
            )

        def _work():
            with Image.open(image_path) as opened:
                pil_img = ImageOps.exif_transpose(opened).convert("RGB")
                img_hash = compute_image_hash(pil_img)
            result = tagger_engine.tag_image(image_path, model_key=model_key)
            image_info = {
                "filename": filename,
                "subfolder": subfolder,
                "type": folder_type,
            }
            sub_q = f"&subfolder={quote(subfolder)}" if subfolder else ""
            image_url = f"/view?filename={quote(filename)}{sub_q}&type={quote(folder_type)}"
            _sid, payload = store_session(
                result,
                image_path=str(image_path),
                image_info=image_info,
                image_url=image_url,
                image_hash=img_hash,
            )
            return payload

        try:
            payload = await asyncio.to_thread(_work)
        except Exception as exc:
            logger.exception("WD Tagger CAM analysis failed")
            return web.json_response({"error": str(exc)}, status=500)

        return web.json_response(payload)

    @routes.get("/wd_tagger_cam/session/{session_id}")
    async def get_session_route(request):
        session_id = request.match_info.get("session_id", "")
        entry = get_session(session_id)
        if entry is None:
            return web.json_response({"error": "Session not found."}, status=404)
        return web.json_response(entry["payload"])

    @routes.post("/wd_tagger_cam/unload")
    async def unload_route(_request):
        tagger_engine.unload_cached_model()
        return web.json_response({"ok": True})

    _ROUTES_REGISTERED = True
    return True

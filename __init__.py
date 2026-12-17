"""ComfyUI-WDTaggerCAM: Interactive WD Tagger v3 with spatial CAM heatmaps and regions."""

from .nodes import (
    WDTaggerAnalyzeNode,
    WDTaggerCAMInspectorNode,
    WDTaggerCAMMaskOverlayNode,
    WDTaggerCAMNode,
    WDTaggerFilterNode,
)
from .server_routes import register_routes

NODE_CLASS_MAPPINGS = {
    "WDTaggerCAM": WDTaggerCAMNode,
    "WDTaggerAnalyze": WDTaggerAnalyzeNode,
    "WDTaggerFilter": WDTaggerFilterNode,
    "WDTaggerCAMInspector": WDTaggerCAMInspectorNode,
    "WDTaggerCAMMaskOverlay": WDTaggerCAMMaskOverlayNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WDTaggerCAM": "WD Tagger CAM",
    "WDTaggerAnalyze": "WD Tagger",
    "WDTaggerFilter": "WD Tagger Filter",
    "WDTaggerCAMInspector": "WD Tagger CAM Inspector",
    "WDTaggerCAMMaskOverlay": "WD Tagger CAM Mask & Overlay",
}

WEB_DIRECTORY = "./web"

register_routes()

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]

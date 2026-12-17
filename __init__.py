"""ComfyUI-WDTaggerCAM: Interactive WD Tagger v3 with spatial CAM heatmaps and regions."""

from .nodes import WDTaggerCAMNode
from .server_routes import register_routes

NODE_CLASS_MAPPINGS = {
    "WDTaggerCAM": WDTaggerCAMNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WDTaggerCAM": "WD Tagger CAM",
}

WEB_DIRECTORY = "./web"

register_routes()

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]

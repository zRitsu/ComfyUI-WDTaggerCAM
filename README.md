# ComfyUI-WDTaggerCAM

An interactive **WD Tagger v3** custom node for **ComfyUI** featuring pure-PyTorch inference (no `timm` or `onnxruntime` required), **spatial Class Activation Maps (CAM)**, connected bounding-box region extraction, **point-in-image tag inspection**, interactive tag curation, and spatial `MASK` + `IMAGE` overlay outputs.

## Screenshots

| Inline `WD Tagger CAM` Node | Fullscreen CAM Inspector (`Region + Box` & Group Chips) | Point Inspection HUD & Thermal Heatmap |
| :---: | :---: | :---: |
| ![Inline WD Tagger CAM Node](docs/screenshots/wd-tagger-node.png) | ![Fullscreen CAM Inspector with pinned regions and semantic group chips](docs/screenshots/inspector-regions.png) | ![Point-in-image inspection HUD with thermal heatmap](docs/screenshots/inspector-point-hud.png) |

## Features

- **Zero Extra Dependencies**: Runs directly on ComfyUI's bundled `torch`, `safetensors`, `numpy`, `Pillow`, and `scipy`.
- **Two Supported Backbones**:
  - `wd-convnext-tagger-v3` (`SmilingWolf/wd-convnext-tagger-v3`) - best spatial localization.
  - `wd-vit-tagger-v3` (`SmilingWolf/wd-vit-tagger-v3`) - 28×28 patch grid.
- **Interactive Node Widget & Fullscreen CAM Inspector**:
  - Upload, drag-and-drop, or paste (`Ctrl+V`) images directly inside the node or connect an upstream `IMAGE`.
  - **Spatial Overlays**: `both` (region tint + contour + box), `tint`, `boxes`, `heatmap_box` (thermal Turbo colormap + box), `heatmap`, `all_boxes` (top 10 localized regions), or `none`.
  - **Point Inspection**: Hover or click anywhere on the image inside the Inspector modal to see which tags activate at that exact point (with reticle + floating HUD).
  - **Interactive Tag Curation**: Filter by search, category (`All`, `General`, `Character`, `Most localized`), or semantic tag-group chips (`Subject`, `Appearance`, `Expression`, `Pose`, `Clothing`, `Camera`, `Background`, `Style`, `Character`, `Other`) with 1-click curation presets (`Swap Char`, `Pose + Scene`, `No Appearance`), toggle tags on/off, pin/unpin regions (`●`/`○`), copy tags, or export `.txt`.
  - **In-UI Model Downloader**: Download models directly to `ComfyUI/models/taggers/<model_key>/` with resume support and progress bar.
- **Modular Nodes + All-in-One Node**:
  - Use the lightweight modular nodes connected via `WD_TAGGER_DATA` (`WD Tagger` → `WD Tagger Filter` → `WD Tagger Category Split & Filter` → `WD Tagger CAM Inspector` → `WD Tagger CAM Mask & Overlay`), or keep using the all-in-one `WD Tagger CAM` node.
- **Ignore vs. Exclude Tags**:
  - `ignore_tags` (multiline, comma- or newline-separated): completely drops matching tags from `active_tags`, `inactive_tags`, UI tag pills/list/point-inspection, and CAM mask/overlay selection.
  - `exclude_tags`: moves matching tags from `active_tags` into `inactive_tags` (useful for negative prompts).
- **Pipeline Outputs**:
  - `active_tags` (`STRING`): Enabled tags above thresholds, optionally wrapped with `prefix` and `suffix`.
  - `inactive_tags` (`STRING`): Excluded or unchecked tags (useful for negative prompts).
  - `rating` (`STRING`): Top predicted rating (`general`, `sensitive`, `questionable`, or `explicit`).
  - `mask` (`MASK`): Combined spatial CAM mask for `mask_tags`, pinned tags, or the top localized active tag.
  - `overlay_image` (`IMAGE`): Input image composited with spatial CAM overlays, bounding boxes, and pill labels.

## Installation

1. Clone or place this folder inside `ComfyUI/custom_nodes/ComfyUI-WDTaggerCAM`.
2. Restart ComfyUI and refresh your browser (`Ctrl + Shift + R`).

No extra `pip install` step is needed.

## Model Directory

Models are stored in:

```text
ComfyUI/models/taggers/
├── wd-convnext-tagger-v3/
│   ├── config.json
│   ├── selected_tags.csv
│   └── model.safetensors
└── wd-vit-tagger-v3/
    ├── config.json
    ├── selected_tags.csv
    └── model.safetensors
```

You can download models directly from the **WD Tagger CAM Inspector** modal or let `auto_download = True` fetch them on first execution.

## Modular Nodes Workflow

If you prefer smaller, single-purpose nodes instead of the large all-in-one `WD Tagger CAM` node, wire the modular nodes together using the `WD_TAGGER_DATA` socket (inference runs once and is shared downstream):

```text
IMAGE ─► [WD Tagger] ──(WD_TAGGER_DATA)──► [WD Tagger Filter] ──(WD_TAGGER_DATA)──► [WD Tagger Category Split & Filter] ──(WD_TAGGER_DATA)──► [WD Tagger CAM Inspector] ──(WD_TAGGER_DATA)──► [WD Tagger CAM Mask & Overlay]
```

![Modular WD Tagger CAM Workflow](docs/screenshots/modular-workflow.png)

| `WD Tagger Category Split & Filter` | `WD Tagger CAM Inspector` (Modular Node) | `WD Tagger CAM Mask & Overlay` (`overlay_image` & `mask`) |
| :---: | :---: | :---: |
| ![Modular WD Tagger Category Split & Filter Node](docs/screenshots/modular-category-split.png) | ![Modular WD Tagger CAM Inspector Node](docs/screenshots/modular-inspector-node.png) | ![WD Tagger CAM Mask and Overlay Outputs](docs/screenshots/modular-mask-overlay.png) |

| Node | Purpose | Key Inputs | Outputs |
| :--- | :--- | :--- | :--- |
| **WD Tagger** (`WDTaggerAnalyze`) | Runs WD Tagger v3 inference & CAM extraction | `image`, `model`, thresholds, `replace_underscores`, `include_characters`, `ignore_tags` | `tagger_data` (`WD_TAGGER_DATA`), `tags`, `rating` |
| **WD Tagger Filter** (`WDTaggerFilter`) | Applies ignore/exclude lists, affixes, or threshold overrides | `tagger_data`, `ignore_tags`, `exclude_tags`, `prefix`, `suffix`, optional threshold overrides | `tagger_data`, `active_tags`, `inactive_tags` |
| **WD Tagger Category Split & Filter** (`WDTaggerCategorySplit`) | Separates and filters tags into 8 semantic groups (`subject`, `appearance`, `expression`, `pose`, `clothing`, `camera`, `background`, `style`) plus `character` & `other` | `tagger_data`, `preset` (`custom`, `swap_character`, `pose_and_scene`, `pose_only`, `appearance_only`, `clothing_only`, `background_only`, `all`), per-group `include_*` toggles, `prefix`, `suffix`, `order_by_group`, `unselected_behavior` | `tagger_data`, `selected_tags`, `filtered_out_tags`, plus 10 individual `*_tags` outputs |
| **WD Tagger CAM Inspector** (`WDTaggerCAMInspector`) | Interactive CAM preview, fullscreen modal, point inspection, semantic group filter chips, and tag toggles/pins (works connected or standalone) | `overlay_mode`, `overlay_opacity`, `tagger_state`, optional `tagger_data` | `tagger_data`, `active_tags`, `inactive_tags`, `pinned_tags` |
| **WD Tagger CAM Mask & Overlay** (`WDTaggerCAMMaskOverlay`) | Renders spatial CAM mask and overlay image | `tagger_data`, `overlay_mode`, `overlay_opacity`, `mask_tags`, `mask_threshold` | `mask` (`MASK`), `overlay_image` (`IMAGE`) |

## Node Inputs & Outputs (`WD Tagger CAM` All-in-One)

| Input | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `model` | `COMBO` | Yes | `wd-convnext-tagger-v3` or `wd-vit-tagger-v3` |
| `general_threshold` | `FLOAT` | Yes | Confidence threshold for general tags (`0.10–0.95`, default `0.35`) |
| `character_threshold` | `FLOAT` | Yes | Confidence threshold for character tags (`0.10–0.98`, default `0.85`) |
| `replace_underscores` | `BOOLEAN` | Yes | Convert `_` to spaces while preserving kaomoji |
| `include_characters` | `BOOLEAN` | Yes | Include character tags in outputs |
| `overlay_mode` | `COMBO` | Yes | Spatial overlay mode (`both`, `tint`, `boxes`, `heatmap_box`, `heatmap`, `all_boxes`, `none`) |
| `overlay_opacity` | `FLOAT` | Yes | Opacity of region tints and thermal heatmaps (`0.05–1.0`) |
| `tagger_state` | `STRING` | Yes | Interactive widget state JSON |
| `image` | `IMAGE` | No | Optional upstream image (overrides uploaded/pasted image when connected) |
| `prefix` | `STRING` | No | Optional text prepended to `active_tags` |
| `suffix` | `STRING` | No | Optional text appended to `active_tags` |
| `exclude_tags` | `STRING` | No | Comma- or newline-separated tags to exclude into `inactive_tags` |
| `mask_tags` | `STRING` | No | Comma- or newline-separated tag names used to build `mask` (defaults to pinned tags or top localized tag) |
| `mask_threshold` | `FLOAT` | No *(advanced)* | Binarization threshold for `mask` (`0.0` keeps soft CAM weights) |
| `auto_download` | `BOOLEAN` | No *(advanced)* | Automatically download missing weights on node execution |
| `keep_model_loaded` | `BOOLEAN` | No *(advanced)* | Keep model cached in memory between executions |
| `ignore_tags` | `STRING` | No *(multiline)* | Comma- or newline-separated tags completely ignored from `active_tags`, `inactive_tags`, UI, and CAM outputs |

## License

`ComfyUI-WDTaggerCAM` is licensed under the **GNU General Public License v3.0** - see [LICENSE](LICENSE) for full terms.

Downloaded WD Tagger v3 model weights (`SmilingWolf/wd-convnext-tagger-v3` and `SmilingWolf/wd-vit-tagger-v3`) remain subject to their respective upstream licenses (Apache-2.0).

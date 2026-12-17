"""Offline builder to generate `data/tag_groups.json` from Danbooru tag groups and selected_tags.csv."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tag_groups  # noqa: E402

USER_AGENT = "WDTaggerCAM-TaxonomyBuilder/1.0"
DTEXT_LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")

SUPPLEMENTARY_WIKI_PAGES: tuple[str, ...] = (
    "swimsuit",
    "eyebrows",
    "nose",
    "tree",
    "plant",
    "injury",
)

# Ordered carefully: earlier buckets take precedence when Danbooru wiki pages overlap,
# after CURATED_TAG_OVERRIDES and explicit page-level exclusions.
GROUP_PRIORITY_SPEC: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("subject", ("tag_group:character_count",)),
    ("camera", ("tag_group:focus_tags", "tag_group:image_composition")),
    ("expression", ("tag_group:face_tags", "tag_group:smileys")),
    (
        "pose",
        (
            "tag_group:posture",
            "tag_group:gestures",
            "tag_group:holding_tags",
            "tag_group:dances",
            "tag_group:sexual_positions",
            "tag_group:sex_acts",
            "tag_group:simulated_sex_acts",
            "tag_group:bdsm_and_torture",
            "tag_group:covering",
            "tag_group:nudity",
            "tag_group:verbs_and_gerunds",
        ),
    ),
    (
        "clothing",
        (
            "tag_group:attire",
            "tag_group:dress",
            "tag_group:headwear",
            "tag_group:legwear",
            "tag_group:handwear",
            "tag_group:eyewear",
            "tag_group:glasses",
            "tag_group:accessories",
            "tag_group:piercings",
            "tag_group:sleeves",
            "tag_group:bra",
            "tag_group:panties",
            "tag_group:sexual_attire",
            "tag_group:cultural_clothing",
            "tag_group:fashion_style",
            "tag_group:mask",
            "tag_group:embellishment",
            "tag_group:neck_and_neckwear",
            "swimsuit",
        ),
    ),
    (
        "appearance",
        (
            "tag_group:hair_color",
            "tag_group:hair_styles",
            "tag_group:hair",
            "tag_group:eyes_tags",
            "tag_group:ears_tags",
            "tag_group:skin_color",
            "tag_group:skin_folds",
            "tag_group:body_parts",
            "tag_group:breasts",
            "tag_group:breasts_tags",
            "tag_group:ass",
            "tag_group:shoulders",
            "tag_group:hands",
            "tag_group:feet",
            "tag_group:tail",
            "tag_group:wings",
            "tag_group:penis",
            "tag_group:pussy",
            "tag_group:makeup",
            "tag_group:_species_(female)",
            "tag_group:_species_(male)",
            "tag_group:people",
            "tag_group:levels_of_beauty_and_ugliness",
            "tag_group:gender_nonconformity",
            "tag_group:transgender",
            "eyebrows",
            "nose",
            "injury",
        ),
    ),
    (
        "style",
        (
            "tag_group:visual_aesthetic",
            "tag_group:artistic_license",
            "tag_group:artistic_freedom",
            "tag_group:prints",
            "tag_group:fine_art_parody",
            "tag_group:censorship",
            "tag_group:metatags",
            "tag_group:drawing_software",
            "tag_group:text",
            "tag_group:scan",
            "tag_group:year_tags",
            "tag_group:japanese_dialects",
            "tag_group:language",
            "tag_group:phrases",
            "tag_group:theme",
            "tag_group:meme",
        ),
    ),
    (
        "background",
        (
            "tag_group:backgrounds",
            "tag_group:locations",
            "tag_group:real_world_locations",
            "tag_group:lighting",
            "tag_group:doors_and_gates",
            "tag_group:water",
            "tag_group:fire",
            "tag_group:flowers",
            "tag_group:holidays_and_celebrations",
            "tree",
            "plant",
        ),
    ),
)

COMPOSITION_EXCLUDED_SOURCES: tuple[str, ...] = (
    "tag_group:backgrounds",
    "tag_group:lighting",
    "tag_group:character_count",
    "tag_group:visual_aesthetic",
    "tag_group:prints",
    "tag_group:metatags",
    "tag_group:text",
    "tag_group:censorship",
    "tag_group:colors",
)

ANATOMICAL_NECK_TERMS: frozenset[str] = frozenset(
    {
        "neck",
        "collarbone",
        "nape",
        "throat",
        "adam's_apple",
        "jugular_notch",
        "long_neck",
        "thick_neck",
        "neck_vein",
        "bite_mark_on_neck",
        "kiss_on_neck",
    }
)

CHARACTER_COUNT_EXCLUDED_TERMS: frozenset[str] = frozenset({"penis", "pussy"})

NUDITY_GARMENT_TERMS: frozenset[str] = frozenset(
    {
        "naked_apron",
        "naked_cape",
        "naked_cloak",
        "naked_coat",
        "naked_hoodie",
        "naked_jacket",
        "naked_kimono",
        "naked_overalls",
        "naked_ribbon",
        "naked_scarf",
        "naked_sheet",
        "naked_shirt",
        "naked_sweater",
        "naked_tabard",
        "naked_towel",
        "nearly_naked_apron",
    }
)

APPEARANCE_WIKI_PAGES_TO_PRUNE: tuple[str, ...] = (
    "tag_group:hands",
    "tag_group:breasts_tags",
    "tag_group:ass",
    "tag_group:shoulders",
    "tag_group:eyes_tags",
    "tag_group:penis",
    "tag_group:pussy",
)

POSE_ACTION_PREFIXES: tuple[str, ...] = (
    "hand_on_",
    "hands_on_",
    "grabbing_",
    "looking_at_",
)


def _fetch_json(url: str, timeout: int = 20):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_danbooru_wiki_bodies() -> dict[str, str]:
    """Fetch Danbooru `tag_group:*` and supplementary wiki pages."""
    pages: dict[str, str] = {}
    page_num = 1
    while True:
        url = (
            "https://danbooru.donmai.us/wiki_pages.json"
            f"?search[title_ilike]=tag_group:*&limit=200&page={page_num}"
        )
        items = _fetch_json(url)
        if not isinstance(items, list) or not items:
            break
        for item in items:
            title = str(item.get("title") or "").strip().lower()
            body = str(item.get("body") or "")
            if title:
                pages[title] = body
        if len(items) < 200:
            break
        page_num += 1

    for extra_title in SUPPLEMENTARY_WIKI_PAGES:
        encoded = urllib.parse.quote(extra_title, safe="")
        try:
            item = _fetch_json(f"https://danbooru.donmai.us/wiki_pages/{encoded}.json")
            if isinstance(item, dict) and item.get("body"):
                pages[extra_title.lower()] = str(item["body"])
        except Exception as exc:
            print(f"[warn] Could not fetch supplementary wiki '{extra_title}': {exc}")
    return pages


def parse_dtext_tags(body: str) -> set[str]:
    """Extract normalized Danbooru tag names from DText `[[...]]` links."""
    found: set[str] = set()
    for match in DTEXT_LINK_RE.finditer(str(body or "")):
        raw_target = match.group(1).split("|", 1)[0].split("#", 1)[0].strip()
        if not raw_target:
            continue
        lower = raw_target.lower()
        if lower.startswith(
            ("tag_group:", "tag group:", "list_of_", "list of ", "help:", "howto:", "about:", "pool:")
        ):
            continue
        if lower in ("tag_groups", "tag groups", "tags"):
            continue
        norm = tag_groups.normalize_raw_tag(raw_target)
        if norm:
            found.add(norm)
    return found


def find_default_csv() -> Path | None:
    """Locate `selected_tags.csv` in `ComfyUI/models/taggers/` if present."""
    candidates = [
        ROOT.parent.parent / "models" / "taggers" / "wd-convnext-tagger-v3" / "selected_tags.csv",
        ROOT.parent.parent / "models" / "taggers" / "wd-vit-tagger-v3" / "selected_tags.csv",
        ROOT / "models" / "taggers" / "wd-convnext-tagger-v3" / "selected_tags.csv",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_general_tags(csv_path: Path) -> list[tuple[str, int]]:
    """Load `(normalized_name, count)` for all category 0 tags in `selected_tags.csv`."""
    tags: list[tuple[str, int]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                cat = int(row.get("category") or 0)
            except ValueError:
                cat = 0
            if cat != 0:
                continue
            name = tag_groups.normalize_raw_tag(str(row.get("name") or ""))
            try:
                count = int(row.get("count") or 0)
            except ValueError:
                count = 0
            if name:
                tags.append((name, count))
    return tags


def build_taxonomy(csv_path: Path, out_path: Path) -> dict[str, list[str]]:
    """Build and write `data/tag_groups.json` from Danbooru wiki pages + fallback rules."""
    print(f"Loading WD Tagger vocabulary from: {csv_path}")
    general_tags = load_general_tags(csv_path)
    vocab = {name for name, _count in general_tags}
    print(f"Found {len(vocab)} general (category=0) tags.")

    print("Fetching Danbooru tag_group:* wiki pages...")
    wiki_bodies = fetch_danbooru_wiki_bodies()
    print(f"Fetched {len(wiki_bodies)} wiki pages.")

    page_tags: dict[str, set[str]] = {
        title: parse_dtext_tags(body) for title, body in wiki_bodies.items()
    }

    # Clean up overlapping pages per plan exclusions
    comp_excluded: set[str] = set()
    for src in COMPOSITION_EXCLUDED_SOURCES:
        comp_excluded.update(page_tags.get(src, set()))
    if "tag_group:image_composition" in page_tags:
        page_tags["tag_group:image_composition"] -= comp_excluded

    if "tag_group:neck_and_neckwear" in page_tags:
        page_tags["tag_group:neck_and_neckwear"] -= ANATOMICAL_NECK_TERMS

    if "tag_group:character_count" in page_tags:
        page_tags["tag_group:character_count"] -= CHARACTER_COUNT_EXCLUDED_TERMS

    if "tag_group:nudity" in page_tags:
        page_tags["tag_group:nudity"] -= NUDITY_GARMENT_TERMS

    for app_page in APPEARANCE_WIKI_PAGES_TO_PRUNE:
        if app_page in page_tags:
            page_tags[app_page] = {
                t for t in page_tags[app_page] if not t.startswith(POSE_ACTION_PREFIXES)
            }

    # Also remove general posture/gaze tags from face_tags if they belong to pose or camera
    # (CURATED_TAG_OVERRIDES handles high-frequency ones cleanly.)
    tag_to_group: dict[str, str] = {}
    source_counts = Counter()

    # 1) Curated overrides always win
    for name in vocab:
        if name in tag_groups.KAOMOJI:
            tag_to_group[name] = "expression"
            source_counts["curated"] += 1
        elif name in tag_groups.CURATED_TAG_OVERRIDES:
            tag_to_group[name] = tag_groups.CURATED_TAG_OVERRIDES[name]
            source_counts["curated"] += 1

    # 2) Danbooru official tag_group:* pages in priority order
    for group_key, page_titles in GROUP_PRIORITY_SPEC:
        for title in page_titles:
            for name in page_tags.get(title, ()):
                if name in vocab and name not in tag_to_group:
                    tag_to_group[name] = group_key
                    source_counts["danbooru_wiki"] += 1

    # 3) Deterministic fallback patterns for any remaining unmapped tags
    for name in vocab:
        if name in tag_to_group:
            continue
        fallback = tag_groups.classify_tag_fallback(name)
        if fallback != "other":
            tag_to_group[name] = fallback
            source_counts["fallback"] += 1
        else:
            source_counts["other"] += 1

    grouped: dict[str, list[str]] = {
        g["key"]: [] for g in tag_groups.TAG_GROUPS if g["key"] not in ("character", "other")
    }
    for name, _count in general_tags:
        grp = tag_to_group.get(name)
        if grp in grouped:
            grouped[grp].append(name)

    for grp_list in grouped.values():
        grp_list.sort()

    payload = {
        "version": 1,
        "source": "danbooru_tag_groups + curated_overrides + fallback_rules",
        "total_general_tags": len(vocab),
        "mapped_tags": sum(len(v) for v in grouped.values()),
        "groups": grouped,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print("Mapping source breakdown:", dict(source_counts))
    print("Group counts:")
    for grp, items in grouped.items():
        print(f"  {grp:12s}: {len(items)}")
    print(f"  {'other':12s}: {source_counts['other']}")

    # Print top 100 tags for manual quality inspection
    top_sorted = sorted(general_tags, key=lambda pair: pair[1], reverse=True)[:100]
    print("\nTop 100 tags classification check:")
    for idx, (name, count) in enumerate(top_sorted, start=1):
        grp = tag_to_group.get(name, "other")
        print(f"  {idx:3d}. {name:28s} -> {grp:11s} ({count:,})")

    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None, help="Path to selected_tags.csv")
    parser.add_argument(
        "--out",
        type=Path,
        default=tag_groups.DATA_FILE,
        help="Output path for tag_groups.json",
    )
    args = parser.parse_args()

    csv_path = args.csv or find_default_csv()
    if csv_path is None or not csv_path.is_file():
        raise FileNotFoundError(
            "Could not find selected_tags.csv. Pass --csv <path/to/selected_tags.csv>."
        )
    build_taxonomy(csv_path, args.out)


if __name__ == "__main__":
    main()

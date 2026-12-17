"""Semantic tag-group taxonomy and offline classifier for WD Tagger v3 Danbooru tags."""

from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import re
import threading
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "tag_groups.json"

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

TAG_GROUPS: tuple[dict[str, Any], ...] = (
    {
        "key": "subject",
        "label": "Subject",
        "short_label": "Subj",
        "color": "#38bdf8",
        "bg": "#0c4a6e",
        "description": "Character count, gender, solo/group composition, and focus.",
    },
    {
        "key": "appearance",
        "label": "Appearance",
        "short_label": "App",
        "color": "#ec4899",
        "bg": "#831843",
        "description": "Hair, eye color, skin, body traits, animal features, species, and makeup.",
    },
    {
        "key": "expression",
        "label": "Expression",
        "short_label": "Expr",
        "color": "#f59e0b",
        "bg": "#78350f",
        "description": "Facial expressions, emotions, mouth/eye states, and gaze direction.",
    },
    {
        "key": "pose",
        "label": "Pose",
        "short_label": "Pose",
        "color": "#10b981",
        "bg": "#064e3b",
        "description": "Body posture, gestures, limb placement, holding items, and actions.",
    },
    {
        "key": "clothing",
        "label": "Clothing",
        "short_label": "Cloth",
        "color": "#a855f7",
        "bg": "#581c87",
        "description": "Garments, outfits, accessories, headwear, footwear, and hair ornaments.",
    },
    {
        "key": "camera",
        "label": "Camera",
        "short_label": "Cam",
        "color": "#6366f1",
        "bg": "#312e81",
        "description": "Framing, shot distance, camera angles, depth of field, and cropping.",
    },
    {
        "key": "background",
        "label": "Background",
        "short_label": "Bg",
        "color": "#14b8a6",
        "bg": "#134e4a",
        "description": "Backgrounds, locations, scenery, weather, lighting, and environment.",
    },
    {
        "key": "style",
        "label": "Style",
        "short_label": "Style",
        "color": "#f97316",
        "bg": "#7c2d12",
        "description": "Art medium, rendering style, palette, comics, text, and meta tags.",
    },
    {
        "key": "character",
        "label": "Character",
        "short_label": "Char",
        "color": "#8b5cf6",
        "bg": "#4c1d95",
        "description": "Named character tags (Danbooru category 4).",
    },
    {
        "key": "other",
        "label": "Other",
        "short_label": "Other",
        "color": "#94a3b8",
        "bg": "#334155",
        "description": "Uncategorized props, creatures, food, or miscellaneous tags.",
    },
)

GROUP_KEYS: tuple[str, ...] = tuple(g["key"] for g in TAG_GROUPS)
GROUP_INDEX: dict[str, int] = {g["key"]: idx for idx, g in enumerate(TAG_GROUPS)}
GROUP_MAP: dict[str, dict[str, Any]] = {g["key"]: g for g in TAG_GROUPS}

CATEGORY_PRESETS: "OrderedDict[str, dict[str, Any]]" = OrderedDict(
    [
        (
            "custom",
            {
                "label": "Custom (use toggles below)",
                "enabled": None,
            },
        ),
        (
            "swap_character",
            {
                "label": "Swap Character (drop char + appearance + style)",
                "enabled": frozenset(
                    {
                        "subject",
                        "expression",
                        "pose",
                        "clothing",
                        "camera",
                        "background",
                        "other",
                    }
                ),
            },
        ),
        (
            "pose_and_scene",
            {
                "label": "Pose & Scene (subject, expression, pose, camera, background)",
                "enabled": frozenset(
                    {"subject", "expression", "pose", "camera", "background"}
                ),
            },
        ),
        (
            "pose_only",
            {
                "label": "Pose Only (pose, expression, camera)",
                "enabled": frozenset({"pose", "expression", "camera"}),
            },
        ),
        (
            "appearance_only",
            {
                "label": "Appearance Only",
                "enabled": frozenset({"appearance"}),
            },
        ),
        (
            "clothing_only",
            {
                "label": "Clothing Only",
                "enabled": frozenset({"clothing"}),
            },
        ),
        (
            "background_only",
            {
                "label": "Background & Camera Only",
                "enabled": frozenset({"background", "camera"}),
            },
        ),
        (
            "all",
            {
                "label": "All Groups",
                "enabled": frozenset(GROUP_KEYS),
            },
        ),
    ]
)

# High-frequency and ambiguous Danbooru tags pinned explicitly so character-swapping
# and pose/clothing separation behave predictably on real-world WD Tagger v3 output.
CURATED_TAG_OVERRIDES: dict[str, str] = {
    # --- Subject ---
    "1girl": "subject",
    "2girls": "subject",
    "3girls": "subject",
    "4girls": "subject",
    "5girls": "subject",
    "6+girls": "subject",
    "multiple_girls": "subject",
    "1boy": "subject",
    "2boys": "subject",
    "3boys": "subject",
    "4boys": "subject",
    "5boys": "subject",
    "6+boys": "subject",
    "multiple_boys": "subject",
    "1other": "subject",
    "multiple_others": "subject",
    "solo": "subject",
    "duo": "subject",
    "trio": "subject",
    "group": "subject",
    "couple": "subject",
    "hetero": "subject",
    "yuri": "subject",
    "yaoi": "subject",
    "male_focus": "subject",
    "female_focus": "subject",
    "solo_focus": "subject",
    "other_focus": "subject",
    "no_humans": "subject",
    "chibi_only": "subject",
    "siblings": "subject",
    "sisters": "subject",
    "brothers": "subject",
    "twins": "subject",
    # --- Appearance ---
    "long_hair": "appearance",
    "short_hair": "appearance",
    "medium_hair": "appearance",
    "very_long_hair": "appearance",
    "absurdly_long_hair": "appearance",
    "blonde_hair": "appearance",
    "brown_hair": "appearance",
    "black_hair": "appearance",
    "blue_hair": "appearance",
    "white_hair": "appearance",
    "pink_hair": "appearance",
    "grey_hair": "appearance",
    "silver_hair": "appearance",
    "red_hair": "appearance",
    "purple_hair": "appearance",
    "green_hair": "appearance",
    "orange_hair": "appearance",
    "multicolored_hair": "appearance",
    "two-tone_hair": "appearance",
    "gradient_hair": "appearance",
    "streaked_hair": "appearance",
    "colored_inner_hair": "appearance",
    "twintails": "appearance",
    "low_twintails": "appearance",
    "short_twintails": "appearance",
    "ponytail": "appearance",
    "side_ponytail": "appearance",
    "high_ponytail": "appearance",
    "twin_braids": "appearance",
    "braid": "appearance",
    "single_braid": "appearance",
    "french_braid": "appearance",
    "ahoge": "appearance",
    "sidelocks": "appearance",
    "hair_between_eyes": "appearance",
    "bangs": "appearance",
    "blunt_bangs": "appearance",
    "parted_bangs": "appearance",
    "swept_bangs": "appearance",
    "hair_bun": "appearance",
    "double_bun": "appearance",
    "hair_over_one_eye": "appearance",
    "hair_over_shoulder": "appearance",
    "floating_hair": "appearance",
    "messy_hair": "appearance",
    "wavy_hair": "appearance",
    "curly_hair": "appearance",
    "straight_hair": "appearance",
    "spiked_hair": "appearance",
    "bob_cut": "appearance",
    "hime_cut": "appearance",
    "drill_hair": "appearance",
    "twin_drills": "appearance",
    "bald": "appearance",
    "facial_hair": "appearance",
    "beard": "appearance",
    "mustache": "appearance",
    "blue_eyes": "appearance",
    "red_eyes": "appearance",
    "brown_eyes": "appearance",
    "green_eyes": "appearance",
    "purple_eyes": "appearance",
    "yellow_eyes": "appearance",
    "pink_eyes": "appearance",
    "orange_eyes": "appearance",
    "grey_eyes": "appearance",
    "black_eyes": "appearance",
    "amber_eyes": "appearance",
    "aqua_eyes": "appearance",
    "heterochromia": "appearance",
    "multicolored_eyes": "appearance",
    "gradient_eyes": "appearance",
    "glowing_eyes": "appearance",
    "slit_pupils": "appearance",
    "symbol-shaped_pupils": "appearance",
    "heart-shaped_pupils": "appearance",
    "star-shaped_pupils": "appearance",
    "tareme": "appearance",
    "tsurime": "appearance",
    "thick_eyebrows": "appearance",
    "eyelashes": "appearance",
    "breasts": "appearance",
    "small_breasts": "appearance",
    "medium_breasts": "appearance",
    "large_breasts": "appearance",
    "huge_breasts": "appearance",
    "flat_chest": "appearance",
    "pectorals": "appearance",
    "navel": "appearance",
    "collarbone": "appearance",
    "bare_shoulders": "appearance",
    "shoulders": "appearance",
    "thighs": "appearance",
    "thick_thighs": "appearance",
    "ass": "appearance",
    "hips": "appearance",
    "wide_hips": "appearance",
    "midriff": "appearance",
    "stomach": "appearance",
    "abs": "appearance",
    "muscular": "appearance",
    "muscular_male": "appearance",
    "muscular_female": "appearance",
    "petite": "appearance",
    "tall": "appearance",
    "curvy": "appearance",
    "plump": "appearance",
    "nipples": "appearance",
    "areolae": "appearance",
    "animal_ears": "appearance",
    "cat_ears": "appearance",
    "fox_ears": "appearance",
    "rabbit_ears": "appearance",
    "dog_ears": "appearance",
    "wolf_ears": "appearance",
    "horse_ears": "appearance",
    "pointy_ears": "appearance",
    "elf_ears": "appearance",
    "long_ears": "appearance",
    "tail": "appearance",
    "cat_tail": "appearance",
    "fox_tail": "appearance",
    "wolf_tail": "appearance",
    "demon_tail": "appearance",
    "dragon_tail": "appearance",
    "wings": "appearance",
    "angel_wings": "appearance",
    "demon_wings": "appearance",
    "bat_wings": "appearance",
    "feathered_wings": "appearance",
    "horns": "appearance",
    "demon_horns": "appearance",
    "halo": "appearance",
    "fang": "appearance",
    "fangs": "appearance",
    "dark_skin": "appearance",
    "tan": "appearance",
    "pale_skin": "appearance",
    "colored_skin": "appearance",
    "blue_skin": "appearance",
    "red_skin": "appearance",
    "green_skin": "appearance",
    "freckles": "appearance",
    "mole": "appearance",
    "mole_under_eye": "appearance",
    "scar": "appearance",
    "tattoo": "appearance",
    "long_fingernails": "appearance",
    "nail_polish": "appearance",
    "lipstick": "appearance",
    "eyeshadow": "appearance",
    "makeup": "appearance",
    "elf": "appearance",
    "demon_girl": "appearance",
    "cat_girl": "appearance",
    "fox_girl": "appearance",
    "kemonomimi_mode": "appearance",
    "furry": "appearance",
    "robot": "appearance",
    "mecha": "appearance",
    "android": "appearance",
    "loli": "appearance",
    "shota": "appearance",
    "mature_female": "appearance",
    "mature_male": "appearance",
    "teeth": "appearance",
    "sharp_teeth": "appearance",
    "upper_teeth_only": "appearance",
    "animal_ear_fluff": "appearance",
    "facial_mark": "appearance",
    "skindentation": "appearance",
    "thigh_gap": "appearance",
    "multiple_tails": "appearance",
    "saliva": "appearance",
    # --- Expression ---
    "looking_at_viewer": "expression",
    "looking_away": "expression",
    "looking_to_the_side": "expression",
    "looking_up": "expression",
    "looking_down": "expression",
    "looking_ahead": "expression",
    "blush": "expression",
    "nose_blush": "expression",
    "full-face_blush": "expression",
    "blush_stickers": "expression",
    "smile": "expression",
    "grin": "expression",
    "light_smile": "expression",
    "evil_smile": "expression",
    "smirk": "expression",
    "seductive_smile": "expression",
    "open_mouth": "expression",
    "closed_mouth": "expression",
    "parted_lips": "expression",
    "closed_eyes": "expression",
    "half-closed_eyes": "expression",
    "one_eye_closed": "expression",
    "wink": "expression",
    "happy": "expression",
    "sad": "expression",
    "angry": "expression",
    "annoyed": "expression",
    "frown": "expression",
    "scowl": "expression",
    "glaring": "expression",
    "expressionless": "expression",
    "serious": "expression",
    "surprised": "expression",
    "shocked": "expression",
    "embarrassed": "expression",
    "nervous": "expression",
    "shy": "expression",
    "smug": "expression",
    "tears": "expression",
    "crying": "expression",
    "sweat": "expression",
    "sweatdrop": "expression",
    "tongue": "expression",
    "tongue_out": "expression",
    ":d": "expression",
    ":3": "expression",
    ":p": "expression",
    ":o": "expression",
    ":q": "expression",
    ":t": "expression",
    ";d": "expression",
    ";p": "expression",
    ";)": "expression",
    "wide-eyed": "expression",
    "empty_eyes": "expression",
    "ahegao": "expression",
    "heart_in_eye": "expression",
    "flying_sweatdrops": "expression",
    # --- Pose ---
    "sitting": "pose",
    "standing": "pose",
    "lying": "pose",
    "on_back": "pose",
    "on_stomach": "pose",
    "on_side": "pose",
    "kneeling": "pose",
    "squatting": "pose",
    "leaning_forward": "pose",
    "leaning_back": "pose",
    "leaning_to_the_side": "pose",
    "bent_over": "pose",
    "arched_back": "pose",
    "crossed_arms": "pose",
    "crossed_legs": "pose",
    "arms_up": "pose",
    "arm_up": "pose",
    "hand_up": "pose",
    "hands_up": "pose",
    "arms_behind_back": "pose",
    "arms_behind_head": "pose",
    "hand_on_hip": "pose",
    "hands_on_hips": "pose",
    "hand_on_own_chest": "pose",
    "hand_on_own_face": "pose",
    "hand_to_own_mouth": "pose",
    "hand_in_pocket": "pose",
    "hands_in_pockets": "pose",
    "outstretched_arm": "pose",
    "outstretched_arms": "pose",
    "reaching": "pose",
    "reaching_towards_viewer": "pose",
    "pointing": "pose",
    "pointing_at_viewer": "pose",
    "v": "pose",
    "peace_sign": "pose",
    "thumbs_up": "pose",
    "waving": "pose",
    "salute": "pose",
    "holding": "pose",
    "holding_weapon": "pose",
    "holding_sword": "pose",
    "holding_gun": "pose",
    "holding_cup": "pose",
    "holding_book": "pose",
    "holding_phone": "pose",
    "holding_umbrella": "pose",
    "holding_hands": "pose",
    "looking_back": "pose",
    "head_tilt": "pose",
    "turning_head": "pose",
    "contrapposto": "pose",
    "hug": "pose",
    "hugging": "pose",
    "embrace": "pose",
    "kiss": "pose",
    "walking": "pose",
    "running": "pose",
    "jumping": "pose",
    "floating": "pose",
    "flying": "pose",
    "dancing": "pose",
    "sleeping": "pose",
    "eating": "pose",
    "drinking": "pose",
    "reading": "pose",
    "knees_up": "pose",
    "legs_apart": "pose",
    "legs_together": "pose",
    "spread_legs": "pose",
    "wariza": "pose",
    "seiza": "pose",
    "fetal_position": "pose",
    "all_fours": "pose",
    "own_hands_together": "pose",
    "interlocked_fingers": "pose",
    "fist": "pose",
    "clenched_hand": "pose",
    "open_hand": "pose",
    "facing_viewer": "pose",
    "facing_away": "pose",
    "facing_another": "pose",
    "on_bed": "pose",
    "on_floor": "pose",
    "on_chair": "pose",
    "on_couch": "pose",
    "bound": "pose",
    "mouth_hold": "pose",
    "clothes_pull": "pose",
    "lifted_by_self": "pose",
    # --- Clothing & Accessories ---
    "shirt": "clothing",
    "white_shirt": "clothing",
    "black_shirt": "clothing",
    "t-shirt": "clothing",
    "collared_shirt": "clothing",
    "dress_shirt": "clothing",
    "blouse": "clothing",
    "skirt": "clothing",
    "pleated_skirt": "clothing",
    "miniskirt": "clothing",
    "dress": "clothing",
    "white_dress": "clothing",
    "black_dress": "clothing",
    "sundress": "clothing",
    "wedding_dress": "clothing",
    "long_sleeves": "clothing",
    "short_sleeves": "clothing",
    "sleeveless": "clothing",
    "detached_sleeves": "clothing",
    "wide_sleeves": "clothing",
    "puffy_sleeves": "clothing",
    "jacket": "clothing",
    "coat": "clothing",
    "hoodie": "clothing",
    "sweater": "clothing",
    "cardigan": "clothing",
    "vest": "clothing",
    "blazer": "clothing",
    "suit": "clothing",
    "school_uniform": "clothing",
    "serafuku": "clothing",
    "sailor_collar": "clothing",
    "maid": "clothing",
    "maid_headdress": "clothing",
    "apron": "clothing",
    "kimono": "clothing",
    "yukata": "clothing",
    "japanese_clothes": "clothing",
    "chinese_clothes": "clothing",
    "china_dress": "clothing",
    "armor": "clothing",
    "cape": "clothing",
    "cloak": "clothing",
    "scarf": "clothing",
    "necktie": "clothing",
    "bowtie": "clothing",
    "ribbon": "clothing",
    "neck_ribbon": "clothing",
    "hair_ribbon": "clothing",
    "bow": "clothing",
    "hair_bow": "clothing",
    "hair_ornament": "clothing",
    "hairclip": "clothing",
    "hairpin": "clothing",
    "hairband": "clothing",
    "hair_flower": "clothing",
    "headband": "clothing",
    "hat": "clothing",
    "beret": "clothing",
    "witch_hat": "clothing",
    "cap": "clothing",
    "crown": "clothing",
    "tiara": "clothing",
    "hood": "clothing",
    "helmet": "clothing",
    "glasses": "clothing",
    "sunglasses": "clothing",
    "eyepatch": "clothing",
    "mask": "clothing",
    "earrings": "clothing",
    "jewelry": "clothing",
    "necklace": "clothing",
    "choker": "clothing",
    "collar": "clothing",
    "bracelet": "clothing",
    "ring": "clothing",
    "gloves": "clothing",
    "fingerless_gloves": "clothing",
    "elbow_gloves": "clothing",
    "wristband": "clothing",
    "wrist_cuffs": "clothing",
    "belt": "clothing",
    "pants": "clothing",
    "shorts": "clothing",
    "jeans": "clothing",
    "denim": "clothing",
    "thighhighs": "clothing",
    "kneehighs": "clothing",
    "pantyhose": "clothing",
    "stockings": "clothing",
    "socks": "clothing",
    "garter_straps": "clothing",
    "shoes": "clothing",
    "boots": "clothing",
    "thigh_boots": "clothing",
    "high_heels": "clothing",
    "sandals": "clothing",
    "sneakers": "clothing",
    "footwear": "clothing",
    "barefoot": "clothing",
    "swimsuit": "clothing",
    "one-piece_swimsuit": "clothing",
    "school_swimsuit": "clothing",
    "bikini": "clothing",
    "underwear": "clothing",
    "panties": "clothing",
    "bra": "clothing",
    "lingerie": "clothing",
    "leotard": "clothing",
    "bodysuit": "clothing",
    "cleavage": "clothing",
    "off_shoulder": "clothing",
    "strapless": "clothing",
    "bare_legs": "clothing",
    "bare_arms": "clothing",
    "nude": "clothing",
    "topless": "clothing",
    "bottomless": "clothing",
    "clothes_lift": "clothing",
    "skirt_lift": "clothing",
    "frills": "clothing",
    "lace": "clothing",
    "plaid": "clothing",
    "striped": "clothing",
    "bag": "clothing",
    "backpack": "clothing",
    "wings_of_hat": "clothing",
    "uniform": "clothing",
    "official_alternate_costume": "clothing",
    "see-through": "clothing",
    "highleg": "clothing",
    "headgear": "clothing",
    "formal": "clothing",
    "single_thighhigh": "clothing",
    "towel": "clothing",
    # --- Camera & Composition ---
    "full_body": "camera",
    "upper_body": "camera",
    "lower_body": "camera",
    "cowboy_shot": "camera",
    "portrait": "camera",
    "close-up": "camera",
    "wide_shot": "camera",
    "very_wide_shot": "camera",
    "from_above": "camera",
    "from_below": "camera",
    "from_behind": "camera",
    "from_side": "camera",
    "profile": "camera",
    "back": "camera",
    "dutch_angle": "camera",
    "fisheye": "camera",
    "foreshortening": "camera",
    "perspective": "camera",
    "pov": "camera",
    "first-person_view": "camera",
    "depth_of_field": "camera",
    "blurry": "camera",
    "blurry_background": "camera",
    "blurry_foreground": "camera",
    "bokeh": "camera",
    "out_of_frame": "camera",
    "cropped": "camera",
    "cropped_legs": "camera",
    "cropped_torso": "camera",
    "cropped_arms": "camera",
    "head_out_of_frame": "camera",
    "feet_out_of_frame": "camera",
    "symmetry": "camera",
    "split_screen": "camera",
    "multiple_views": "camera",
    # --- Background & Lighting ---
    "simple_background": "background",
    "white_background": "background",
    "grey_background": "background",
    "black_background": "background",
    "blue_background": "background",
    "pink_background": "background",
    "red_background": "background",
    "yellow_background": "background",
    "green_background": "background",
    "purple_background": "background",
    "orange_background": "background",
    "brown_background": "background",
    "gradient_background": "background",
    "transparent_background": "background",
    "patterned_background": "background",
    "floral_background": "background",
    "outdoors": "background",
    "indoors": "background",
    "sky": "background",
    "blue_sky": "background",
    "night_sky": "background",
    "starry_sky": "background",
    "cloud": "background",
    "clouds": "background",
    "day": "background",
    "night": "background",
    "sunset": "background",
    "sunlight": "background",
    "moon": "background",
    "moonlight": "background",
    "sun": "background",
    "shadow": "background",
    "backlighting": "background",
    "lens_flare": "background",
    "light_rays": "background",
    "light_particles": "background",
    "glowing": "background",
    "sparkle": "background",
    "water": "background",
    "ocean": "background",
    "beach": "background",
    "rain": "background",
    "snow": "background",
    "tree": "background",
    "trees": "background",
    "forest": "background",
    "grass": "background",
    "flower": "background",
    "flowers": "background",
    "rose": "background",
    "cherry_blossoms": "background",
    "petals": "background",
    "leaf": "background",
    "nature": "background",
    "city": "background",
    "cityscape": "background",
    "building": "background",
    "street": "background",
    "room": "background",
    "bedroom": "background",
    "classroom": "background",
    "window": "background",
    "curtains": "background",
    "bed": "background",
    "chair": "background",
    "table": "background",
    "couch": "background",
    "pillow": "background",
    "sheet": "background",
    "scenery": "background",
    "horizon": "background",
    "fire": "background",
    "bed_sheet": "background",
    "wind": "background",
    # --- Style & Meta ---
    "monochrome": "style",
    "greyscale": "style",
    "spot_color": "style",
    "limited_palette": "style",
    "high_contrast": "style",
    "comic": "style",
    "4koma": "style",
    "manga": "style",
    "sketch": "style",
    "lineart": "style",
    "oekaki": "style",
    "watercolor_(medium)": "style",
    "traditional_media": "style",
    "painting_(medium)": "style",
    "oil_painting_(medium)": "style",
    "pixel_art": "style",
    "3d": "style",
    "realistic": "style",
    "photorealistic": "style",
    "anime_coloring": "style",
    "cel_shading": "style",
    "flat_color": "style",
    "chibi": "style",
    "parody": "style",
    "retro_artstyle": "style",
    "1990s_(style)": "style",
    "1980s_(style)": "style",
    "speech_bubble": "style",
    "sound_effects": "style",
    "english_text": "style",
    "japanese_text": "style",
    "chinese_text": "style",
    "korean_text": "style",
    "text_focus": "style",
    "watermark": "style",
    "signature": "style",
    "artist_name": "style",
    "twitter_username": "style",
    "dated": "style",
    "censored": "style",
    "mosaic_censoring": "style",
    "bar_censor": "style",
    "border": "style",
    "white_border": "style",
    "black_border": "style",
    "letterboxed": "style",
    "frame": "style",
    "vignette": "style",
    "chromatic_aberration": "style",
    "film_grain": "style",
    "motion_blur": "style",
    "speed_lines": "style",
    "emphasis_lines": "style",
    "card_(medium)": "style",
    "cover": "style",
    "character_profile": "style",
    "reference_sheet": "style",
    "virtual_youtuber": "style",
    "crossover": "style",
    # --- Props / Misc explicitly kept in Other ---
    "weapon": "other",
    "heart": "other",
    "sword": "other",
    "katana": "other",
    "knife": "other",
    "polearm": "other",
    "staff": "other",
    "book": "other",
    "phone": "other",
    "cellphone": "other",
    "chain": "other",
    "stuffed_toy": "other",
    "stuffed_animal": "other",
    "pokemon_(creature)": "other",
    "bird": "other",
    "cat": "other",
    "bug": "other",
    "cross": "other",
    "crescent": "other",
    "box": "other",
    "instrument": "other",
    "sex_toy": "other",
}

_FALLBACK_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Subject
    (
        re.compile(
            r"^(?:\d+\+?(?:girl|boy|other)s?|multiple_(?:girls|boys|others)|"
            r".*_(?:focus|couple)|no_humans)$"
        ),
        "subject",
    ),
    # Camera / framing
    (
        re.compile(
            r"^(?:from_.*|.*_(?:shot|angle|view|perspective)|"
            r"(?:upper|lower|full)_body|cropped_.*|.*_out_of_frame|"
            r"depth_of_field|blurry_.*)$"
        ),
        "camera",
    ),
    # Background / lighting / environment
    (
        re.compile(
            r"(?:_background$|^background_|_sky$|_clouds?$|_lighting$|"
            r"^sun(?:light|set|rise)|^moon(?:light)?$|^starry_|"
            r"^(?:indoors|outdoors)$|_scenery$|_room$|_(?:flower|blossom|petal)s?$)"
        ),
        "background",
    ),
    # Style / medium / meta
    (
        re.compile(
            r"(?:\(medium\)$|\(style\)$|_text$|_censor(?:ing|ed)?$|"
            r"_border$|_bubble$|^(?:monochrome|greyscale|comic|manga|sketch|"
            r"lineart|watercolor|pixel_art|chibi|watermark|signature))"
        ),
        "style",
    ),
    # Hair accessories belong to clothing before *_hair / hair_* appearance rules
    (
        re.compile(
            r"(?:^hair_(?:ornament|ribbon|bow|clip|pin|band|flower|bell|ring|bobble|tie|stick|rod|tube|scrunchie|accessory)s?$|"
            r"_(?:hairpin|hairclip|hairband|hair_ornament)s?$)"
        ),
        "clothing",
    ),
    # Expression (eyes/mouth state, gaze, emotions)
    (
        re.compile(
            r"(?:^looking_(?:at|away|to|up|down|ahead)|"
            r"_(?:smile|frown|blush|grin|smirk|scowl|tears|crying|expression)$|"
            r"^(?:closed|half-closed|wide|narrowed|empty|sparkling)_eyes$|"
            r"^(?:open|closed|parted)_(?:mouth|lips)$)"
        ),
        "expression",
    ),
    # Pose / action / gesture
    (
        re.compile(
            r"(?:^holding_|_hold$|^looking_back$|^head_tilt$|^arms?_|^hands?_|^legs?_|"
            r"^facing_|^leaning_|^sitting|^standing|^lying|^kneeling|^squatting|"
            r"^pointing|^reaching|^waving|^hugging|^kissing|^carrying_|^riding_|"
            r"_(?:pull|lift)$)"
        ),
        "pose",
    ),
    # Appearance (hair, eyes, ears, tail, wings, horns, skin, body)
    (
        re.compile(
            r"(?:_hairs?$|^hair_|_eyes?$|_pupils?$|_ears?$|_tails?$|_wings?$|_horns?$|"
            r"_skin$|_breasts?$|_chest$|_thighs?$|_fangs?$|_eyebrows?$|_eyelashes?$|"
            r"_nails?$|_lips?$|_tongue$|_teeth(?:_only)?$|_mark$)"
        ),
        "appearance",
    ),
    # Clothing / attire / accessories
    (
        re.compile(
            r"(?:_sleeves?$|^sleeves_|_shirts?$|_dress(?:es)?$|_skirts?$|_jackets?$|_coats?$|"
            r"_hoodies?$|_sweaters?$|_cardigans?$|_vests?$|_blazers?$|_suits?$|_uniforms?$|"
            r"_kimonos?$|_yukatas?$|_swimsuits?$|_bikinis?$|_panties$|_bras?$|_lingerie$|"
            r"_leotards?$|_bodysuits?$|_thighhighs?$|_kneehighs?$|_stockings?$|_pantyhose$|"
            r"_socks?$|_shoes?$|_boots?$|_heels?$|_sandals?$|_gloves?$|_hats?$|_caps?$|"
            r"_berets?$|_helmets?$|_hoods?$|_crowns?$|_tiaras?$|_glasses$|_masks?$|"
            r"_chokers?$|_collars?$|_necklaces?$|_earrings?$|_bracelets?$|_ribbons?$|_bows?$|"
            r"_scar(?:f|ves)$|_neckties?$|_bowties?$|_aprons?$|_capes?$|_cloaks?$|_armor$|"
            r"_pants$|_shorts$|_jeans$|_belts?$|"
            r"_(?:footwear|headwear|headgear|legwear|handwear|eyewear|neckwear|underwear|swimwear)|"
            r"_(?:clothes|clothing|costume|outfit|attire)$)"
        ),
        "clothing",
    ),
)

_CACHE_LOCK = threading.Lock()
_TAG_GROUP_CACHE: dict[str, str] | None = None


def normalize_raw_tag(raw_name: str) -> str:
    """Normalize a tag name into underscore-delimited lowercase, preserving kaomoji."""
    text = str(raw_name or "").strip()
    if not text:
        return ""
    if text in KAOMOJI:
        return text
    lower_kaomoji = text.lower()
    if lower_kaomoji in KAOMOJI:
        return lower_kaomoji
    return re.sub(r"\s+", "_", lower_kaomoji)


def classify_tag_fallback(raw_name: str) -> str:
    """Deterministic pattern-based fallback classifier for unseen or unmapped tags."""
    norm = normalize_raw_tag(raw_name)
    if not norm:
        return "other"
    if norm in KAOMOJI or str(raw_name).strip() in KAOMOJI:
        return "expression"
    if norm in CURATED_TAG_OVERRIDES:
        return CURATED_TAG_OVERRIDES[norm]
    for pattern, group_key in _FALLBACK_RULES:
        if pattern.search(norm):
            return group_key
    return "other"


def load_tag_group_map(data_path: Path | str | None = None) -> dict[str, str]:
    """Load and cache the static `{normalized_tag: group_key}` mapping from JSON."""
    global _TAG_GROUP_CACHE
    if data_path is None and _TAG_GROUP_CACHE is not None:
        return _TAG_GROUP_CACHE

    target = Path(data_path) if data_path is not None else DATA_FILE
    mapping: dict[str, str] = {}
    if target.is_file():
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
            groups = payload.get("groups") if isinstance(payload, dict) else None
            if isinstance(groups, dict):
                for group_key, tag_list in groups.items():
                    if group_key not in GROUP_MAP or not isinstance(tag_list, list):
                        continue
                    for tag in tag_list:
                        norm = normalize_raw_tag(str(tag))
                        if norm:
                            mapping[norm] = group_key
        except Exception:
            mapping = {}

    if data_path is None:
        with _CACHE_LOCK:
            if _TAG_GROUP_CACHE is None:
                _TAG_GROUP_CACHE = mapping
            return _TAG_GROUP_CACHE
    return mapping


def clear_tag_group_cache() -> None:
    """Clear the cached static tag-group lookup map (primarily for tests)."""
    global _TAG_GROUP_CACHE
    with _CACHE_LOCK:
        _TAG_GROUP_CACHE = None


def classify_tag(raw_name: str, category: int = 0) -> str:
    """Classify a Danbooru/WD Tagger prediction into one of the 10 semantic groups."""
    cat = int(category)
    if cat == 4:
        return "character"
    if cat == 9:
        return "other"

    norm = normalize_raw_tag(raw_name)
    if not norm:
        return "other"
    if norm in KAOMOJI or str(raw_name).strip() in KAOMOJI:
        return "expression"
    if norm in CURATED_TAG_OVERRIDES:
        return CURATED_TAG_OVERRIDES[norm]

    static_map = load_tag_group_map()
    mapped = static_map.get(norm)
    if mapped in GROUP_MAP:
        return mapped

    return classify_tag_fallback(norm)


def get_group_spec(group_key: str) -> dict[str, Any]:
    """Return descriptor dict for a semantic group key, defaulting to `other`."""
    return GROUP_MAP.get(group_key, GROUP_MAP["other"])


def resolve_enabled_groups(preset: str, toggles: dict[str, bool]) -> frozenset[str]:
    """Resolve enabled group keys from a preset name or per-group boolean toggles."""
    preset_info = CATEGORY_PRESETS.get(str(preset or "custom"))
    if preset_info is not None and preset_info["enabled"] is not None:
        return preset_info["enabled"]

    enabled: set[str] = set()
    for key in GROUP_KEYS:
        if toggles.get(key, True):
            enabled.add(key)
    return frozenset(enabled)

"""Central configuration for the Calory project.

Single source of truth for paths, class mapping, and the calorie table.
Class order is taken from ``dataset/data.yaml``; calorie values are embedded in
the class names there and mirrored here in a clean structure.

No magic numbers should live outside this module; import from here instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATA_YAML = DATASET_DIR / "data.yaml"
BEST_PT = MODELS_DIR / "best.pt"
BEST_ONNX = MODELS_DIR / "best.onnx"

# --------------------------------------------------------------------------- #
# Class mapping
# --------------------------------------------------------------------------- #
# Exact order from dataset/data.yaml — DO NOT reorder. YOLO predicts integer
# class ids that index into this list.
RAW_CLASS_NAMES: list[str] = [
    "Ayam Goreng -260 kal per 100 gr-",
    "Capcay -67 kal per 100gr-",
    "Nasi -129 kal per 100gr-",
    "Sayur bayam -36 kal per 100gr-",
    "Sayur kangkung -98 kal per 100gr-",
    "Sayur sop -22 kal per 100gr-",
    "Tahu -80 kal per 100 gr-",
    "Telur Dadar -93 kal per 100gr-",
    "Telur Mata Sapi -110kal1butir-",
    "Telur Rebus -78kal 1butir-",
    "Tempe -225 kal per 100 gr-",
    "Tumis buncis -65 kal per 100gr-",
    "food-z7P4",
]

# Calorie basis: how 1 "standard portion" is defined per the problem statement.
PER_100G = "per_100g"   # default portion assumed = 100 g
PER_UNIT = "per_unit"   # default portion assumed = 1 piece (e.g. 1 egg)


@dataclass(frozen=True)
class FoodClass:
    """One detectable food class and its calorie metadata."""

    id: int
    name: str            # clean display name
    calorie: float       # kcal per basis unit
    basis: str           # PER_100G or PER_UNIT
    has_data: bool       # True if the class has training annotations (audit Phase 1)


# ``has_data`` reflects the dataset audit (notebook 01): all 12 real food
# classes have training annotations; only ``food-z7P4`` is a phantom (1 total).
# NOTE: classes 0, 2, 3, 5 appear ONLY in the train split — they are trained but
# have NO val/test instances, so their accuracy cannot be measured (see audit).
# Annotation totals (all splits) shown in comments.
FOOD_CLASSES: list[FoodClass] = [
    FoodClass(0, "Ayam Goreng", 260, PER_100G, True),     # 90  (train-only)
    FoodClass(1, "Capcay", 67, PER_100G, True),           # 34
    FoodClass(2, "Nasi", 129, PER_100G, True),            # 84  (train-only)
    FoodClass(3, "Sayur Bayam", 36, PER_100G, True),      # 63  (train-only)
    FoodClass(4, "Sayur Kangkung", 98, PER_100G, True),   # 154
    FoodClass(5, "Sayur Sop", 22, PER_100G, True),        # 10  (minority, train-only)
    FoodClass(6, "Tahu", 80, PER_100G, True),             # 95
    FoodClass(7, "Telur Dadar", 93, PER_100G, True),      # 325
    FoodClass(8, "Telur Mata Sapi", 110, PER_UNIT, True), # 315
    FoodClass(9, "Telur Rebus", 78, PER_UNIT, True),      # 162
    FoodClass(10, "Tempe", 225, PER_100G, True),          # 232
    FoodClass(11, "Tumis Buncis", 65, PER_100G, True),    # 30
    FoodClass(12, "food-z7P4", 0, PER_100G, False),       # 1 annotation = phantom
]

# Convenience lookups
FOOD_BY_ID: dict[int, FoodClass] = {f.id: f for f in FOOD_CLASSES}
DISPLAY_NAMES: dict[int, str] = {f.id: f.name for f in FOOD_CLASSES}
NUM_CLASSES = len(FOOD_CLASSES)

# Classes the trained model can actually detect (have annotations).
TRAINED_CLASS_IDS: list[int] = [f.id for f in FOOD_CLASSES if f.has_data]

# --------------------------------------------------------------------------- #
# Inference defaults (explicit, per project guardrails — no hidden defaults)
# --------------------------------------------------------------------------- #
CONF_THRESHOLD = 0.25   # detection confidence threshold
IOU_THRESHOLD = 0.45    # NMS IoU threshold
# Inference resolution. Training was at 640, but real photos often pack several
# dishes into a wide frame; at 640 each dish downscales too small to detect.
# Running inference at 1280 (model is fully-convolutional, so higher res is fine)
# recovers those detections. The ONNX model is exported to match this size.
IMG_SIZE = 1280

# Default-mode portion assumption: 1 detection = 1 standard portion.
DEFAULT_PORTION_GRAMS = 100.0  # used only to express per_100g portion as grams

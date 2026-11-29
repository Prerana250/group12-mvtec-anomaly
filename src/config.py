"""Frozen project settings. Change these only by team agreement, and commit the change.

Every number here comes from the Group 12 proposal (Sections C, E, F).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "data" / "manifests"

CATEGORIES = ["cable", "metal_nut"]

# Published MVTec AD counts (Bergmann et al., CVPR 2019). The check script fails if the
# downloaded copy does not match these.
EXPECTED = {
    "cable": {
        "train_good": 224,
        "test_good": 58,
        "test_defect": 92,
        "defect_types": 8,
    },
    "metal_nut": {
        "train_good": 220,
        "test_good": 22,
        "test_defect": 93,
        "defect_types": 4,
    },
}

# Three disjoint pools carved out of train/good (proposal, Section C table).
SPLIT_SIZES = {
    "cable": {"fit": 144, "dev": 20, "calib": 60},
    "metal_nut": {"fit": 140, "dev": 20, "calib": 60},
}

# Image budgets for the sweep: PERCENTAGES of the fitting pool, nested within a seed.
# Team decision (28 Nov 2026): 5%, 20%, 50%, 100%. Each is turned into an image count by
# rounding: cable (144) -> 7, 29, 72, 144; metal nut (140) -> 7, 28, 70, 140.
BUDGET_PERCENTS = [5, 20, 50, 100]


def budget_count(category: str, percent: int) -> int:
    full = SPLIT_SIZES[category]["fit"]
    return max(1, round(full * percent / 100))


def budgets(category: str) -> list[int]:
    """Image counts for this category, smallest first."""
    return [budget_count(category, p) for p in BUDGET_PERCENTS]

SEEDS = [0, 1, 2]

# The split itself is made once with this seed and then frozen; experiment seeds above only
# change which images go into the smaller budgets.
SPLIT_SEED = 12

IMAGE_SIZE = 256

# Near-duplicate rule: two normal images are flagged if the correlation of their fine surface
# texture (256x256 grayscale minus a blurred copy) is at least this value. Texture is what
# makes one physical part different from another; overall shape is shared by every part, so
# shape-based hashes flag nearly everything (we saw that on metal nut).
# Metal nut, real data: a planted near-copy scores 0.999, the closest real pair (train 140/166,
# possibly the same nut re-shot) 0.88, the next 0.75, the median 0.18.
NEAR_DUP_MIN_CORR = 0.80

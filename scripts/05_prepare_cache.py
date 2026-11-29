"""Step 5: cache every training-normal image at 256x256 and build the synthetic validation set.

Outputs (in cache/, not committed -- regenerate with this script):
  cache/<category>_normals.npz   images (N x 256 x 256 x 3 uint8) and paths for train/good
  cache/<category>_val.npz       dev normals + synthetic defects (see src/synth.py)

The test split is not read.

Usage:
    python scripts/05_prepare_cache.py --data-root /path/to/mvtec_ad [--categories cable]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CATEGORIES, IMAGE_SIZE, ROOT  # noqa: E402
from src.data import load_split  # noqa: E402
from src.synth import make_validation_set  # noqa: E402

CACHE = ROOT / "cache"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES, choices=CATEGORIES)
    ap.add_argument("--synth-seed", type=int, default=7)
    args = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    for cat in args.categories:
        split = load_split(cat)
        paths = sorted(p for pool in split["pools"].values() for p in pool)
        imgs = np.stack([np.asarray(Image.open(args.data_root / p).convert("RGB")
                                    .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR))
                         for p in paths])
        np.savez_compressed(CACHE / f"{cat}_normals.npz", images=imgs, paths=np.array(paths))
        idx = {p: i for i, p in enumerate(paths)}
        dev = split["pools"]["dev"]
        val = make_validation_set(imgs[[idx[p] for p in dev]], dev, seed=args.synth_seed)
        np.savez_compressed(CACHE / f"{cat}_val.npz", **val)
        print(f"[{cat}] cached {len(paths)} normals; validation set {len(val['labels'])} images "
              f"({(val['labels'] == 0).sum()} normal, {(val['labels'] == 1).sum()} synthetic defects)")


if __name__ == "__main__":
    main()

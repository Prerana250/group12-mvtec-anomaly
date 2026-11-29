"""Build a tiny fake dataset with the exact MVTec AD folder layout and counts for cable and
metal_nut, so the pipeline can be tested before (or without) the real download.
A few near-duplicate pairs are planted in train/good so the audit has something to find.

    python tests/make_fake_mvtec.py --out /tmp/fake_mvtec
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

LAYOUT = {
    "cable": {"train": 224, "good": 58,
              "defects": {"bent_wire": 13, "cable_swap": 12, "combined": 11, "cut_inner_insulation": 14,
                          "cut_outer_insulation": 10, "missing_cable": 12, "missing_wire": 10, "poke_insulation": 10}},
    "metal_nut": {"train": 220, "good": 22,
                  "defects": {"bent": 25, "color": 22, "flip": 23, "scratch": 23}},
}


def random_image(rng, size=64):
    # smooth random blobs so the difference hash is stable
    base = rng.random((8, 8, 3))
    img = Image.fromarray((base * 255).astype(np.uint8)).resize((size, size), Image.Resampling.BICUBIC)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--planted-dups", type=int, default=6)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    for cat, spec in LAYOUT.items():
        tr = args.out / cat / "train" / "good"
        tr.mkdir(parents=True, exist_ok=True)
        imgs = [random_image(rng) for _ in range(spec["train"])]
        for k in range(args.planted_dups):  # image 2k+1 becomes a slightly brighter copy of 2k
            a = np.asarray(imgs[2 * k]).astype(np.int16) + 3
            imgs[2 * k + 1] = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        for i, im in enumerate(imgs):
            im.save(tr / f"{i:03d}.png")
        g = args.out / cat / "test" / "good"
        g.mkdir(parents=True, exist_ok=True)
        for i in range(spec["good"]):
            random_image(rng).save(g / f"{i:03d}.png")
        for d, n in spec["defects"].items():
            td = args.out / cat / "test" / d
            md = args.out / cat / "ground_truth" / d
            td.mkdir(parents=True, exist_ok=True)
            md.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                random_image(rng).save(td / f"{i:03d}.png")
                m = np.zeros((64, 64), np.uint8)
                m[20:30, 20:30] = 255
                Image.fromarray(m).save(md / f"{i:03d}_mask.png")
    print(f"fake MVTec written to {args.out}")


if __name__ == "__main__":
    main()

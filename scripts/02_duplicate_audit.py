"""Step 2: find exact and near-duplicate NORMAL images (proposal, Section C, "Splits and leakage").

For every train/good and test/good image:
  - exact duplicate: identical decoded pixels (SHA-256 of the pixel array)
  - near duplicate:  correlation of fine surface texture >= NEAR_DUP_MIN_CORR (src/config.py).
                     Texture identifies the physical part; overall shape does not, because every
                     nut / cable looks the same from far away.

Outputs (commit both):
  data/manifests/duplicate_pairs_<category>.csv   every flagged pair, with its correlation
  data/manifests/duplicate_groups_<category>.csv  train/good images joined into groups;
                                                  step 3 keeps each group inside ONE pool
  data/manifests/duplicate_top_<category>.csv     the 20 most similar pairs, flagged or not,
                                                  so the team can eyeball the threshold

Pairs that link a training normal to a test normal are reported but cannot be fixed by
re-splitting (the test split is fixed by MVTec); mention them in the write-up. Only test/good
images are read here -- nothing is scored.

Usage:
    python scripts/02_duplicate_audit.py --data-root /path/to/mvtec_ad [--categories cable]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CATEGORIES, MANIFEST_DIR, NEAR_DUP_MIN_CORR  # noqa: E402
from src.io_utils import (load_rgb, pixel_sha256, rel, scan_category,  # noqa: E402
                          texture_vector, write_csv)


class UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def audit(data_root: Path, cat: str, min_corr: float, out_dir: Path) -> None:
    s = scan_category(data_root, cat)
    items = [(rel(p, data_root), "train", p) for p in s["train_good"]]
    items += [(rel(p, data_root), "test", p) for p in s["test"].get("good", [])]
    keys = [k for k, _, _ in items]
    split = {k: sp for k, sp, _ in items}

    px, vecs = {}, []
    for k, _, p in items:
        img = load_rgb(p)
        px[k] = pixel_sha256(img)
        vecs.append(texture_vector(img))
    C = np.stack(vecs) @ np.stack(vecs).T

    pairs, all_pairs = [], []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            c = float(C[i, j])
            exact = px[keys[i]] == px[keys[j]]
            row = {"image_a": keys[i], "image_b": keys[j], "split_a": split[keys[i]],
                   "split_b": split[keys[j]], "kind": "exact" if exact else "near",
                   "texture_corr": round(c, 4)}
            all_pairs.append(row)
            if exact or c >= min_corr:
                pairs.append(row)

    # groups over TRAIN images only (those are the ones we are free to split)
    train_keys = [k for k in keys if split[k] == "train"]
    uf = UnionFind(train_keys)
    for pr in pairs:
        if pr["split_a"] == "train" and pr["split_b"] == "train":
            uf.union(pr["image_a"], pr["image_b"])
    roots = sorted({uf.find(k) for k in train_keys})
    gid = {r: n for n, r in enumerate(roots)}
    groups = [{"path": k, "group": gid[uf.find(k)]} for k in train_keys]

    top = sorted(all_pairs, key=lambda r: -r["texture_corr"])[:20]
    write_csv(out_dir / f"duplicate_pairs_{cat}.csv", pairs)
    write_csv(out_dir / f"duplicate_groups_{cat}.csv", groups)
    write_csv(out_dir / f"duplicate_top_{cat}.csv", top)

    corr = np.array([r["texture_corr"] for r in all_pairs])
    kinds = Counter((p["kind"], f"{p['split_a']}-{p['split_b']}") for p in pairs)
    sizes = Counter(Counter(g["group"] for g in groups).values())
    print(f"\n[{cat}] {len(train_keys)} train normals, {len(keys) - len(train_keys)} test normals")
    print(f"  texture correlation over all pairs: median {np.median(corr):.2f}, "
          f"99th pct {np.quantile(corr, .99):.2f}, max {corr.max():.3f}")
    print("  closest pairs: " + ", ".join(f"{r['texture_corr']:.3f}" for r in top[:6]))
    print(f"  flagged (>= {min_corr}): {len(pairs)}  "
          + ", ".join(f"{k[0]} {k[1]}: {v}" for k, v in sorted(kinds.items())))
    for p in pairs[:10]:
        print(f"    {p['texture_corr']:.3f}  {p['image_a']}  <->  {p['image_b']}")
    print(f"  train groups: {len(roots)}  (group size -> count: {dict(sorted(sizes.items()))})")
    print(f"  Open a few pairs from duplicate_top_{cat}.csv side by side before freezing the threshold.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES, choices=CATEGORIES,
                    help="run on a subset, e.g. --categories metal_nut")
    ap.add_argument("--min-corr", type=float, default=NEAR_DUP_MIN_CORR)
    ap.add_argument("--out-dir", type=Path, default=MANIFEST_DIR)
    args = ap.parse_args()
    for cat in args.categories:
        audit(args.data_root, cat, args.min_corr, args.out_dir)


if __name__ == "__main__":
    main()

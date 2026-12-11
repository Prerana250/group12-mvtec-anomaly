"""E11 (validation only, stretch): robustness to a global brightness change.

Multiplies every pixel of the validation images AND the calibration normals by a factor
(0.7, 0.85, 1.0, 1.15, 1.3; clipped to 0-255), as if the line lighting changed. For each frozen
model it reports, per factor:
  - image AUROC on the shifted validation set
  - FPR and recall with the FIXED threshold (from unshifted calibration normals)
  - FPR and recall with a RECALIBRATED threshold (from shifted calibration normals)
The difference shows how much of the false-alarm budget a lighting change costs, and whether
recalibrating on 60 new normal images restores it. The test set is not read.

Usage:
    python scripts/14_brightness_shift.py --weights resnet18-f37072fd.pth [--device cuda]
Writes results/e11_brightness.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CATEGORIES, ROOT  # noqa: E402
from src.device import add_device_arg, get_device  # noqa: E402
from src.experiment_utils import (CACHE, SEEDS, ae_checkpoint, ae_score, iter_pc_runs, load_category,  # noqa: E402
                                  pc_score, write_json)
from src.metrics import auroc, conformal_threshold, rates_at  # noqa: E402
from src.patchcore_lite import descriptors, load_backbone  # noqa: E402

FACTORS = [0.7, 0.85, 1.0, 1.15, 1.3]
PC_SUBSET = [("coreset", 2048, 100), ("coreset", 2048, 20), ("random", 2048, 100)]


def shift(imgs, f):
    return np.clip(imgs.astype(np.float32) * f, 0, 255).astype(np.uint8)


def summarize(y, s_val, s_cal, thr_fixed):
    thr_re = conformal_threshold(s_cal, 0.05)
    fx, re = rates_at(y, s_val, thr_fixed), rates_at(y, s_val, thr_re)
    return {"auroc": auroc(y, s_val),
            "fixed": {"fpr": fx["fpr"], "recall": fx["recall"]},
            "recalibrated": {"fpr": re["fpr"], "recall": re["recall"], "threshold": thr_re}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES, choices=CATEGORIES)
    ap.add_argument("--quick", action="store_true", help="1 seed, 1 config (for testing the code)")
    add_device_arg(ap)
    args = ap.parse_args()
    device = get_device(args.device)
    seeds = SEEDS if not args.quick else [0]
    subset = PC_SUBSET if not args.quick else PC_SUBSET[:1]
    backbone = load_backbone(args.weights, device)
    out = {}
    for cat in args.categories:
        split, normals, idx = load_category(cat)
        val = np.load(CACHE / f"{cat}_val.npz")
        y = val["labels"]
        cal = normals["images"][[idx[p] for p in split["pools"]["calib"]]]
        feat = CACHE / f"{cat}_resnet18_desc.npz"
        D_norm = np.load(feat)["normals"] if feat.exists() else descriptors(backbone, normals["images"])
        D = {f: (descriptors(backbone, shift(val["images"], f)), descriptors(backbone, shift(cal, f))) for f in FACTORS}
        res = {}
        for name, rule, cap, pct, s, bank in iter_pc_runs(D_norm, idx, split, device, subset, seeds):
            thr = conformal_threshold(pc_score(bank, D[1.0][1], device)[0], 0.05)
            for f in FACTORS:
                r = summarize(y, pc_score(bank, D[f][0], device)[0], pc_score(bank, D[f][1], device)[0], thr)
                res.setdefault(name, {}).setdefault(str(f), []).append({"seed": s, **r})
            print(f"[{cat}] {name} s{s}: " + " | ".join(
                f"x{f}: AUROC {res[name][str(f)][-1]['auroc']:.3f} FPR fixed {res[name][str(f)][-1]['fixed']['fpr']:.2f}"
                for f in FACTORS), flush=True)
        for s in seeds:
            m = ae_checkpoint(cat, 100, s, device)
            thr = conformal_threshold(ae_score(m, cal, device)[0], 0.05)
            for f in FACTORS:
                r = summarize(y, ae_score(m, shift(val["images"], f), device)[0], ae_score(m, shift(cal, f), device)[0], thr)
                res.setdefault("AE-100", {}).setdefault(str(f), []).append({"seed": s, **r})
        out[cat] = res
    write_json(ROOT / "results" / "e11_brightness.json", {"factors": FACTORS, "results": out})


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()

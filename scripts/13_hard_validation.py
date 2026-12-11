"""E9 (validation only): harder synthetic defects and recall at a strict threshold.

Builds a second synthetic set from the 20 dev normals with smaller, lower-contrast defects
(src/synth.py, hard=True, seed 8) and scores every frozen configuration on it:
  - image AUROC on the standard and the hard set, and per defect type on the hard set
  - recall and FPR at the usual threshold (58th of 60 calib scores, alpha 0.05) and at the
    strictest one (max of the 60 calib scores, nominal FPR 1/61 = 1.6%)
Tests failure modes 2 (subtle defects) and 3 (saturation). The test set is not read.

Usage:
    python scripts/13_hard_validation.py --weights resnet18-f37072fd.pth [--device cuda]
Needs scripts 05 (cache) and 07 (autoencoder checkpoints) first.
Writes results/e9_hard_validation.json and cache/<category>_val_hard.npz.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CATEGORIES, ROOT  # noqa: E402
from src.device import add_device_arg, get_device  # noqa: E402
from src.experiment_utils import (CACHE, PC_CONFIGS, SEEDS, ae_checkpoint, ae_score, iter_pc_runs,  # noqa: E402
                                  load_category, pc_score, write_json)
from src.metrics import auroc, conformal_threshold, rates_at  # noqa: E402
from src.patchcore_lite import descriptors, load_backbone  # noqa: E402
from src.synth import TYPES, make_validation_set  # noqa: E402


def evaluate(y, types, s_std, s_hard, s_cal, y_std):
    t05 = conformal_threshold(s_cal, 0.05)
    tmax = float(np.max(s_cal))  # strictest calibration threshold
    by_type = {t: auroc(y[(types == t) | (types == "good")], s_hard[(types == t) | (types == "good")]) for t in TYPES}
    r = lambda yy, ss, th: {k: v for k, v in rates_at(yy, ss, th).items() if k in ("recall", "fpr", "tp", "fp", "fn", "tn")}
    return {"auroc_standard": auroc(y_std, s_std), "auroc_hard": auroc(y, s_hard), "auroc_hard_by_type": by_type,
            "thr_alpha05": t05, "thr_calib_max": tmax,
            "hard_at_alpha05": r(y, s_hard, t05), "hard_at_calib_max": r(y, s_hard, tmax),
            "standard_at_calib_max": r(y_std, s_std, tmax)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES, choices=CATEGORIES)
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 configs (for testing the code)")
    add_device_arg(ap)
    args = ap.parse_args()
    device = get_device(args.device)
    configs = PC_CONFIGS if not args.quick else [("coreset", 2048, 100), ("random", 2048, 100)]
    seeds = SEEDS if not args.quick else [0]
    backbone = load_backbone(args.weights, device)
    out = {}
    for cat in args.categories:
        split, normals, idx = load_category(cat)
        dev = split["pools"]["dev"]
        hard = make_validation_set(normals["images"][[idx[p] for p in dev]], dev, seed=8, hard=True)
        np.savez_compressed(CACHE / f"{cat}_val_hard.npz", **hard)
        std = np.load(CACHE / f"{cat}_val.npz")
        y, types, y_std = hard["labels"], hard["types"], std["labels"]
        cal_imgs = normals["images"][[idx[p] for p in split["pools"]["calib"]]]

        feat = CACHE / f"{cat}_resnet18_desc.npz"
        D_norm = np.load(feat)["normals"] if feat.exists() else descriptors(backbone, normals["images"])
        D_std, D_hard = descriptors(backbone, std["images"]), descriptors(backbone, hard["images"])
        D_cal = D_norm[[idx[p] for p in split["pools"]["calib"]]]
        runs = []
        for name, rule, cap, pct, s, bank in iter_pc_runs(D_norm, idx, split, device, configs, seeds):
            r = evaluate(y, types, pc_score(bank, D_std, device)[0], pc_score(bank, D_hard, device)[0],
                         pc_score(bank, D_cal, device)[0], y_std)
            runs.append({"config": name, "seed": s, **r})
            print(f"[{cat}] {name:12s} s{s} AUROC std {r['auroc_standard']:.3f} hard {r['auroc_hard']:.3f} "
                  f"| recall@max-calib std {r['standard_at_calib_max']['recall']:.2f} hard {r['hard_at_calib_max']['recall']:.2f}", flush=True)
        for pct in ([20, 100] if not args.quick else [100]):
            for s in seeds:
                m = ae_checkpoint(cat, pct, s, device)
                r = evaluate(y, types, ae_score(m, std["images"], device)[0], ae_score(m, hard["images"], device)[0],
                             ae_score(m, cal_imgs, device)[0], y_std)
                runs.append({"config": f"AE-{pct}", "seed": s, **r})
                print(f"[{cat}] AE-{pct:<9d} s{s} AUROC std {r['auroc_standard']:.3f} hard {r['auroc_hard']:.3f}", flush=True)
        out[cat] = runs
    write_json(ROOT / "results" / "e9_hard_validation.json", out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()

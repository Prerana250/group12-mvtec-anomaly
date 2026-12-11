"""Step 8: PatchCore-style baseline and the team investigation (budget sweep and ablations).

For each category: extract descriptors once for every training normal and every validation
image (cached), then for each configuration build a bank from the fit subset and score the
synthetic validation set and the calibration pool. The test set is never read.

Configurations per category (x seeds 0, 1, 2):
  coreset, capacity 2048, budget 5/20/50/100%      -> main comparison (H1)
  random,  capacity 2048, budget 20/100%            -> ablation 1, selection rule (H2)
  coreset, capacity 512,  budget 100%               -> ablation 2, bank capacity

Usage:
    python scripts/08_patchcore.py --weights resnet18-f37072fd.pth [--categories cable] [--device cuda]
Uses the GPU automatically when one is available. Timing fields keep their old names
(..._cpu) for compatibility; the "device" field says where each run actually happened.
Writes results/patchcore/<category>.json (+ .npz with scores and maps).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CATEGORIES, ROOT, SEEDS  # noqa: E402
from src.data import load_split  # noqa: E402
from src.metrics import auroc, conformal_threshold, pixel_auroc, rates_at  # noqa: E402
from src.device import add_device_arg, get_device, sync  # noqa: E402
from src.patchcore_lite import build_bank, descriptors, load_backbone, score  # noqa: E402

CACHE = ROOT / "cache"
CONFIGS = ([("coreset", 2048, p) for p in (5, 20, 50, 100)]
           + [("random", 2048, p) for p in (20, 100)]
           + [("coreset", 512, 100)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES, choices=CATEGORIES)
    ap.add_argument("--threads", type=int, default=2, help="CPU threads (CPU runs only)")
    add_device_arg(ap)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    model = load_backbone(args.weights, device)
    out_dir = ROOT / "results" / "patchcore"
    out_dir.mkdir(parents=True, exist_ok=True)

    for cat in args.categories:
        split = load_split(cat)
        normals = np.load(CACHE / f"{cat}_normals.npz")
        val = np.load(CACHE / f"{cat}_val.npz")
        idx = {p: i for i, p in enumerate(normals["paths"])}

        feat_file = CACHE / f"{cat}_resnet18_desc.npz"
        if feat_file.exists():
            f = np.load(feat_file)
            D_norm, D_val, t_feat = f["normals"], f["val"], float(f["ms_per_img"])
        else:
            sync(device); t0 = time.time()
            D_norm = descriptors(model, normals["images"])
            sync(device); t_feat = (time.time() - t0) / len(D_norm) * 1000
            D_val = descriptors(model, val["images"])
            np.savez(feat_file, normals=D_norm, val=D_val, ms_per_img=t_feat)
        D_cal = D_norm[[idx[p] for p in split["pools"]["calib"]]]
        y, types = val["labels"], val["types"]

        runs, keep = [], {}
        for rule, cap, pct in CONFIGS:
            k = split["budget_percents"][str(pct)]
            for seed in SEEDS:
                fit = split["subsets"][str(seed)][str(k)]
                P = D_norm[[idx[p] for p in fit]].reshape(-1, D_norm.shape[-1]).astype(np.float32)
                sync(device); t0 = time.time()
                bank = build_bank(P, cap, rule, seed, device)
                sync(device); t_bank = time.time() - t0
                t0 = time.time()
                s_val, m_val = score(bank, D_val, device=device)
                sync(device); t_inf = (time.time() - t0) / len(D_val) * 1000
                s_cal, _ = score(bank, D_cal, device=device)
                thr = conformal_threshold(s_cal, 0.05)
                r = {"method": "patchcore", "rule": rule, "capacity": cap, "percent": pct,
                     "n_fit": len(fit), "n_patches": int(len(P)), "seed": seed,
                     "val_auroc": auroc(y, s_val),
                     "val_auroc_by_type": {t: auroc(y[(types == t) | (types == "good")],
                                                    s_val[(types == t) | (types == "good")])
                                           for t in ["cutpaste", "scratch", "blotch"]},
                     "val_pixel_auroc": pixel_auroc(val["masks"][y == 1], m_val[y == 1]),
                     "threshold": thr, "at_threshold": rates_at(y, s_val, thr),
                     "device": dev_name, "bank_build_s": round(t_bank, 2), "infer_ms_per_img_cpu_excl_features": round(t_inf, 2),
                     "feature_ms_per_img_cpu": round(t_feat, 2),
                     "bank_bytes_float32": int(bank.size * 4)}
                runs.append(r)
                tag = f"{rule}_c{cap}_p{pct}_s{seed}"
                keep[f"{tag}_val"] = s_val
                keep[f"{tag}_cal"] = s_cal
                if seed == 0:
                    keep[f"{tag}_maps"] = m_val.astype(np.float16)
                print(f"[{cat}] {tag:24s} n={len(fit):3d} AUROC {r['val_auroc']:.3f} "
                      f"pix {r['val_pixel_auroc']:.3f} bank {t_bank:5.1f}s", flush=True)
        (out_dir / f"{cat}.json").write_text(json.dumps(runs, indent=1))
        np.savez_compressed(out_dir / f"{cat}.npz", **keep)


if __name__ == "__main__":
    main()

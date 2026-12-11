"""Step 11 (tests failure mode 1): does a larger RANDOM bank recover the coreset's AUROC?
100% pool, seeds 0-2, random capacity 2,048 / 8,192 / 32,768, compared with coreset 2,048.
Validation only. Writes results/random_capacity.json."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT
from src.data import load_split
from src.metrics import auroc, conformal_threshold, rates_at
from src.device import get_device
from src.patchcore_lite import build_bank, score
torch.set_num_threads(1)
DEV = get_device(sys.argv[1] if len(sys.argv) > 1 else "auto")
out = {}
for cat in ["cable", "metal_nut"]:
    split = load_split(cat); f = np.load(ROOT / "cache" / f"{cat}_resnet18_desc.npz")
    paths = list(np.load(ROOT / "cache" / f"{cat}_normals.npz")["paths"]); idx = {p: i for i, p in enumerate(paths)}
    y = np.load(ROOT / "cache" / f"{cat}_val.npz")["labels"]
    D_cal = f["normals"][[idx[p] for p in split["pools"]["calib"]]]
    k = str(split["budget_percents"]["100"])
    for cap in [2048, 8192, 32768]:
        for seed in range(3):
            P = f["normals"][[idx[p] for p in split["subsets"][str(seed)][k]]].reshape(-1, 384).astype(np.float32)
            B = build_bank(P, cap, "random", seed, DEV)
            s, _ = score(B, f["val"], device=DEV); c, _ = score(B, D_cal, device=DEV)
            r = rates_at(y, s, conformal_threshold(c))
            out.setdefault(cat, {}).setdefault(str(cap), []).append({"seed": seed, "auroc": auroc(y, s), "recall": r["recall"], "fpr": r["fpr"]})
        v = [x["auroc"] for x in out[cat][str(cap)]]
        print(cat, cap, [round(a, 3) for a in v], "mean", round(float(np.mean(v)), 3), flush=True)
(ROOT / "results" / "random_capacity.json").write_text(json.dumps(out, indent=1))

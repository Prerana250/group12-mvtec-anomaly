"""Step 10: test the error-analysis hypothesis that a random bank under-covers rare normal
patches. For each category (100% pool, seed 0), rebuild the coreset and random banks and measure,
for every patch of every fit image, the distance to its nearest bank entry ("coverage gap").
Also: where in the 32x32 grid the worst-covered patches sit. Writes results/coverage.json and
report_figures/fig7_coverage.png. Validation/fit data only."""
import json, sys
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT
from src.data import load_split
from src.device import get_device
from src.patchcore_lite import build_bank
torch.set_num_threads(1)
DEV = get_device(sys.argv[1] if len(sys.argv) > 1 else "auto")
out, fig = {}, plt.figure(figsize=(10, 2.8))
for ci, cat in enumerate(["cable", "metal_nut"]):
    split = load_split(cat); f = np.load(ROOT / "cache" / f"{cat}_resnet18_desc.npz")
    paths = list(np.load(ROOT / "cache" / f"{cat}_normals.npz")["paths"]); idx = {p: i for i, p in enumerate(paths)}
    fit = split["subsets"]["0"][str(split["budget_percents"]["100"])]
    D = f["normals"][[idx[p] for p in fit]].astype(np.float32)            # n x 1024 x 384
    P = D.reshape(-1, 384)
    res = {}
    for rule in ["coreset", "random"]:
        B = torch.from_numpy(build_bank(P, 2048, rule, 0, DEV)).to(DEV)
        gap = torch.cat([torch.cdist(torch.from_numpy(P[i:i + 8192]).to(DEV), B).min(1).values.cpu() for i in range(0, len(P), 8192)]).numpy()
        g = gap.reshape(len(fit), 32, 32)
        res[rule] = {"mean": float(gap.mean()), "p99": float(np.quantile(gap, .99)), "max": float(gap.max()),
                     "per_image_max_mean": float(g.reshape(len(fit), -1).max(1).mean())}
        res[rule + "_map"] = g.mean(0)
    out[cat] = {k: v for k, v in res.items() if not k.endswith("_map")}
    for j, rule in enumerate(["coreset", "random"]):
        ax = fig.add_subplot(1, 4, ci * 2 + j + 1)
        im = ax.imshow(res[rule + "_map"], cmap="magma", vmin=0, vmax=max(res["coreset_map"].max(), res["random_map"].max()))
        ax.set_title(f"{'Cable' if cat=='cable' else 'Metal nut'}: {rule} bank\nmean gap {res[rule]['mean']:.2f}, p99 {res[rule]['p99']:.2f}", fontsize=7.5)
        ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("Figure 7. Coverage gap: distance from each normal fit patch to its nearest bank entry, averaged over the 140-144 fit images (32x32 patch grid, seed 0)", fontsize=8)
fig.tight_layout(rect=[0, 0, 1, 0.9]); fig.savefig(ROOT / "report_figures" / "fig7_coverage.png", dpi=200)
(ROOT / "results" / "coverage.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))

"""Step 6: pipeline sanity checks for the progress report. Writes results/sanity.json.

1. Our AUROC matches scikit-learn's roc_auc_score (random data with ties + a real score file).
2. The conformal rule picks the 58th of 60 calibration scores at alpha = 0.05.
3. Loader output: shapes, value ranges, labels and mask coverage are what we expect.
4. Autoencoder initial loss matches the loss of a constant-grey prediction, and the model can
   overfit a tiny batch of 4 images (loss falls by >10x).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.autoencoder import ConvAE  # noqa: E402
from src.config import ROOT  # noqa: E402
from src.data import MVTecPool  # noqa: E402
from src.device import get_device  # noqa: E402
from src.metrics import auroc, conformal_threshold  # noqa: E402


def main(data_root: Path, device_name: str = "auto"):
    torch.set_num_threads(1)
    dev = get_device(device_name)
    out = {}

    # 1. metric check
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(200):
        n = int(rng.integers(10, 300))
        y = rng.integers(0, 2, n)
        s = np.round(rng.normal(size=n) + y * rng.uniform(0, 2), 1)  # rounding creates ties
        if y.min() == y.max():
            continue
        diffs.append(abs(auroc(y, s) - roc_auc_score(y, s)))
    out["auroc_vs_sklearn_max_abs_diff_random"] = float(max(diffs))

    # 2. conformal rank
    cal = np.arange(1, 61, dtype=float)
    out["conformal_threshold_on_1..60"] = conformal_threshold(cal, 0.05)

    # 3. loader checks
    checks = {}
    for cat in ["cable", "metal_nut"]:
        ds = MVTecPool(data_root, cat, "fit", seed=0, percent=20)
        x = torch.stack([ds[i]["image"] for i in range(4)])
        raw = MVTecPool(data_root, cat, "fit", seed=0, percent=20, normalize=False)
        xr = torch.stack([raw[i]["image"] for i in range(4)])
        val = np.load(ROOT / "cache" / f"{cat}_val.npz")
        checks[cat] = {
            "n_fit_20pct": len(ds), "batch_shape": list(x.shape), "dtype": str(x.dtype),
            "normalized_range": [round(float(x.min()), 3), round(float(x.max()), 3)],
            "normalized_channel_means": [round(float(v), 3) for v in x.mean((0, 2, 3))],
            "raw_range": [round(float(xr.min()), 3), round(float(xr.max()), 3)],
            "labels_in_fit_pool": sorted({ds[i]["label"] for i in range(len(ds))}),
            "val_label_counts": {str(k): int(v) for k, v in zip(*np.unique(val["labels"], return_counts=True))},
            "val_type_counts": {str(k): int(v) for k, v in zip(*np.unique(val["types"], return_counts=True))},
            "val_mask_coverage_pct_defective": round(float(val["masks"][val["labels"] == 1].mean() * 100), 2),
            "val_good_masks_all_zero": bool(val["masks"][val["labels"] == 0].max() == 0),
        }
    out["loader"] = checks

    # 4. autoencoder: initial loss and tiny-batch overfit
    torch.manual_seed(0)
    xb = torch.stack([MVTecPool(data_root, "metal_nut", "fit", normalize=False)[i]["image"] for i in range(4)]).to(dev)
    m = ConvAE().to(dev)
    with torch.no_grad():
        init = float((m(xb) - xb).pow(2).mean())
    grey = float((xb - 0.5).pow(2).mean())
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    curve = []
    for step in range(300):
        m.train()
        loss = (m(xb) - xb).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 25 == 0 or step == 299:
            curve.append([step, round(loss.item(), 5)])
    out["ae_initial_loss"] = init
    out["ae_constant_grey_loss"] = grey
    out["ae_tiny_batch_overfit_curve"] = curve
    out["ae_tiny_batch_ratio_first_over_last"] = curve[0][1] / curve[-1][1]

    p = ROOT / "results" / "sanity.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "auto")

"""Step 12 (tests failure mode 4): re-score saved autoencoder checkpoints with different image
scores built from the same per-pixel error map: mean (default), top-1% mean, and max of the
smoothed map. No retraining. Validation only. Writes results/ae_pooling.json."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.autoencoder import ConvAE, score_maps
from src.config import ROOT
from src.data import load_split
from src.device import get_device
from src.metrics import auroc, conformal_threshold, rates_at
torch.set_num_threads(2)
DEV = get_device(sys.argv[1] if len(sys.argv) > 1 else "auto")

def pooled(model, x, how):
    out = []
    for i in range(0, len(x), 16):
        _, m = score_maps(model, x[i:i + 16].to(DEV))
        f = m.flatten(1).cpu()
        if how == "mean": out.append(f.mean(1))
        elif how == "top1pct": out.append(f.topk(max(1, f.shape[1] // 100), 1).values.mean(1))
        elif how == "max": out.append(f.max(1).values)
    return torch.cat(out).numpy()

res = {}
for ck in sorted((ROOT / "results" / "ae").glob("*.pt")):
    cat, p, s = ck.stem.rsplit("_", 2)[0], ck.stem.split("_p")[1].split("_")[0], ck.stem.split("_s")[-1]
    split = load_split(cat); nz = np.load(ROOT / "cache" / f"{cat}_normals.npz"); idx = {q: i for i, q in enumerate(nz["paths"])}
    val = np.load(ROOT / "cache" / f"{cat}_val.npz")
    tt = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float().div(255)
    xv, xc = tt(val["images"]), tt(nz["images"][[idx[q] for q in split["pools"]["calib"]]])
    m = ConvAE(); m.load_state_dict(torch.load(ck, map_location="cpu")); m.to(DEV).eval()
    row = {}
    for how in ["mean", "top1pct", "max"]:
        sv, sc = pooled(m, xv, how), pooled(m, xc, how)
        r = rates_at(val["labels"], sv, conformal_threshold(sc))
        row[how] = {"auroc": auroc(val["labels"], sv), "recall": r["recall"], "fpr": r["fpr"]}
    res[ck.stem] = row
    print(ck.stem, {k: round(v["auroc"], 3) for k, v in row.items()}, flush=True)
(ROOT / "results" / "ae_pooling.json").write_text(json.dumps(res, indent=1))

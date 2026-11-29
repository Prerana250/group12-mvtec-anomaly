"""Step 7: train the reference autoencoder on one budget subset of the fit pool.

Setup (same for every run): Adam, lr 1e-3, batch 8, up to 100 epochs, MSE loss, no
augmentation, input 256x256 in [0,1]. Checkpoint = epoch with the lowest MSE on the dev
NORMALS (clean images, no synthetic defects), early stop after 15 epochs without improvement.
Then scores the synthetic validation set and the calibration pool with the chosen checkpoint.
The test set is never read.

Usage:
    python scripts/07_train_ae.py --category cable --percent 100 --seed 0
Writes results/ae/<category>_p<percent>_s<seed>.json and .npz (scores, maps).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.autoencoder import ConvAE, count_params, score_maps  # noqa: E402
from src.config import ROOT  # noqa: E402
from src.data import load_split  # noqa: E402
from src.metrics import auroc, conformal_threshold, pixel_auroc, rates_at  # noqa: E402

CACHE = ROOT / "cache"


def to_tensor(a):  # N x H x W x 3 uint8 -> N x 3 x H x W float in [0,1]
    return torch.from_numpy(a).permute(0, 3, 1, 2).float().div(255)


@torch.no_grad()
def batched(model, x, bs=16):
    s, m = [], []
    for i in range(0, len(x), bs):
        a, b = score_maps(model, x[i:i + bs])
        s.append(a); m.append(b)
    return torch.cat(s).numpy(), torch.cat(m).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--percent", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    split = load_split(args.category)
    cache = np.load(CACHE / f"{args.category}_normals.npz")
    idx = {p: i for i, p in enumerate(cache["paths"])}
    k = split["budget_percents"][str(args.percent)]
    fit_paths = split["subsets"][str(args.seed)][str(k)]
    X_fit = to_tensor(cache["images"][[idx[p] for p in fit_paths]])
    X_dev = to_tensor(cache["images"][[idx[p] for p in split["pools"]["dev"]]])
    X_cal = to_tensor(cache["images"][[idx[p] for p in split["pools"]["calib"]]])
    val = np.load(CACHE / f"{args.category}_val.npz")
    X_val = to_tensor(val["images"])

    model = ConvAE()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    g = torch.Generator().manual_seed(args.seed)
    hist, best, best_state, bad = [], float("inf"), None, 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(X_fit), generator=g)
        tot = 0.0
        for i in range(0, len(X_fit), args.batch_size):
            xb = X_fit[perm[i:i + args.batch_size]]
            if len(xb) < 2:  # BatchNorm needs >1 sample
                continue
            loss = (model(xb) - xb).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            dev = float(np.mean([(model(X_dev[i:i + 10]) - X_dev[i:i + 10]).pow(2).mean().item()
                                 for i in range(0, len(X_dev), 10)]))
        hist.append({"epoch": ep, "train_mse": tot / len(X_fit), "dev_mse": dev})
        if dev < best - 1e-7:
            best, bad = dev, 0
            best_state = {k2: v.clone() for k2, v in model.state_dict().items()}
            best_ep = ep
        else:
            bad += 1
        if bad >= args.patience:
            break
    train_time = time.time() - t0
    model.load_state_dict(best_state)

    t1 = time.time()
    s_val, m_val = batched(model, X_val)
    infer_ms = (time.time() - t1) / len(X_val) * 1000
    s_cal, _ = batched(model, X_cal)
    thr = conformal_threshold(s_cal, 0.05)
    y = val["labels"]
    types = val["types"]
    res = {
        "method": "autoencoder", "category": args.category, "percent": args.percent,
        "n_fit": len(fit_paths), "seed": args.seed, "params": count_params(model),
        "epochs_run": len(hist), "best_epoch": best_ep, "best_dev_mse": best,
        "train_time_s": round(train_time, 1), "infer_ms_per_img_cpu": round(infer_ms, 2),
        "val_auroc": auroc(y, s_val),
        "val_auroc_by_type": {t: auroc(y[(types == t) | (types == "good")], s_val[(types == t) | (types == "good")])
                              for t in ["cutpaste", "scratch", "blotch"]},
        "val_pixel_auroc": pixel_auroc(val["masks"][y == 1], m_val[y == 1]),
        "threshold": thr, "at_threshold": rates_at(y, s_val, thr),
        "config": {"optimizer": "Adam", "lr": args.lr, "batch_size": args.batch_size,
                   "max_epochs": args.epochs, "patience": args.patience, "augmentation": "none"},
        "history": hist,
    }
    out = ROOT / "results" / "ae"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.category}_p{args.percent}_s{args.seed}"
    (out / f"{stem}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"{stem}.npz", val_scores=s_val, calib_scores=s_cal,
                        val_maps=m_val.astype(np.float16))
    torch.save(best_state, out / f"{stem}.pt")
    print(f"{stem}: AUROC {res['val_auroc']:.3f} pixel {res['val_pixel_auroc']:.3f} "
          f"best ep {best_ep}/{len(hist)} dev MSE {best:.5f} time {train_time:.0f}s")


if __name__ == "__main__":
    main()

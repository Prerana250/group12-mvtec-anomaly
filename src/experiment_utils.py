"""Shared pieces for the final experiments (scripts 13-16): loading a category, iterating the frozen
PatchCore configurations, and scoring images with saved autoencoder checkpoints."""
import json
from pathlib import Path

import numpy as np
import torch

from .autoencoder import ConvAE, score_maps
from .config import ROOT
from .data import load_split
from .patchcore_lite import build_bank, score

CACHE = ROOT / "cache"
# (rule, capacity, percent) -- identical to scripts/08_patchcore.py and FREEZE.md
PC_CONFIGS = ([("coreset", 2048, p) for p in (5, 20, 50, 100)]
              + [("random", 2048, p) for p in (20, 100)]
              + [("coreset", 512, 100)])
SEEDS = [0, 1, 2]


def pc_name(rule, cap, pct):
    return f"PC-{'c' if rule == 'coreset' else 'r'}{pct}" + ("-512" if cap == 512 else "")


def load_category(cat):
    split = load_split(cat)
    normals = np.load(CACHE / f"{cat}_normals.npz")
    idx = {p: i for i, p in enumerate(normals["paths"])}
    return split, normals, idx


def fit_patches(D_norm, idx, split, pct, seed):
    k = str(split["budget_percents"][str(pct)])
    paths = split["subsets"][str(seed)][k]
    return D_norm[[idx[p] for p in paths]].reshape(-1, D_norm.shape[-1]).astype(np.float32)


def iter_pc_runs(D_norm, idx, split, device, configs=PC_CONFIGS, seeds=SEEDS):
    """Yields (name, rule, cap, pct, seed, bank). Banks are rebuilt deterministically from the seed."""
    for rule, cap, pct in configs:
        for s in seeds:
            bank = build_bank(fit_patches(D_norm, idx, split, pct, s), cap, rule, s, device)
            yield pc_name(rule, cap, pct), rule, cap, pct, s, bank


def pc_score(bank, desc, device):
    return score(bank, desc, device=device)


def ae_checkpoint(cat, pct, seed, device, ckpt_dir=None):
    p = Path(ckpt_dir or ROOT / "results" / "ae") / f"{cat}_p{pct}_s{seed}.pt"
    if not p.exists():
        raise SystemExit(f"missing {p}: run scripts/07_train_ae.py first (the notebook does)")
    m = ConvAE()
    m.load_state_dict(torch.load(p, map_location="cpu"))
    return m.to(device).eval()


@torch.no_grad()
def ae_score(model, images_uint8, device, bs=16):
    """Default autoencoder score (mean squared error) and maps, as in scripts/07_train_ae.py."""
    s, m = [], []
    for i in range(0, len(images_uint8), bs):
        x = torch.from_numpy(images_uint8[i:i + bs]).permute(0, 3, 1, 2).float().div(255).to(device)
        a, b = score_maps(model, x)
        s.append(a.cpu()); m.append(b.cpu())
    return torch.cat(s).numpy(), torch.cat(m).numpy()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))

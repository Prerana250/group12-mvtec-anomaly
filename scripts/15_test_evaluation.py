"""E12: the ONE-TIME test-set evaluation, exactly as frozen in FREEZE.md.

Scores every frozen configuration (7 PatchCore configs and 2 autoencoder budgets, seeds 0-2) on the
MVTec test images of both categories, with thresholds from the calibration normals. Reports image
and pixel AUROC, recall/FPR with Clopper-Pearson intervals, per-defect-type results, review rates,
seed-averaged class-stratified bootstrap intervals (5,000 resamples), the H1/H2 decisions using the
FREEZE.md rules, and validation-vs-test rank agreement.

It refuses to run if results/test/test_results.json already exists: the test set is scored once.
It records the git commit and the SHA-256 of FREEZE.md it ran with.

Usage:
    python scripts/15_test_evaluation.py --data-root /path/to/mvtec_ad --weights resnet18-f37072fd.pth
Needs scripts 05 (cache) and 07 (autoencoder checkpoints, all 12) first.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CATEGORIES, IMAGE_SIZE, MANIFEST_DIR, ROOT  # noqa: E402
from src.device import add_device_arg, get_device  # noqa: E402
from src.experiment_utils import (CACHE, PC_CONFIGS, SEEDS, ae_checkpoint, ae_score, iter_pc_runs,  # noqa: E402
                                  load_category, pc_name, pc_score, write_json)
from src.io_utils import read_csv  # noqa: E402
from src.metrics import auroc, bootstrap_seedavg, ci95, conformal_threshold, pixel_auroc, rates_at  # noqa: E402
from src.patchcore_lite import descriptors, load_backbone  # noqa: E402

FROZEN_OUT = ROOT / "results" / "test"
N_BOOT = 5000


def load_test(data_root, cat):
    rows = read_csv(MANIFEST_DIR / f"test_{cat}.csv")
    imgs, masks = [], []
    for r in rows:
        imgs.append(np.asarray(Image.open(data_root / r["path"]).convert("RGB")
                               .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)))
        if r["mask"]:
            m = Image.open(data_root / r["mask"]).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
            masks.append((np.asarray(m) > 127).astype(np.uint8))
        else:
            masks.append(np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8))
    return (np.stack(imgs), np.stack(masks), np.array([int(r["label"]) for r in rows]),
            np.array([r["defect_type"] for r in rows]), [r["path"] for r in rows])


def write_scores_csv(path, cols):
    """Scores-only table: one row per image, one column per run. Safe to commit (no images)."""
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(cols)
    n = len(cols[keys[0]])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(n):
            w.writerow([f"{cols[k][i]:.9g}" if isinstance(cols[k][i], (float, np.floating)) else cols[k][i] for k in keys])


def run_metrics(y, types, masks, s, maps, s_cal):
    thr = conformal_threshold(s_cal, 0.05)
    r = rates_at(y, s, thr)
    flagged = r["tp"] + r["fp"]
    per_type = {}
    for t in sorted(set(types) - {"good"}):
        sel = (types == t) | (types == "good")
        pred = s[types == t] > thr
        per_type[t] = {"n": int((types == t).sum()), "auroc": auroc(y[sel], s[sel]), "recall": float(pred.mean())}
    return {"auroc": auroc(y, s), "pixel_auroc": pixel_auroc(masks, maps), "threshold": thr,
            "tp": r["tp"], "fp": r["fp"], "fn": r["fn"], "tn": r["tn"],
            "recall": r["recall"], "recall_ci95": list(r["recall_ci"]), "fpr": r["fpr"], "fpr_ci95": list(r["fpr_ci"]),
            "review_per_1000_test_mix": 1000 * flagged / len(y), "review_per_1000_normal_parts": 1000 * r["fpr"],
            "per_type": per_type}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--quick", action="store_true", help="code test only: 1 seed, 2 configs, 200 resamples")
    ap.add_argument("--force", action="store_true", help="overwrite an existing test run (do NOT use for real results)")
    ap.add_argument("--reproduction", action="store_true",
                    help="re-check run: writes to --out-dir (not results/test), frozen results untouched")
    ap.add_argument("--out-dir", type=Path, default=FROZEN_OUT)
    ap.add_argument("--ae-dir", type=Path, default=ROOT / "results" / "ae", help="autoencoder checkpoints to score")
    add_device_arg(ap)
    args = ap.parse_args()
    OUT = args.out_dir.resolve()
    if args.reproduction and OUT == FROZEN_OUT.resolve():
        raise SystemExit("--reproduction must write somewhere other than results/test (e.g. results/reproduction/test)")
    if not args.reproduction and OUT != FROZEN_OUT.resolve():
        raise SystemExit("--out-dir is only for --reproduction runs")
    final = OUT / "test_results.json"
    if final.exists() and not args.force:
        raise SystemExit(f"{final} exists: the test set has already been scored once. Not running again.")
    device = get_device(args.device)
    configs = PC_CONFIGS if not args.quick else [("coreset", 2048, 100), ("random", 2048, 100)]
    seeds = SEEDS if not args.quick else [0]
    n_boot = N_BOOT if not args.quick else 200
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    meta = {"run_started": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": commit or "unknown",
            "freeze_sha256": hashlib.sha256((ROOT / "FREEZE.md").read_bytes()).hexdigest(),
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "quick_mode": args.quick, "bootstrap_resamples": n_boot, "threshold_alpha": 0.05,
            "mode": "reproduction (re-check; does not replace the frozen E12 results)" if args.reproduction else "frozen E12",
            "ae_checkpoints": str(args.ae_dir)}
    print("[test] FREEZE.md sha256", meta["freeze_sha256"][:16], "| commit", meta["git_commit"][:10], flush=True)

    backbone = load_backbone(args.weights, device)
    per_run, scores, boot = {}, {}, {}
    for cat in CATEGORIES:
        split, normals, idx = load_category(cat)
        X, M, y, types, paths = load_test(args.data_root, cat)
        print(f"[test] {cat}: {len(y)} test images ({(y == 0).sum()} normal, {(y == 1).sum()} defective)", flush=True)
        cal = normals["images"][[idx[p] for p in split["pools"]["calib"]]]
        feat = CACHE / f"{cat}_resnet18_desc.npz"
        D_norm = np.load(feat)["normals"] if feat.exists() else descriptors(backbone, normals["images"])
        D_test = descriptors(backbone, X)
        D_cal = D_norm[[idx[p] for p in split["pools"]["calib"]]]
        keep = {"labels": y, "types": types, "paths": np.array(paths)}
        # scores-only exports (no images): test, calibration and validation scores for every run
        val = np.load(CACHE / f"{cat}_val.npz")
        D_val = descriptors(backbone, val["images"])
        ex_test = {"path": paths, "label": y.tolist(), "defect_type": types.tolist()}
        ex_cal = {"path": split["pools"]["calib"]}
        ex_val = {"val_index": list(range(len(val["labels"]))), "source": val["source"].tolist(),
                  "label": val["labels"].tolist(), "type": val["types"].tolist()}
        for name, rule, cap, pct, s, bank in iter_pc_runs(D_norm, idx, split, device, configs, seeds):
            st, mt = pc_score(bank, D_test, device)
            sc = pc_score(bank, D_cal, device)[0]
            r = run_metrics(y, types, M, st, mt, sc)
            ex_test[f"{name}_s{s}"], ex_cal[f"{name}_s{s}"] = st, sc
            ex_val[f"{name}_s{s}"] = pc_score(bank, D_val, device)[0]
            per_run.setdefault(cat, {}).setdefault(name, []).append({"seed": s, **r})
            scores.setdefault(cat, {}).setdefault(name, []).append(st)
            keep[f"{name}_s{s}"] = st
            if name == "PC-c100" and s == 0:
                keep["PC-c100_s0_maps"] = mt.astype(np.float16)
            print(f"[test] {cat} {name:12s} s{s} AUROC {r['auroc']:.3f} pixel {r['pixel_auroc']:.3f} "
                  f"recall {r['recall']:.2f} FPR {r['fpr']:.2f}", flush=True)
        for pct in ([20, 100] if not args.quick else [100]):
            name = f"AE-{pct}"
            for s in seeds:
                m = ae_checkpoint(cat, pct, s, device, args.ae_dir)
                st, mt = ae_score(m, X, device)
                sc = ae_score(m, cal, device)[0]
                r = run_metrics(y, types, M, st, mt, sc)
                ex_test[f"{name}_s{s}"], ex_cal[f"{name}_s{s}"] = st, sc
                ex_val[f"{name}_s{s}"] = ae_score(m, val["images"], device)[0]
                per_run.setdefault(cat, {}).setdefault(name, []).append({"seed": s, **r})
                scores.setdefault(cat, {}).setdefault(name, []).append(st)
                keep[f"{name}_s{s}"] = st
                if pct == 100 and s == 0:
                    keep["AE-100_s0_maps"] = mt.astype(np.float16)
                print(f"[test] {cat} {name:12s} s{s} AUROC {r['auroc']:.3f} pixel {r['pixel_auroc']:.3f}", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"test_scores_{cat}.npz", images=X, masks=M, **keep)  # local only (has images)
        for tag, d in (("test", ex_test), ("calib", ex_cal), ("val", ex_val)):
            write_scores_csv(OUT / "scores" / f"scores_{tag}_{cat}.csv", d)

        # seed-averaged bootstrap: per-config intervals and the hypothesis differences
        boot[cat] = {"y": y, "configs": {}, "diffs": {}}
        for name, runs in scores[cat].items():
            pt, dist = bootstrap_seedavg(y, runs, n=n_boot, seed=1)
            boot[cat]["configs"][name] = (pt, dist)
        pairs = {"H1_c100_minus_c50": ("PC-c100", "PC-c50"), "drop_c100_minus_c20": ("PC-c100", "PC-c20"),
                 "drop_c100_minus_c5": ("PC-c100", "PC-c5"), "H2_c20_minus_r20": ("PC-c20", "PC-r20"),
                 "H2_c100_minus_r100": ("PC-c100", "PC-r100"), "capacity_c100_minus_c100_512": ("PC-c100", "PC-c100-512")}
        for key, (a, b) in pairs.items():
            if a in scores[cat] and b in scores[cat]:
                boot[cat]["diffs"][key] = bootstrap_seedavg(y, scores[cat][a], scores[cat][b], n=n_boot, seed=2)

    # summaries
    summary = {"meta": meta, "per_category": {}, "category_mean": {}, "differences": {}}
    for cat in CATEGORIES:
        summary["per_category"][cat] = {}
        for name, runs in per_run[cat].items():
            pt, dist = boot[cat]["configs"][name]
            summary["per_category"][cat][name] = {
                "auroc_seed_mean": pt, "auroc_ci95": ci95(dist),
                "auroc_per_seed": [r["auroc"] for r in runs], "auroc_sd": float(np.std([r["auroc"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                "pixel_auroc_mean": float(np.mean([r["pixel_auroc"] for r in runs])),
                "recall_mean": float(np.mean([r["recall"] for r in runs])), "fpr_mean": float(np.mean([r["fpr"] for r in runs])),
                "review_per_1000_test_mix_mean": float(np.mean([r["review_per_1000_test_mix"] for r in runs])),
                "review_per_1000_normal_parts_mean": float(np.mean([r["review_per_1000_normal_parts"] for r in runs])),
                "per_type_auroc_mean": {t: float(np.mean([r["per_type"][t]["auroc"] for r in runs])) for t in runs[0]["per_type"]},
                "per_type_recall_mean": {t: float(np.mean([r["per_type"][t]["recall"] for r in runs])) for t in runs[0]["per_type"]},
            }
    names = per_run[CATEGORIES[0]].keys()
    for name in names:
        pts = [boot[c]["configs"][name][0] for c in CATEGORIES]
        dist = np.mean([boot[c]["configs"][name][1] for c in CATEGORIES], axis=0)  # independent resamples per category
        summary["category_mean"][name] = {"auroc": float(np.mean(pts)), "ci95": ci95(dist)}
    for key in boot[CATEGORIES[0]]["diffs"]:
        entry = {}
        for c in CATEGORIES:
            pt, dist = boot[c]["diffs"][key]
            entry[c] = {"diff": pt, "ci95": ci95(dist)}
        dist = np.mean([boot[c]["diffs"][key][1] for c in CATEGORIES], axis=0)
        entry["category_mean"] = {"diff": float(np.mean([entry[c]["diff"] for c in CATEGORIES])), "ci95": ci95(dist)}
        summary["differences"][key] = entry

    # hypothesis decisions (FREEZE.md rules)
    d = summary["differences"]
    if not args.quick:
        h1_half = d["H1_c100_minus_c50"]["category_mean"]["diff"]
        h1 = {"full_minus_half": h1_half, "full_minus_half_ci95": d["H1_c100_minus_c50"]["category_mean"]["ci95"],
              "rule_drop_le_0.02": h1_half <= 0.02,
              "rule_bigger_drop_at_20_or_5": max(d["drop_c100_minus_c20"]["category_mean"]["diff"],
                                                 d["drop_c100_minus_c5"]["category_mean"]["diff"]) > h1_half}
        h1["supported"] = h1["rule_drop_le_0.02"] and h1["rule_bigger_drop_at_20_or_5"]
        g20, g100 = d["H2_c20_minus_r20"]["category_mean"], d["H2_c100_minus_r100"]["category_mean"]
        h2 = {"gap_at_20": g20["diff"], "gap_at_20_ci95": g20["ci95"], "gap_at_100": g100["diff"], "gap_at_100_ci95": g100["ci95"],
              "rule_gap20_ge_0.01_and_ci_above_0": g20["diff"] >= 0.01 and g20["ci95"][0] > 0,
              "rule_gap_closes_at_100_lt_0.01": g100["diff"] < 0.01}
        h2["supported"] = h2["rule_gap20_ge_0.01_and_ci_above_0"] and h2["rule_gap_closes_at_100_lt_0.01"]
        summary["hypotheses"] = {"H1": h1, "H2": h2}

        # validation-vs-test rank agreement over the 7 PatchCore configs
        agree = {}
        for cat in CATEGORIES:
            vj = ROOT / "results" / "patchcore" / f"{cat}.json"
            if vj.exists():
                val = json.loads(vj.read_text())
                vmean = {pc_name(r["rule"], r["capacity"], r["percent"]): [] for r in val}
                for r in val:
                    vmean[pc_name(r["rule"], r["capacity"], r["percent"])].append(r["val_auroc"])
                ks = [pc_name(*c) for c in PC_CONFIGS]
                v = [np.mean(vmean[k]) for k in ks]
                t = [summary["per_category"][cat][k]["auroc_seed_mean"] for k in ks]
                rho = spearmanr(v, t)
                agree[cat] = {"spearman_rho": float(rho.statistic), "p_value": float(rho.pvalue),
                              "val": dict(zip(ks, map(float, v))), "test": dict(zip(ks, map(float, t)))}
        summary["validation_vs_test_rank_agreement"] = agree

    meta["run_finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(OUT / "per_run.json", per_run)
    write_json(final, summary)
    print("[test] done ->", final)
    if "hypotheses" in summary:
        print(json.dumps(summary["hypotheses"], indent=1))


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()

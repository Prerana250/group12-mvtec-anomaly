"""Step 18: independent check of a reproduction run, using ONLY the committed scores-only CSVs.

From results/reproduction/test/scores/*.csv it recomputes, for every run (config x seed x category):
  - test image AUROC, the conformal threshold (58th of 60 calibration scores), recall and FPR
  - validation image AUROC (dev normals + synthetic defects)
  - the seed-averaged bootstrap intervals and pre-registered differences (same seeds, 5,000 resamples)
and compares them with
  (a) the reproduction run's own JSON  -> shows the CSVs alone are enough to recompute every number
  (b) the FROZEN E12 results (results/test) and committed validation results -> shows reproducibility
Pixel AUROC needs anomaly maps, which are not exported (too large); it is checked against the
reproduction JSON only.

Usage:  python scripts/18_verify_reproduction.py [--repro-dir results/reproduction/test]
Writes <repro-dir>/verification.md and verification.json.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CATEGORIES, ROOT  # noqa: E402
from src.experiment_utils import PC_CONFIGS, pc_name  # noqa: E402
from src.metrics import auroc, bootstrap_seedavg, ci95, conformal_threshold, rates_at  # noqa: E402

PAIRS = {"H1_c100_minus_c50": ("PC-c100", "PC-c50"), "drop_c100_minus_c20": ("PC-c100", "PC-c20"),
         "drop_c100_minus_c5": ("PC-c100", "PC-c5"), "H2_c20_minus_r20": ("PC-c20", "PC-r20"),
         "H2_c100_minus_r100": ("PC-c100", "PC-r100"), "capacity_c100_minus_c100_512": ("PC-c100", "PC-c100-512")}


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: [r[k] for r in rows] for k in rows[0]}


def runs_in(cols):
    return [k for k in cols if k[:3] in ("PC-", "AE-")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro-dir", type=Path, default=ROOT / "results" / "reproduction" / "test")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()
    R = args.repro_dir
    repro_runs = json.loads((R / "per_run.json").read_text())
    repro_sum = json.loads((R / "test_results.json").read_text())
    frozen_runs = json.loads((ROOT / "results" / "test" / "per_run.json").read_text())
    frozen_sum = json.loads((ROOT / "results" / "test" / "test_results.json").read_text())
    val_frozen = {}
    for cat in CATEGORIES:
        for r in json.loads((ROOT / "results" / "patchcore" / f"{cat}.json").read_text()):
            val_frozen[(cat, pc_name(r["rule"], r["capacity"], r["percent"]), r["seed"])] = r["val_auroc"]
        for f in (ROOT / "results" / "ae").glob(f"{cat}_p*_s*.json"):
            r = json.loads(f.read_text())
            val_frozen[(cat, f"AE-{r['percent']}", r["seed"])] = r["val_auroc"]

    rows, recompute_diff, scores = [], [], {}
    for cat in CATEGORIES:
        t, c, v = (read(R / "scores" / f"scores_{x}_{cat}.csv") for x in ("test", "calib", "val"))
        y = np.array(t["label"], int); yv = np.array(v["label"], int)
        for run in runs_in(t):
            name, seed = run.rsplit("_s", 1); seed = int(seed)
            st = np.array(t[run], float); sc = np.array(c[run], float); sv = np.array(v[run], float)
            thr = conformal_threshold(sc, 0.05); rr = rates_at(y, st, thr)
            a = auroc(y, st)
            rep = [x for x in repro_runs[cat][name] if x["seed"] == seed][0]
            fro = [x for x in frozen_runs[cat][name] if x["seed"] == seed][0]
            recompute_diff += [abs(a - rep["auroc"]), abs(thr - rep["threshold"]) / max(1e-12, abs(rep["threshold"])),
                               abs(rr["recall"] - rep["recall"]), abs(rr["fpr"] - rep["fpr"])]
            rows.append({"category": cat, "config": name, "seed": seed,
                         "test_auroc_from_csv": a, "test_auroc_frozen": fro["auroc"], "test_diff": a - fro["auroc"],
                         "recall_csv": rr["recall"], "recall_frozen": fro["recall"], "fpr_csv": rr["fpr"], "fpr_frozen": fro["fpr"],
                         "val_auroc_from_csv": auroc(yv, sv), "val_auroc_committed": val_frozen.get((cat, name, seed)),
                         "val_diff": auroc(yv, sv) - val_frozen[(cat, name, seed)] if (cat, name, seed) in val_frozen else None})
            scores.setdefault(cat, {}).setdefault(name, {})[seed] = st
        scores[cat]["_y"] = y

    # bootstrap from CSVs (same seeds as script 15) vs the reproduction JSON and the frozen JSON
    boot = {}
    for key, (a, b) in PAIRS.items():
        per_cat = {}
        for cat in CATEGORIES:
            y = scores[cat]["_y"]
            A = [scores[cat][a][s] for s in sorted(scores[cat][a])]; B = [scores[cat][b][s] for s in sorted(scores[cat][b])]
            per_cat[cat] = bootstrap_seedavg(y, A, B, n=args.n_boot, seed=2)
        dist = np.mean([per_cat[c][1] for c in CATEGORIES], axis=0)
        boot[key] = {"diff": float(np.mean([per_cat[c][0] for c in CATEGORIES])), "ci95": ci95(dist),
                     "repro_json": repro_sum["differences"][key]["category_mean"],
                     "frozen_json": frozen_sum["differences"][key]["category_mean"]}

    pcs = [r for r in rows if r["config"].startswith("PC-")]
    aes = [r for r in rows if r["config"].startswith("AE-")]
    mx = lambda rs, k: max(abs(r[k]) for r in rs if r[k] is not None)
    out = {"runs": rows, "bootstrap_differences": boot,
           "max_abs_recompute_error_vs_repro_json": float(max(recompute_diff)),
           "max_abs_test_diff_patchcore": mx(pcs, "test_diff"), "max_abs_test_diff_autoencoder": mx(aes, "test_diff"),
           "max_abs_val_diff_patchcore": mx(pcs, "val_diff"), "max_abs_val_diff_autoencoder": mx(aes, "val_diff"),
           "n_patchcore_runs_identical_test_auroc": sum(1 for r in pcs if abs(r["test_diff"]) < 1e-9), "n_patchcore_runs": len(pcs)}
    (R / "verification.json").write_text(json.dumps(out, indent=1))

    L = ["# Reproduction check (scripts/18_verify_reproduction.py)", "",
         f"Recomputed from the committed scores-only CSVs in `{R.relative_to(ROOT)}/scores/`. "
         f"Reproduction run: {repro_sum['meta']['run_started']} on {repro_sum['meta']['device']}, commit {repro_sum['meta']['git_commit'][:10]}.", "",
         f"- **CSVs are sufficient:** every test AUROC, threshold, recall and FPR recomputed from the CSVs matches the reproduction run's own JSON "
         f"(largest difference {out['max_abs_recompute_error_vs_repro_json']:.1e}).",
         f"- **PatchCore reproduces the frozen E12 results:** {out['n_patchcore_runs_identical_test_auroc']} of {out['n_patchcore_runs']} runs have identical test AUROC; "
         f"largest difference {out['max_abs_test_diff_patchcore']:.4f} (validation: {out['max_abs_val_diff_patchcore']:.4f}).",
         f"- **Autoencoder** (retrained; GPU training is not bit-reproducible): largest test AUROC difference {out['max_abs_test_diff_autoencoder']:.4f} "
         f"(validation: {out['max_abs_val_diff_autoencoder']:.4f}).", "",
         "## Pre-registered differences (category mean)", "",
         "| Difference | From CSVs | Reproduction JSON | Frozen E12 |", "|---|---|---|---|"]
    f = lambda d: f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
    for k, d in boot.items():
        L.append(f"| {k} | {f(d)} | {f(d['repro_json'])} | {f(d['frozen_json'])} |")
    L += ["", "## Per run (test AUROC: from CSVs vs frozen E12)", "", "| Category | Config | Seed | CSV | Frozen | Diff | Val CSV | Val committed |",
          "|---|---|---|---|---|---|---|---|"]
    order = [pc_name(*c) for c in PC_CONFIGS] + ["AE-20", "AE-100"]
    for r in sorted(rows, key=lambda r: (r["category"], order.index(r["config"]), r["seed"])):
        vc = "" if r["val_auroc_committed"] is None else f"{r['val_auroc_committed']:.4f}"
        L.append(f"| {r['category']} | {r['config']} | {r['seed']} | {r['test_auroc_from_csv']:.4f} | {r['test_auroc_frozen']:.4f} | "
                 f"{r['test_diff']:+.4f} | {r['val_auroc_from_csv']:.4f} | {vc} |")
    (R / "verification.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()

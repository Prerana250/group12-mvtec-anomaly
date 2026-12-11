"""Step 9: build every table and figure for the progress report from results/.

All numbers are VALIDATION numbers (dev normals + synthetic defects). The test split is untouched.
Outputs go to report_figures/: PNG figures and CSV/MD tables, plus summary.json with every
number quoted in the fact sheet.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT  # noqa: E402
from src.metrics import bootstrap_auroc, paired_bootstrap  # noqa: E402

R = ROOT / "results"
OUT = ROOT / "report_figures"
OUT.mkdir(exist_ok=True)
CATS = ["cable", "metal_nut"]
NICE = {"cable": "Cable", "metal_nut": "Metal nut"}
TYPES = ["cutpaste", "scratch", "blotch"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C_CORE, C_RAND, C_AE, C_CAP = "#2b6cb0", "#dd6b20", "#718096", "#38a169"


def ms(vals):
    v = np.array(vals, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def load():
    ae = defaultdict(list)
    for f in sorted((R / "ae").glob("*.json")):
        r = json.loads(f.read_text())
        ae[(r["category"], r["percent"])].append(r)
    pc = {c: json.loads((R / "patchcore" / f"{c}.json").read_text()) for c in CATS
          if (R / "patchcore" / f"{c}.json").exists()}
    return ae, pc


def results_table(ae, pc, summary):
    rows = []
    for cat in CATS:
        for pct in (20, 100):
            runs = ae.get((cat, pct), [])
            if not runs:
                continue
            a, sa = ms([r["val_auroc"] for r in runs]); p, sp = ms([r["val_pixel_auroc"] for r in runs])
            rec, _ = ms([r["at_threshold"]["recall"] for r in runs]); fpr, _ = ms([r["at_threshold"]["fpr"] for r in runs])
            rows.append([NICE[cat], f"Autoencoder, {pct}% ({runs[0]['n_fit']} imgs)", f"{a:.3f} ± {sa:.3f}",
                         f"{p:.3f} ± {sp:.3f}", f"{rec:.2f} / {fpr:.2f}", len(runs),
                         f"{runs[0]['params']/1e6:.2f}M", f"{np.mean([r['train_time_s'] for r in runs])/60:.1f} min",
                         f"{np.mean([r['infer_ms_per_img_cpu'] for r in runs]):.0f} ms"])
        for (rule, cap, pct) in [("coreset", 2048, 5), ("coreset", 2048, 20), ("random", 2048, 20),
                                 ("coreset", 2048, 50), ("coreset", 2048, 100), ("random", 2048, 100),
                                 ("coreset", 512, 100)]:
            runs = [r for r in pc.get(cat, []) if (r["rule"], r["capacity"], r["percent"]) == (rule, cap, pct)]
            if not runs:
                continue
            a, sa = ms([r["val_auroc"] for r in runs]); p, sp = ms([r["val_pixel_auroc"] for r in runs])
            rec, _ = ms([r["at_threshold"]["recall"] for r in runs]); fpr, _ = ms([r["at_threshold"]["fpr"] for r in runs])
            inf = np.mean([r["infer_ms_per_img_cpu_excl_features"] + r["feature_ms_per_img_cpu"] for r in runs])
            rows.append([NICE[cat], f"PatchCore {rule} {cap}, {pct}% ({runs[0]['n_fit']} imgs)",
                         f"{a:.3f} ± {sa:.3f}", f"{p:.3f} ± {sp:.3f}", f"{rec:.2f} / {fpr:.2f}", len(runs),
                         "0 (frozen 11.7M)", f"{np.mean([r['bank_build_s'] for r in runs]):.0f} s bank",
                         f"{inf:.0f} ms"])
    devs = sorted({r.get("device", "cpu") for runs in ae.values() for r in runs}
                  | {r.get("device", "cpu") for runs in pc.values() for r in runs})
    hdr = ["Category", "Method / configuration", "Image AUROC (mean ± sd)", "Pixel AUROC",
           "Recall / FPR at thr.", "Seeds", "Trainable params", "Train / fit time",
           f"Inference / img ({', '.join(devs)})"]
    md = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n"
    md += "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows) + "\n"
    (OUT / "table1_results.md").write_text(md)
    import csv
    with open(OUT / "table1_results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    summary["table1_rows"] = rows


def curves(ae):
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=False)
    for ax, cat in zip(axes, CATS):
        for pct, ls in ((100, "-"), (20, "--")):
            runs = sorted(ae.get((cat, pct), []), key=lambda r: r["seed"])
            if not runs:
                continue
            r = runs[0]
            e = [h["epoch"] for h in r["history"]]
            ax.plot(e, [h["train_mse"] for h in r["history"]], ls, color=C_CORE, lw=1.2, label=f"train, {pct}%")
            ax.plot(e, [h["dev_mse"] for h in r["history"]], ls, color=C_RAND, lw=1.2, label=f"dev (val), {pct}%")
            ax.axvline(r["best_epoch"], color=C_RAND, ls=ls, lw=0.6, alpha=0.6)
        ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE")
        ax.set_title(f"{NICE[cat]} autoencoder (seed 0)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig2_ae_curves.png", dpi=200); plt.close(fig)


def budget_plot(ae, pc, summary):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, cat in zip(axes, CATS):
        runs = pc.get(cat, [])
        for rule, col, mk in (("coreset", C_CORE, "o"), ("random", C_RAND, "s")):
            pts = defaultdict(list)
            for r in runs:
                if r["rule"] == rule and r["capacity"] == 2048:
                    pts[r["n_fit"]].append(r["val_auroc"])
            if pts:
                xs = sorted(pts)
                m = [np.mean(pts[x]) for x in xs]; s = [np.std(pts[x], ddof=1) for x in xs]
                ax.errorbar(xs, m, yerr=s, color=col, marker=mk, ms=4, capsize=2, lw=1.2,
                            label=f"PatchCore, {rule} bank (2,048)")
                for x in xs:
                    ax.scatter([x] * len(pts[x]), pts[x], color=col, s=6, alpha=0.4)
        cap = [r for r in runs if r["capacity"] == 512]
        if cap:
            ax.errorbar([cap[0]["n_fit"] * 1.06], [np.mean([r["val_auroc"] for r in cap])],
                        yerr=[np.std([r["val_auroc"] for r in cap], ddof=1)], color=C_CAP, marker="^",
                        ms=5, capsize=2, ls="", label="PatchCore, coreset bank (512)")
        pts = {r[0]["n_fit"]: [x["val_auroc"] for x in r] for (c, p), r in ae.items() if c == cat}
        if pts:
            xs = sorted(pts)
            ax.errorbar(xs, [np.mean(pts[x]) for x in xs], yerr=[np.std(pts[x], ddof=1) for x in xs],
                        color=C_AE, marker="D", ms=4, capsize=2, lw=1.2, label="Autoencoder")
        ax.set_xscale("log"); ax.set_xticks([7, 28, 72, 144]); ax.set_xticklabels(["5%\n7", "20%\n28-29", "50%\n70-72", "100%\n140-144"])
        ax.set_xlabel("normal images in fitting pool"); ax.set_title(NICE[cat]); ax.set_ylim(0.45, 1.0)
        ax.grid(axis="y", lw=0.3)
    axes[0].set_ylabel("validation image AUROC\n(synthetic defects)")
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig3_budget_sweep.png", dpi=200); plt.close(fig)


def paired_tests(pc, summary):
    out = {}
    for cat in CATS:
        if cat not in pc:
            continue
        z = np.load(R / "patchcore" / f"{cat}.npz")
        y = np.load(ROOT / "cache" / f"{cat}_val.npz")["labels"]
        for pct in (20, 100):
            per_seed = []
            for s in range(3):
                a = z[f"coreset_c2048_p{pct}_s{s}_val"]; b = z[f"random_c2048_p{pct}_s{s}_val"]
                per_seed.append(paired_bootstrap(y, a, b, n=2000, seed=s))
            out[f"{cat}_p{pct}_coreset_minus_random"] = {
                "per_seed_diff": [round(d, 4) for d, _ in per_seed],
                "per_seed_ci95": [[round(c[0], 4), round(c[1], 4)] for _, c in per_seed],
                "mean_diff": round(float(np.mean([d for d, _ in per_seed])), 4)}
        for pct in (50,):
            per_seed = []
            for s in range(3):
                a = z[f"coreset_c2048_p100_s{s}_val"]; b = z[f"coreset_c2048_p{pct}_s{s}_val"]
                per_seed.append(paired_bootstrap(y, a, b, n=2000, seed=s))
            out[f"{cat}_full_minus_half"] = {"per_seed_diff": [round(d, 4) for d, _ in per_seed],
                                             "per_seed_ci95": [[round(c[0], 4), round(c[1], 4)] for _, c in per_seed]}
        a = z["coreset_c2048_p100_s0_val"]
        out[f"{cat}_p100_s0_auroc_ci95"] = [round(v, 4) for v in bootstrap_auroc(y, a, n=2000)]
    summary["paired_bootstrap"] = out


def per_type_and_confusion(ae, pc, summary):
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), gridspec_kw={"width_ratios": [1.2, 1.2, 0.9, 0.9]})
    xs = np.arange(len(TYPES)); w = 0.26
    bars = []
    for ax, cat in zip(axes[:2], CATS):
        groups = [([r for r in pc.get(cat, []) if (r["rule"], r["capacity"], r["percent"]) == ("coreset", 2048, 100)], C_CORE, "PatchCore coreset"),
                  ([r for r in pc.get(cat, []) if (r["rule"], r["capacity"], r["percent"]) == ("random", 2048, 100)], C_RAND, "PatchCore random"),
                  (ae.get((cat, 100), []) or ae.get((cat, 20), []), C_AE, "Autoencoder")]
        for j, (runs, col, lab) in enumerate(groups):
            if not runs:
                continue
            pct = runs[0]["percent"]
            m = [np.mean([r["val_auroc_by_type"][t] for r in runs]) for t in TYPES]
            sd = [np.std([r["val_auroc_by_type"][t] for r in runs], ddof=1) for t in TYPES]
            ax.bar(xs + (j - 1) * w, m, w, yerr=sd, color=col, capsize=2, label=f"{lab} ({pct}%)", error_kw={"lw": 0.8})
            bars.append({"category": cat, "method": lab, "percent": pct, "by_type": dict(zip(TYPES, [round(v, 3) for v in m]))})
        ax.set_xticks(xs); ax.set_xticklabels(TYPES); ax.set_ylim(0.4, 1.02); ax.grid(axis="y", lw=0.3)
        ax.set_title(f"{NICE[cat]}: AUROC by synthetic defect type", fontsize=8.5)
    axes[0].set_ylabel("AUROC vs dev normals\n(mean ± sd, 3 seeds)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.04, -0.02))
    summary["per_type"] = bars
    cms = {}
    for ax, cat in zip(axes[2:], CATS):
        runs = [r for r in pc.get(cat, []) if (r["rule"], r["capacity"], r["percent"]) == ("coreset", 2048, 100)]
        if not runs:
            continue
        t = np.sum([[[r["at_threshold"]["tn"], r["at_threshold"]["fp"]], [r["at_threshold"]["fn"], r["at_threshold"]["tp"]]] for r in runs], 0)
        ax.imshow(t, cmap="Blues")
        for (i, j), v in np.ndenumerate(t):
            ax.text(j, i, int(v), ha="center", va="center", color="white" if v > t.max() / 2 else "black", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pass", "review"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["normal", "defect"])
        ax.set_title(f"{NICE[cat]}: PatchCore coreset 100%\ncalibrated threshold, 3 seeds pooled", fontsize=7.5)
        ax.spines[:].set_visible(True)
        cms[cat] = t.tolist()
    summary["confusion_pooled_3seeds_patchcore100"] = cms
    fig.tight_layout(rect=[0, 0.07, 1, 1]); fig.savefig(OUT / "fig4_per_type_confusion.png", dpi=200); plt.close(fig)


def score_hist(pc, summary):
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
    for ax, cat in zip(axes, CATS):
        if cat not in pc:
            continue
        z = np.load(R / "patchcore" / f"{cat}.npz")
        v = np.load(ROOT / "cache" / f"{cat}_val.npz")
        s = z["coreset_c2048_p100_s0_val"]; c = z["coreset_c2048_p100_s0_cal"]
        thr = [r for r in pc[cat] if (r["rule"], r["capacity"], r["percent"], r["seed"]) == ("coreset", 2048, 100, 0)][0]["threshold"]
        bins = np.linspace(min(s.min(), c.min()), max(s.max(), c.max()), 30)
        ax.hist(c, bins, alpha=0.5, color="#a0aec0", label="calibration normals (60)")
        ax.hist(s[v["labels"] == 0], bins, alpha=0.8, color=C_CORE, label="dev normals (20)")
        for t, col in zip(TYPES, ["#dd6b20", "#e53e3e", "#805ad5"]):
            ax.hist(s[v["types"] == t], bins, histtype="step", lw=1.3, color=col, label=t)
        ax.axvline(thr, color="k", ls="--", lw=1); ax.text(thr, ax.get_ylim()[1] * 0.92, " threshold", fontsize=7)
        ax.set_title(f"{NICE[cat]}: PatchCore 100%, seed 0"); ax.set_xlabel("image score (max patch distance)")
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig5_score_histograms.png", dpi=200); plt.close(fig)


def examples(pc, summary):
    """6+ annotated examples per category: best/worst ranked defects and normals."""
    picks_all = {}
    fig, axes = plt.subplots(4, 6, figsize=(12, 8.6))
    for ci, cat in enumerate(CATS):
        if cat not in pc:
            continue
        z = np.load(R / "patchcore" / f"{cat}.npz")
        v = np.load(ROOT / "cache" / f"{cat}_val.npz")
        r0 = [r for r in pc[cat] if (r["rule"], r["capacity"], r["percent"], r["seed"]) == ("coreset", 2048, 100, 0)][0]
        s = z["coreset_c2048_p100_s0_val"]; maps = z["coreset_c2048_p100_s0_maps"].astype(np.float32)
        thr = r0["threshold"]; y = v["labels"]; types = v["types"]
        defect_idx = np.where(y == 1)[0]; normal_idx = np.where(y == 0)[0]
        hard_def = defect_idx[np.argsort(s[defect_idx])][:3]        # lowest-scoring defects (likely misses)
        easy_def = defect_idx[np.argsort(-s[defect_idx])][:1]       # highest-scoring defect
        hi_norm = normal_idx[np.argsort(-s[normal_idx])][:1]        # most suspicious normal
        lo_norm = normal_idx[np.argsort(s[normal_idx])][:1]         # most typical normal
        picks = list(easy_def) + list(hard_def) + list(hi_norm) + list(lo_norm)
        vmax = np.percentile(maps, 99.5)
        for k, i in enumerate(picks):
            ax_img = axes[ci * 2, k]; ax_map = axes[ci * 2 + 1, k]
            ax_img.imshow(v["images"][i]); ax_img.axis("off")
            if y[i] == 1:
                ax_img.contour(v["masks"][i], levels=[0.5], colors="lime", linewidths=0.8)
            pred = "review" if s[i] > thr else "pass"
            ok = (pred == "review") == (y[i] == 1)
            outcome = ("TP" if y[i] else "FP") if pred == "review" else ("FN" if y[i] else "TN")
            ax_img.set_title(f"{NICE[cat]} | true: {types[i]}\nscore {s[i]:.2f} (thr {thr:.2f}) -> {pred} [{outcome}]",
                             fontsize=6.8, color="black" if ok else "#c53030")
            ax_map.imshow(v["images"][i]); ax_map.imshow(maps[i], cmap="jet", alpha=0.5, vmin=0, vmax=vmax)
            ax_map.axis("off")
            picks_all.setdefault(cat, []).append({"index": int(i), "type": str(types[i]), "source": str(v["source"][i]),
                                                  "score": round(float(s[i]), 3), "threshold": round(thr, 3),
                                                  "outcome": outcome})
    fig.suptitle("Figure 6. Validation examples, PatchCore (coreset 2,048, 100% pool, seed 0). Top row: image, green = "
                 "synthetic-defect mask; bottom row: anomaly map. Red title = wrong decision.", fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(OUT / "fig6_examples.png", dpi=170); plt.close(fig)
    summary["examples"] = picks_all


def sample_inputs():
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.3))
    for r, cat in enumerate(CATS):
        v = np.load(ROOT / "cache" / f"{cat}_val.npz")
        for c, t in enumerate(["good"] + TYPES):
            i = int(np.where(v["types"] == t)[0][0])
            axes[r, c].imshow(v["images"][i]); axes[r, c].axis("off")
            if t != "good":
                axes[r, c].contour(v["masks"][i], levels=[0.5], colors="lime", linewidths=0.8)
            axes[r, c].set_title(f"{NICE[cat]}: label {int(v['labels'][i])} ({t})", fontsize=7.5)
    fig.suptitle("Validation inputs at 256x256 with labels; green outline = synthetic-defect mask", fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "figA_sample_inputs.png", dpi=170); plt.close(fig)


def main():
    ae, pc = load()
    summary = {}
    results_table(ae, pc, summary)
    curves(ae)
    budget_plot(ae, pc, summary)
    if len(pc) == 2:
        paired_tests(pc, summary)
        per_type_and_confusion(ae, pc, summary)
        score_hist(pc, summary)
        examples(pc, summary)
    sample_inputs()
    summary["ae_runs"] = {f"{c}_p{p}": [{k: r[k] for k in ("seed", "val_auroc", "val_pixel_auroc", "best_epoch", "epochs_run", "best_dev_mse", "train_time_s")} | {"recall": r["at_threshold"]["recall"], "fpr": r["at_threshold"]["fpr"]} for r in runs] for (c, p), runs in ae.items()}
    summary["patchcore_runs"] = {c: [{k: r[k] for k in ("rule", "capacity", "percent", "n_fit", "seed", "val_auroc", "val_pixel_auroc", "bank_build_s", "feature_ms_per_img_cpu", "infer_ms_per_img_cpu_excl_features")} | {"recall": r["at_threshold"]["recall"], "fpr": r["at_threshold"]["fpr"], "by_type": r["val_auroc_by_type"]} for r in runs] for c, runs in pc.items()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()

"""Figures and tables for the final report from E9, E11 and E12 results.
Each part runs only if its result file exists. Output: report_figures/final/.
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

R, OUT = ROOT / "results", ROOT / "report_figures" / "final"
OUT.mkdir(parents=True, exist_ok=True)
CATS, NICE = ["cable", "metal_nut"], {"cable": "Cable", "metal_nut": "Metal nut"}
N_FIT = {"cable": {5: 7, 20: 29, 50: 72, 100: 144}, "metal_nut": {5: 7, 20: 28, 50: 70, 100: 140}}
ORDER = ["PC-c5", "PC-c20", "PC-c50", "PC-c100", "PC-r20", "PC-r100", "PC-c100-512", "AE-20", "AE-100"]
C = {"coreset": "#2b6cb0", "random": "#dd6b20", "ae": "#718096", "cap": "#38a169"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def test_outputs():
    f = R / "test" / "test_results.json"
    if not f.exists():
        print("no test results yet"); return
    S = json.loads(f.read_text())
    pc, cm = S["per_category"], S["category_mean"]
    # ---- table
    lines = [f"# Test-set results (E12), scored once on {S['meta']['run_started']} ({S['meta']['device']})",
             f"Git commit {S['meta']['git_commit'][:10]}, FREEZE.md sha256 {S['meta']['freeze_sha256'][:16]}. "
             f"Image AUROC = mean of 3 seeds [95% seed-averaged bootstrap CI, {S['meta']['bootstrap_resamples']} resamples].", "",
             "| Config | Cable AUROC | Metal nut AUROC | Mean AUROC | Pixel AUROC (cable / nut) | Recall / FPR cable | Recall / FPR nut | Reviews per 1,000 normal parts (cable / nut) |",
             "|---|---|---|---|---|---|---|---|"]
    for k in [k for k in ORDER if k in cm]:
        a, b = pc["cable"][k], pc["metal_nut"][k]
        f3 = lambda x: f"{x['auroc_seed_mean']:.3f} ± {x['auroc_sd']:.3f} [{x['auroc_ci95'][0]:.3f}, {x['auroc_ci95'][1]:.3f}]"
        lines.append(f"| {k} | {f3(a)} | {f3(b)} | {cm[k]['auroc']:.3f} [{cm[k]['ci95'][0]:.3f}, {cm[k]['ci95'][1]:.3f}] | "
                     f"{a['pixel_auroc_mean']:.3f} / {b['pixel_auroc_mean']:.3f} | {a['recall_mean']:.2f} / {a['fpr_mean']:.2f} | "
                     f"{b['recall_mean']:.2f} / {b['fpr_mean']:.2f} | {a['review_per_1000_normal_parts_mean']:.0f} / {b['review_per_1000_normal_parts_mean']:.0f} |")
    lines += ["", "## Pre-registered differences (seed-averaged, paired, 95% CI)", "",
              "| Difference | Cable | Metal nut | Category mean |", "|---|---|---|---|"]
    for key, e in S["differences"].items():
        g = lambda x: f"{x['diff']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
        lines.append(f"| {key} | {g(e['cable'])} | {g(e['metal_nut'])} | {g(e['category_mean'])} |")
    if "hypotheses" in S:
        h1, h2 = S["hypotheses"]["H1"], S["hypotheses"]["H2"]
        lines += ["", "## Hypothesis decisions (FREEZE.md rules)", "",
                  f"- **H1: {'supported' if h1['supported'] else 'NOT supported'}.** Full − half = {h1['full_minus_half']:+.3f} "
                  f"(95% CI {h1['full_minus_half_ci95'][0]:+.3f} to {h1['full_minus_half_ci95'][1]:+.3f}); rule ≤ 0.02: {h1['rule_drop_le_0.02']}; "
                  f"bigger drop at 20% or 5%: {h1['rule_bigger_drop_at_20_or_5']}.",
                  f"- **H2: {'supported' if h2['supported'] else 'NOT supported'}.** Coreset − random at 20% = {h2['gap_at_20']:+.3f} "
                  f"(CI {h2['gap_at_20_ci95'][0]:+.3f} to {h2['gap_at_20_ci95'][1]:+.3f}), rule met: {h2['rule_gap20_ge_0.01_and_ci_above_0']}; "
                  f"at 100% = {h2['gap_at_100']:+.3f} (CI {h2['gap_at_100_ci95'][0]:+.3f} to {h2['gap_at_100_ci95'][1]:+.3f}), closes (< 0.01): {h2['rule_gap_closes_at_100_lt_0.01']}."]
    if S.get("validation_vs_test_rank_agreement"):
        lines += ["", "## Validation vs test rank agreement (7 PatchCore configs)", ""]
        for c, a in S["validation_vs_test_rank_agreement"].items():
            lines.append(f"- {NICE[c]}: Spearman ρ = {a['spearman_rho']:.2f} (p = {a['p_value']:.3f})")
    lines += ["", "## Per-defect-type AUROC (mean of 3 seeds)", ""]
    for c in CATS:
        types = list(pc[c]["PC-c100"]["per_type_auroc_mean"]) if "PC-c100" in pc[c] else []
        ks = [k for k in ORDER if k in pc[c]]
        lines += [f"**{NICE[c]}**", "", "| Type | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks)]
        for t in types:
            lines.append(f"| {t} | " + " | ".join(f"{pc[c][k]['per_type_auroc_mean'][t]:.3f}" for k in ks) + " |")
        lines.append("")
    (OUT / "test_results_table.md").write_text("\n".join(lines) + "\n")

    # ---- budget curve on test
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, c in zip(axes, CATS):
        for rule, col, mk, keys in (("coreset", C["coreset"], "o", ["PC-c5", "PC-c20", "PC-c50", "PC-c100"]),
                                    ("random", C["random"], "s", ["PC-r20", "PC-r100"]), ("ae", C["ae"], "D", ["AE-20", "AE-100"])):
            ks = [k for k in keys if k in pc[c]]
            if not ks:
                continue
            xs = [N_FIT[c][int(k.split("-")[1].lstrip("cr"))] for k in ks]
            m = [pc[c][k]["auroc_seed_mean"] for k in ks]
            lo = [m[i] - pc[c][k]["auroc_ci95"][0] for i, k in enumerate(ks)]
            hi = [pc[c][k]["auroc_ci95"][1] - m[i] for i, k in enumerate(ks)]
            ax.errorbar(xs, m, yerr=[lo, hi], color=col, marker=mk, ms=4, capsize=2, lw=1.2,
                        label={"coreset": "PatchCore coreset (2,048)", "random": "PatchCore random (2,048)", "ae": "Autoencoder"}[rule])
        if "PC-c100-512" in pc[c]:
            k = pc[c]["PC-c100-512"]
            ax.errorbar([N_FIT[c][100] * 1.07], [k["auroc_seed_mean"]], yerr=[[k["auroc_seed_mean"] - k["auroc_ci95"][0]], [k["auroc_ci95"][1] - k["auroc_seed_mean"]]],
                        color=C["cap"], marker="^", ms=5, capsize=2, ls="", label="PatchCore coreset (512)")
        ax.set_xscale("log"); ax.set_xticks(list(N_FIT[c].values())); ax.set_xticklabels([f"{p}%\n{n}" for p, n in N_FIT[c].items()])
        ax.set_title(NICE[c]); ax.set_xlabel("normal images in fitting pool"); ax.grid(axis="y", lw=0.3)
    axes[0].set_ylabel("TEST image AUROC\n(mean of 3 seeds, 95% CI)"); axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig_test_budget_sweep.png", dpi=200); plt.close(fig)

    # ---- per-type heatmap
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [8, 4]})
    for ax, c in zip(axes, CATS):
        ks = [k for k in ["PC-c100", "PC-c20", "PC-r100", "PC-c100-512", "AE-100"] if k in pc[c]]
        types = list(pc[c][ks[0]]["per_type_auroc_mean"])
        A = np.array([[pc[c][k]["per_type_auroc_mean"][t] for t in types] for k in ks])
        im = ax.imshow(A, cmap="RdYlGn", vmin=0.3, vmax=1.0, aspect="auto")
        for (i, j), v in np.ndenumerate(A):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(types))); ax.set_xticklabels(types, rotation=35, ha="right", fontsize=7)
        ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=7); ax.set_title(f"{NICE[c]}: test AUROC by real defect type", fontsize=8.5)
    fig.subplots_adjust(wspace=0.45); fig.colorbar(im, ax=axes, fraction=0.02); fig.savefig(OUT / "fig_test_per_type.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---- validation vs test
    agree = S.get("validation_vs_test_rank_agreement", {})
    if agree:
        fig, axes = plt.subplots(1, 2, figsize=(7, 3))
        for ax, c in zip(axes, CATS):
            a = agree[c]; ks = list(a["val"])
            ax.scatter([a["val"][k] for k in ks], [a["test"][k] for k in ks], color=C["coreset"])
            for k in ks:
                ax.annotate(k, (a["val"][k], a["test"][k]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
            ax.set_xlabel("validation AUROC (synthetic)"); ax.set_title(f"{NICE[c]}: Spearman ρ = {a['spearman_rho']:.2f}", fontsize=8.5)
        axes[0].set_ylabel("test AUROC (real defects)")
        fig.tight_layout(); fig.savefig(OUT / "fig_val_vs_test.png", dpi=200); plt.close(fig)

    # ---- annotated test examples (PC-c100, seed 0)
    fig, axes = plt.subplots(4, 6, figsize=(12, 8.6))
    per_run = json.loads((R / "test" / "per_run.json").read_text())
    for ci, c in enumerate(CATS):
        z = np.load(R / "test" / f"test_scores_{c}.npz")
        if "PC-c100_s0_maps" not in z:
            continue
        s, maps, y, types = z["PC-c100_s0"], z["PC-c100_s0_maps"].astype(np.float32), z["labels"], z["types"]
        thr = [r for r in per_run[c]["PC-c100"] if r["seed"] == 0][0]["threshold"]
        di, ni = np.where(y == 1)[0], np.where(y == 0)[0]
        picks = list(di[np.argsort(-s[di])][:1]) + list(di[np.argsort(s[di])][:3]) + list(ni[np.argsort(-s[ni])][:1]) + list(ni[np.argsort(s[ni])][:1])
        vmax = np.percentile(maps, 99.5)
        for k, i in enumerate(picks):
            a, b = axes[ci * 2, k], axes[ci * 2 + 1, k]
            a.imshow(z["images"][i]); a.axis("off"); b.imshow(z["images"][i]); b.imshow(maps[i], cmap="jet", alpha=0.5, vmin=0, vmax=vmax); b.axis("off")
            if y[i]:
                a.contour(z["masks"][i], levels=[0.5], colors="lime", linewidths=0.8)
            pred = s[i] > thr; ok = pred == bool(y[i])
            out = ("TP" if y[i] else "FP") if pred else ("FN" if y[i] else "TN")
            a.set_title(f"{NICE[c]} | true: {types[i]}\nscore {s[i]:.2f} (thr {thr:.2f}) [{out}]", fontsize=6.8, color="black" if ok else "#c53030")
    fig.suptitle("Test examples, PatchCore coreset 2,048, 100% pool, seed 0. Green = ground-truth mask; bottom rows: anomaly map; red title = wrong decision.", fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(OUT / "fig_test_examples.png", dpi=160); plt.close(fig)


def e9_outputs():
    f = R / "e9_hard_validation.json"
    if not f.exists():
        return
    E = json.loads(f.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    rows = ["# E9: harder synthetic defects (validation only)", "",
            "| Category | Config | AUROC standard | AUROC hard | Recall hard @ α0.05 | Recall hard @ calib-max | Recall standard @ calib-max |", "|---|---|---|---|---|---|---|"]
    for ax, c in zip(axes, CATS):
        g = defaultdict(list)
        for r in E[c]:
            g[r["config"]].append(r)
        ks = [k for k in ORDER if k in g]
        x = np.arange(len(ks)); w = 0.38
        ax.bar(x - w / 2, [np.mean([r["auroc_standard"] for r in g[k]]) for k in ks], w, color="#a3bffa", label="standard synthetic")
        ax.bar(x + w / 2, [np.mean([r["auroc_hard"] for r in g[k]]) for k in ks], w, color=C["coreset"], label="hard synthetic")
        ax.set_xticks(x); ax.set_xticklabels(ks, rotation=40, ha="right", fontsize=7); ax.set_ylim(0.4, 1.02); ax.set_title(NICE[c]); ax.grid(axis="y", lw=0.3)
        for k in ks:
            m = lambda f: np.mean([f(r) for r in g[k]])
            rows.append(f"| {NICE[c]} | {k} | {m(lambda r: r['auroc_standard']):.3f} | {m(lambda r: r['auroc_hard']):.3f} | "
                        f"{m(lambda r: r['hard_at_alpha05']['recall']):.2f} | {m(lambda r: r['hard_at_calib_max']['recall']):.2f} | {m(lambda r: r['standard_at_calib_max']['recall']):.2f} |")
    axes[0].set_ylabel("validation image AUROC"); axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_e9_hard_validation.png", dpi=200); plt.close(fig)
    (OUT / "e9_table.md").write_text("\n".join(rows) + "\n")


def e11_outputs():
    f = R / "e11_brightness.json"
    if not f.exists():
        return
    E = json.loads(f.read_text()); F = E["factors"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    rows = ["# E11: brightness shift (validation only)", "", "| Category | Model | Factor | AUROC | FPR fixed thr | Recall fixed | FPR recalibrated | Recall recalibrated |", "|---|---|---|---|---|---|---|---|"]
    for c, ls in zip(CATS, ["-", "--"]):
        for k, col in (("PC-c100", C["coreset"]), ("PC-r100", C["random"]), ("AE-100", C["ae"])):
            if k not in E["results"][c]:
                continue
            d = E["results"][c][k]
            m = lambda f, g: np.mean([g(r) for r in d[str(f)]])
            axes[0].plot(F, [m(f, lambda r: r["auroc"]) for f in F], ls, color=col, marker="o", ms=3, label=f"{k}, {NICE[c]}")
            axes[1].plot(F, [m(f, lambda r: r["fixed"]["fpr"]) for f in F], ls, color=col, marker="o", ms=3)
            axes[2].plot(F, [m(f, lambda r: r["recalibrated"]["fpr"]) for f in F], ls, color=col, marker="o", ms=3)
            for fct in F:
                rows.append(f"| {NICE[c]} | {k} | {fct} | {m(fct, lambda r: r['auroc']):.3f} | {m(fct, lambda r: r['fixed']['fpr']):.2f} | "
                            f"{m(fct, lambda r: r['fixed']['recall']):.2f} | {m(fct, lambda r: r['recalibrated']['fpr']):.2f} | {m(fct, lambda r: r['recalibrated']['recall']):.2f} |")
    for ax, t in zip(axes, ["AUROC", "FPR, fixed threshold", "FPR, recalibrated threshold"]):
        ax.set_xlabel("brightness factor"); ax.set_title(t, fontsize=8.5); ax.grid(lw=0.3)
    axes[1].axhline(0.05, color="k", lw=0.6, ls=":"); axes[2].axhline(0.05, color="k", lw=0.6, ls=":")
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_e11_brightness.png", dpi=200); plt.close(fig)
    (OUT / "e11_table.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    e9_outputs(); e11_outputs(); test_outputs()
    print("wrote", sorted(p.name for p in OUT.iterdir()))

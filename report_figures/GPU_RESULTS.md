# GPU rerun (Tesla T4, Google Colab, 11 Dec 2026)

All 54 runs (12 autoencoder + 42 PatchCore), the sanity checks and the follow-ups were rerun on a
Tesla T4 following the "Running on a GPU" steps in the README (PyTorch 2.14.1+cu130), same code
(commit b2b23fa), same frozen splits, same seeds. Data verified against
`data/manifests/file_hashes.csv` (all 894 files match). **Validation only; the test set is still
not scored.**

`results/` and the figures/tables in this folder are now the GPU results. The CPU results used in
the progress report (2-core CPU, 28 Nov) are kept unchanged in
`archive/cpu_progress_report_2026-11-28/`, together with that report's fact sheet.

## Do the GPU results agree with the CPU results?

Yes. Image AUROC, GPU minus CPU, same configuration and seed (54 pairs):

- PatchCore: 41 of 42 runs identical. One differs: cable coreset 20% seed 1, 0.967 → 0.961 (−0.006).
- Autoencoder: differences up to 0.008, except metal nut 20% seed 2, 0.784 → 0.766 (−0.018, and the
  GPU run early-stopped at epoch 79). GPU training is not bit-reproducible (cuDNN kernels), and this
  gap is inside that group's seed-to-seed spread (sd 0.038 on CPU, 0.028 on GPU).
- Coverage-gap analysis, random-capacity sweep (0.864 / 0.932 / 0.973 on cable) and sanity checks
  (AUROC vs scikit-learn 2.2e-16, conformal rank 58, tiny-batch overfit ratio 113×) all reproduce.
- **No conclusion changes.** H1 is still supported, and H2 is still contradicted at the full pool.

## Compute: CPU (progress report) vs T4

| Step | 2-core CPU | Tesla T4 |
|---|---|---|
| ResNet-18 features (forward only, pilot script 04) | — | 510 img/s (cable), 557 img/s (metal nut); peak 130 MiB |
| Features incl. preprocessing, per image | 64–72 ms | 3.5–5.1 ms |
| Coreset bank, 2,048 entries, 100% pool | 87–144 s | 2.6–2.7 s |
| Coreset bank, 2,048 entries, 20% pool | 11–50 s | 0.7–0.9 s |
| Coreset bank, 512 entries, 100% pool | 30–42 s | 0.7 s |
| PatchCore scoring, per image (excl. features) | ~40 ms | 3.3–4.8 ms |
| Autoencoder, one run (20% / 100%) | 2.4–10.4 / 4.9–12.6 min | 10–13 s / 31–51 s |
| Autoencoder inference, per image | 11–24 ms | 1.3–1.6 ms |
| All 12 autoencoder runs | ~88 min | 5.6 min of training (7.2 min wall) |
| All 42 PatchCore runs, incl. features | ~45 min | 1.7 min |

CPU timings were measured while two jobs shared the CPU, so treat them as upper bounds. The whole
experiment set takes about 10 minutes on a T4, far below the 16 GPU-hours budgeted in the
proposal, so compute is no longer a risk. Random banks build in <0.1 s; the coreset costs ~2.6 s
of extra build time but needs a 16× smaller bank to match a random bank (fig8).

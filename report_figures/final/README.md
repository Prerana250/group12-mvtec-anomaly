# Final results (E9, E11, E12), Tesla T4, 11 Dec 2026

- `test_results_table.md`: **E12, the one-time test evaluation** (frozen per `FREEZE.md`; run
  recorded commit 3f22b25 and FREEZE.md sha256 f678eff9…). H1/H2 decisions, all differences with
  95% bootstrap intervals, per-defect-type AUROC, validation-vs-test rank agreement.
- `e9_table.md`, `fig_e9_hard_validation.png`: harder synthetic defects (validation only).
- `e11_table.md`, `fig_e11_brightness.png`: brightness shift (validation only).
- `fig_test_*.png`, `fig_val_vs_test.png`: test-set figures.

Raw numbers: `results/test/`, `results/e9_hard_validation.json`, `results/e11_brightness.json`.
The 12 autoencoder checkpoints were retrained in this run (GPU training is not bit-reproducible),
so `results/ae/*.json` were updated to the checkpoints that E9, E11 and E12 actually used.
The test set has been scored once and must not be scored again.

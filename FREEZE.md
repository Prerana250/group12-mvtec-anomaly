# Frozen settings for the one-time test evaluation (E12)

**Team decision, 11 Dec 2026:** freeze the settings exactly as in the approved proposal and the
progress report, with no further changes. This file is written before the test set is scored.
`scripts/15_test_evaluation.py` records the SHA-256 of this file and the git commit it ran from,
and refuses to run a second time.

Anything not listed here, or added after the test run, is **exploratory** and must be labelled
that way in the final report.

## Data
- MVTec AD `cable` and `metal_nut`, official archives; every file must match
  `data/manifests/file_hashes.csv` (checked by script 01 in the notebook before scoring).
- Frozen pools from `data/manifests/splits_*.json`: fit 144/140, dev 20, calib 60. Test images and
  masks from `data/manifests/test_*.csv` (cable 58 normal / 92 defective, metal nut 22 / 93).
- Whole image resized to 256×256 (bilinear; masks nearest), no crop, no augmentation.

## Models and configurations (all scored on the test set, seeds 0, 1, 2)
| ID | Method | Bank / training | Fit budget |
|---|---|---|---|
| AE-20, AE-100 | Conv autoencoder (1.91M params), checkpoint = lowest dev MSE | Adam 1e-3, batch 8, ≤100 epochs, patience 15 | 20%, 100% |
| PC-c5, PC-c20, PC-c50, PC-c100 | PatchCore, frozen ResNet-18 layer2+3 (384-d), greedy coreset | 2,048 entries | 5, 20, 50, 100% |
| PC-r20, PC-r100 | PatchCore, uniform random bank | 2,048 entries | 20, 100% |
| PC-c100-512 | PatchCore, greedy coreset | 512 entries | 100% |

Scores: autoencoder = mean per-pixel squared error; PatchCore = max patch nearest-neighbour
distance. Anomaly maps as in `src/autoencoder.py` and `src/patchcore_lite.py`.

## Threshold
Per run: split-conformal threshold from the 60 calibration normals, α = 0.05
(58th of 60 sorted scores). Image flagged "review" when score > threshold.

## Metrics
- **Primary:** image AUROC per category and the unweighted mean of the two categories.
- **Secondary:** pixel AUROC over all test images; recall and FPR at the threshold with
  Clopper–Pearson 95% intervals; per-defect-type AUROC (each type vs all test normals) and recall;
  review rate (images flagged per 1,000) on the test mix and per 1,000 normal parts.
- **Uncertainty:** class-stratified bootstrap over test images, 5,000 resamples, 95% percentile
  intervals. Differences between configurations are paired (same images) and averaged over the 3
  seeds inside each resample. The mean over categories resamples each category independently.

## Hypotheses and decision rules (wording from the proposal / progress report)
- **H1** is supported if mean AUROC(PC-c100) − mean AUROC(PC-c50) ≤ 0.02, judged on the
  category-mean difference and its 95% interval; and the drop from PC-c100 to PC-c20 or PC-c5 is
  larger than the drop to PC-c50.
- **H2** is supported if mean AUROC(PC-c20) − mean AUROC(PC-r20) ≥ 0.01 with a 95% interval above 0,
  **and** the gap "closes" at the full pool, defined as mean AUROC(PC-c100) − mean AUROC(PC-r100) < 0.01.
- Each hypothesis is reported per category and on the category mean. Results that go against a
  hypothesis are reported as such.

## Pre-specified secondary analyses on the test set
1. Per-defect-type results for every configuration (tests failure modes 1 and 2: copper-strand
   types `bent_wire`, `cut_inner_insulation`, `poke_insulation`; structural `cable_swap`, `flip`
   vs colour `color`).
2. Validation-vs-test rank agreement: Spearman correlation of the 7 PatchCore configuration means
   (tests failure mode 3: is synthetic validation a valid proxy?).
3. Matched vs unmatched: only PatchCore configurations are compared with each other. Autoencoder vs
   PatchCore is reported as an unmatched reference.

## Validation-only experiments (not part of the frozen test evaluation)
- **E9** (`scripts/13_hard_validation.py`): harder synthetic defects (smaller, lower contrast) and
  recall at the strictest calibration threshold (max of 60 calib scores, nominal FPR 1/61 ≈ 1.6%).
- **E11** (`scripts/14_brightness_shift.py`): brightness factors 0.7 / 0.85 / 1.15 / 1.3 on the
  validation set, fixed threshold (from unshifted calib) vs recalibrated threshold (from shifted
  calib).

# Group 12: How many normal images does a memory-bank anomaly detector need?

MVTec AD, cable + metal nut. Status: data ready; both baselines, the budget sweep and the
ablations have been run on VALIDATION data (synthetic defects), first on a 2-core CPU for the
progress report and again on a Tesla T4 GPU (11 Dec). The test set is untouched.

- `results/`, `report_figures/`: current results (GPU rerun). Summary and CPU-vs-GPU check:
  `report_figures/GPU_RESULTS.md`.
- `archive/cpu_progress_report_2026-11-28/`: the CPU results, figures and fact sheet used in the
  progress report, kept unchanged.
- Data findings: `DATA_NOTES.md`.

## Streamlit demo

From the repository root, use the project's virtual environment. The app runs on CPU.

```bash
.venv/bin/python -m pip install -r requirements-demo.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

**Live inspection** scores validation samples or uploaded PNG and JPEG images with the
full-pool seed-0 models. **Saved benchmark** displays the frozen E12 test artifacts.
For a recording, select Cable and PatchCore, then show Normal part, Synthetic blotch,
and Subtle cut-paste. Finish on the Saved benchmark budget sweep.

### Preparing models and samples on another checkout

Use the official MVTec AD data with the committed split manifests, the project's
[ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth), and, for the
optional autoencoder, the extracted [reproduction checkpoint release](https://github.com/Prerana250/group12-mvtec-anomaly/releases/tag/reproduction-v1).

```bash
.venv/bin/python scripts/05_prepare_cache.py --data-root /path/to/mvtec_ad
.venv/bin/python scripts/17_prepare_demo.py --weights /path/to/resnet18-f37072fd.pth \
  --ae-dir /path/to/extracted/checkpoints
```

Omit `--ae-dir` for PatchCore-only setup. The preparation script writes the fitted banks and
calibrated models to `cache/demo/`. The validation images stay in the local cache. Restart
Streamlit after regenerating assets. The saved benchmark also works without the local models.

## Week 1 checklist (run in order)

| Step | Command | What it produces |
|---|---|---|
| 0. Test the code on fake data (optional, 1 min) | `python tests/make_fake_mvtec.py --out /tmp/fake` then run steps 1–3 with `--data-root /tmp/fake`, then **delete `data/manifests/*`** | nothing to keep |
| 1. Check the dataset | `python scripts/01_verify_dataset.py --data-root PATH` | `data/manifests/file_hashes.csv` |
| 1b. Compare HF copy vs official | `... --data-root HF_PATH --compare-to OFFICIAL_PATH` | list of differing files |
| 2. Duplicate audit | `python scripts/02_duplicate_audit.py --data-root PATH` | `duplicate_pairs_*.csv`, `duplicate_groups_*.csv` |
| 3. Splits + nested subsets | `python scripts/03_make_splits.py --data-root PATH` | `splits_*.json`, `test_*.csv` |
| 4. GPU pilot | `python scripts/04_pilot_timing.py --data-root PATH --category cable` | `results/pilot_timing.csv` |

Run step 2, then open a few pairs from `duplicate_top_<category>.csv` side by side, zoomed in
on the surface texture. If the threshold looks wrong, change `NEAR_DUP_MIN_CORR` in
`src/config.py` **before** step 3. (Already done for both categories; see `DATA_NOTES.md`.)

Any script can run on one category: add `--categories metal_nut` or `--categories cable`.

**Commit everything in `data/manifests/`.** Those files are the frozen splits. Step 3 refuses
to overwrite them unless you pass `--force`, which is a team decision, not a personal one.

Week 1 is done when: step 1 prints `OK`, the audit has been reviewed, manifests are committed,
and `results/pilot_timing.csv` has a real row from the 3060.

## How the splits work

- `train/good` → three disjoint pools: **fit** (144 / 140), **dev** (20), **calib** (60).
  Near-duplicate groups are never split across pools.
- Budgets are **percentages of the fit pool**: 5%, 20%, 50%, 100%, rounded to whole images
  (cable 7/29/72/144, metal nut 7/28/70/140). Team decision, 28 Nov 2026.
- For each seed (0, 1, 2) the fit pool is shuffled once and every budget takes the first k
  images, so smaller budgets are always inside larger ones.
- The pool split uses one fixed seed (`SPLIT_SEED = 12`) and is the same for all experiments.

## Using the data in your component

```python
from src.data import MVTecPool, MVTecTest
fit  = MVTecPool(root, "cable", pool="fit", seed=0, percent=20)  # bank / AE training (29 imgs)
dev  = MVTecPool(root, "cable", pool="dev")                      # checkpoints, hyperparams
cal  = MVTecPool(root, "cable", pool="calib")                    # thresholds only
test = MVTecTest(root, "cable")   # image, label, defect_type, mask. Score ONCE, at the end.
```

Images are resized whole to 256×256 with ImageNet normalisation. Use
`normalize=False` for [0,1] tensors (e.g. the autoencoder's target).

## Layout

```
src/config.py        all frozen numbers (counts, pool sizes, budgets, seeds)
src/io_utils.py      folder scanning, hashing, CSV/JSON
src/data.py          the shared loader (reads manifests only)
scripts/01-04        Week 1 steps
tests/               fake-dataset generator
data/manifests/      committed split files (empty until you run steps 1-3)
```

## Progress-report experiments (validation only; the test set is never read)

Needs the ResNet-18 ImageNet weights file `resnet18-f37072fd.pth`
(https://download.pytorch.org/models/resnet18-f37072fd.pth). Every run is seeded.

| Step | Command | Output | Time on a 2-core CPU |
|---|---|---|---|
| 5. Cache + synthetic validation set | `python scripts/05_prepare_cache.py --data-root PATH` | `cache/*_normals.npz`, `cache/*_val.npz` | ~20 s |
| 6. Sanity checks | `python scripts/06_sanity_checks.py PATH` | `results/sanity.json` | ~1.5 min |
| 7. Autoencoder | `python scripts/07_train_ae.py --category cable --percent 100 --seed 0` (x 2 categories x 20/100% x seeds 0-2) | `results/ae/*` | 3-15 min per run |
| 8. PatchCore + budget sweep + ablations | `python scripts/08_patchcore.py --weights resnet18-f37072fd.pth` | `results/patchcore/*` | ~45 min total |
| 9. Tables + figures | `python scripts/09_report_figures.py` | `report_figures/` | ~2 min |
| 10. Coverage-gap analysis | `python scripts/10_coverage_check.py` | `results/coverage.json`, fig 7 | ~3 min |
| 11. Random-bank capacity sweep | `python scripts/11_random_capacity.py` | `results/random_capacity.json` | ~10 min |
| 12. AE score pooling | `python scripts/12_ae_score_pooling.py` | `results/ae_pooling.json` | ~2 min |

Synthetic validation defects (cut-paste, scratch, blotch) are pasted on the 20 dev normals
only (`src/synth.py`); thresholds come from the 60 calibration normals (`src/metrics.py`).
The PatchCore samplers are the unmodified reference code in `third_party/patchcore/` (Apache-2.0).

## Running on a GPU (e.g. Google Colab)

Scripts 06-12 pick the device automatically: they use the GPU when PyTorch can see one and
fall back to the CPU otherwise. Force a choice with `--device cuda` / `--device cpu`
(scripts 07, 08) or a trailing `cuda` / `cpu` argument (scripts 06, 10, 11, 12). Each line of
output starts with `[device] GPU: ...` or `[device] CPU ...` so you can see what was used, and
every result file records a `device` field.

```bash
nvidia-smi                                   # check a GPU is attached
pip install -r requirements.txt
wget -q https://download.pytorch.org/models/resnet18-f37072fd.pth
python scripts/05_prepare_cache.py --data-root PATH
python scripts/06_sanity_checks.py PATH
for p in 20 100; do for c in cable metal_nut; do for s in 0 1 2; do
  python scripts/07_train_ae.py --category $c --percent $p --seed $s; done; done; done
python scripts/08_patchcore.py --weights resnet18-f37072fd.pth
python scripts/09_report_figures.py
python scripts/04_pilot_timing.py --data-root PATH --category cable   # GPU timing pilot
```

GPU results match the committed CPU results up to floating-point noise (cuDNN and the coreset's
distance updates round differently), so expect agreement to about 3 decimals, not bit-for-bit.
Delete `cache/*_resnet18_desc.npz` first if you want features (and their timing) recomputed on the GPU.
A completed T4 run of these steps is summarised in `report_figures/GPU_RESULTS.md`.

## Final experiments (E9, E11, E12)

Run them with `notebooks/group12_colab_final.ipynb` on a Colab T4 (about 20–30 min). Same setup as
`notebooks/group12_colab_gpu.ipynb`. **Read `FREEZE.md` first:** it fixes every setting for the
one-time test evaluation.

| Step | Command | Output |
|---|---|---|
| E9 harder synthetic defects (validation) | `python scripts/13_hard_validation.py --weights W` | `results/e9_hard_validation.json` |
| E11 brightness shift (validation) | `python scripts/14_brightness_shift.py --weights W` | `results/e11_brightness.json` |
| **E12 test set, scored ONCE** | `python scripts/15_test_evaluation.py --data-root PATH --weights W` | `results/test/` |
| Final figures and tables | `python scripts/16_final_figures.py` | `report_figures/final/` |

Scripts 13–15 need the cache (05) and all 12 autoencoder checkpoints (07). Script 15 refuses to run
if `results/test/test_results.json` exists, and records the git commit and the SHA-256 of `FREEZE.md`.
The scripts were tested end to end on the fake dataset (`tests/make_fake_mvtec.py`), never on the
real test images.

## Reproduction run and raw scores

The frozen E12 run (`results/test/`) archived metrics, not raw scores or checkpoints. A separate
**reproduction run** regenerates them without touching the frozen results:
`notebooks/group12_colab_reproduce.ipynb` (Colab T4, about 15 min).

- `scripts/07_train_ae.py --out-dir results/reproduction/ae`: retrains the 12 autoencoder checkpoints.
- `scripts/15_test_evaluation.py --reproduction --out-dir results/reproduction/test --ae-dir results/reproduction/ae`:
  rescoring into a separate folder; refuses to write to `results/test/`. Writes **scores-only CSVs**
  (`scores/scores_{test,calib,val}_<category>.csv`: one row per image, one column per run; no images).
- `scripts/18_verify_reproduction.py`: recomputes every test/validation AUROC, conformal threshold,
  recall/FPR and bootstrap interval from those CSVs alone and compares them with the frozen results
  (`verification.md`).

PatchCore is deterministic and should match the frozen numbers exactly; the autoencoder is retrained
(GPU training is not bit-reproducible), so small differences are expected. The checkpoints (`*.pt`,
about 90 MB) are attached to a GitHub Release rather than committed. Image-containing `.npz` files
stay local (MVTec license).

# Week 1 data notes (for the report)

Source: official MVTec AD per-category archives (`cable.tar.xz`, `metal_nut.tar.xz`) from
mvtec.com, downloaded 28 Nov 2026. SHA-256 of every file is in `data/manifests/file_hashes.csv`.

## Counts (match Bergmann et al. 2019 exactly)

| | train/good | test/good | test/defective | defect types | native size |
|---|---|---|---|---|---|
| Cable | 224 | 58 | 92 | 8 | 1024x1024 |
| Metal nut | 220 | 22 | 93 | 4 | 700x700 |

Cable defects: bent_wire 13, cable_swap 12, combined 11, cut_inner_insulation 14,
cut_outer_insulation 10, missing_cable 12, missing_wire 10, poke_insulation 10.
Metal nut defects: bent 25, color 22, flip 23, scratch 23. Every defective image has a mask.

## Duplicate audit

- **Method change.** A 64-bit difference hash (shape-based) flagged 1,122 metal-nut pairs and
  merged 178 of 220 training images into one group: every nut has the same silhouette on the
  same background, so the hash measures pose, not identity. Zoomed inspection of the closest
  pairs showed different surface scratches, i.e. different physical nuts. We switched to the
  correlation of high-pass surface texture (256x256 grayscale minus a Gaussian blur, sigma 3),
  threshold 0.80. A planted near-copy (brightened, re-sampled) scores 0.999.
- **Metal nut:** one pair flagged, train 140 / train 166 (0.881; same blotch pattern slightly
  shifted, plausibly the same nut re-shot). Next-closest pair 0.749, median 0.18. Kept together
  in the fit pool.
- **Cable:** no pair flagged. Highest texture correlation 0.277; highest coarse whole-image
  correlation 0.938 (train 126 / test 006). Visual check of the closest pairs: strand layout and
  stripe position differ, so they are different cable cross-sections. The proposal expected
  near-duplicates in cable; the data does not show any at this resolution.
- No train-test near-duplicates in either category.

## Splits (frozen)

Pool split seed 12. Budgets are 5%, 20%, 50%, 100% of the fit pool, rounded to whole images
and nested within each seed (0, 1, 2). Team decision, 28 Nov 2026.

| | fit | dev | calib | 5% | 20% | 50% | 100% |
|---|---|---|---|---|---|---|---|
| Cable | 144 | 20 | 60 | 7 | 29 | 72 | 144 |
| Metal nut | 140 | 20 | 60 | 7 | 28 | 70 | 140 |

Proposal wording to update: H1 ("roughly 20 images"), H2 and Ablation 1 ("20-image pool /
budget") should now say "the 20% pool (29 cable / 28 metal nut images)", and the risk section's
"5 and 20 images" should say "5% and 20%".

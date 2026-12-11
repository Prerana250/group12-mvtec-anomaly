| Category | Method / configuration | Image AUROC (mean ± sd) | Pixel AUROC | Recall / FPR at thr. | Seeds | Trainable params | Train / fit time | Inference / img (Tesla T4) |
|---|---|---|---|---|---|---|---|---|
| Cable | Autoencoder, 20% (29 imgs) | 0.621 ± 0.004 | 0.903 ± 0.007 | 0.04 / 0.03 | 3 | 1.91M | 0.2 min | 1 ms |
| Cable | Autoencoder, 100% (144 imgs) | 0.639 ± 0.011 | 0.923 ± 0.009 | 0.01 / 0.00 | 3 | 1.91M | 0.6 min | 1 ms |
| Cable | PatchCore coreset 2048, 5% (7 imgs) | 0.942 ± 0.016 | 0.989 ± 0.001 | 0.68 / 0.02 | 3 | 0 (frozen 11.7M) | 1 s bank | 9 ms |
| Cable | PatchCore coreset 2048, 20% (29 imgs) | 0.953 ± 0.011 | 0.990 ± 0.001 | 0.78 / 0.02 | 3 | 0 (frozen 11.7M) | 1 s bank | 9 ms |
| Cable | PatchCore random 2048, 20% (29 imgs) | 0.875 ± 0.021 | 0.987 ± 0.001 | 0.62 / 0.00 | 3 | 0 (frozen 11.7M) | 0 s bank | 9 ms |
| Cable | PatchCore coreset 2048, 50% (72 imgs) | 0.983 ± 0.009 | 0.991 ± 0.000 | 0.89 / 0.03 | 3 | 0 (frozen 11.7M) | 1 s bank | 9 ms |
| Cable | PatchCore coreset 2048, 100% (144 imgs) | 0.984 ± 0.001 | 0.991 ± 0.000 | 0.93 / 0.05 | 3 | 0 (frozen 11.7M) | 3 s bank | 9 ms |
| Cable | PatchCore random 2048, 100% (144 imgs) | 0.864 ± 0.010 | 0.987 ± 0.001 | 0.64 / 0.07 | 3 | 0 (frozen 11.7M) | 0 s bank | 9 ms |
| Cable | PatchCore coreset 512, 100% (144 imgs) | 0.970 ± 0.003 | 0.989 ± 0.001 | 0.86 / 0.03 | 3 | 0 (frozen 11.7M) | 1 s bank | 9 ms |
| Metal nut | Autoencoder, 20% (28 imgs) | 0.733 ± 0.028 | 0.944 ± 0.004 | 0.18 / 0.00 | 3 | 1.91M | 0.2 min | 1 ms |
| Metal nut | Autoencoder, 100% (140 imgs) | 0.815 ± 0.011 | 0.956 ± 0.001 | 0.38 / 0.00 | 3 | 1.91M | 0.8 min | 2 ms |
| Metal nut | PatchCore coreset 2048, 5% (7 imgs) | 0.970 ± 0.016 | 0.990 ± 0.002 | 0.92 / 0.05 | 3 | 0 (frozen 11.7M) | 1 s bank | 7 ms |
| Metal nut | PatchCore coreset 2048, 20% (28 imgs) | 0.987 ± 0.007 | 0.993 ± 0.000 | 0.96 / 0.03 | 3 | 0 (frozen 11.7M) | 1 s bank | 7 ms |
| Metal nut | PatchCore random 2048, 20% (28 imgs) | 0.974 ± 0.005 | 0.992 ± 0.000 | 0.92 / 0.00 | 3 | 0 (frozen 11.7M) | 0 s bank | 7 ms |
| Metal nut | PatchCore coreset 2048, 50% (70 imgs) | 0.997 ± 0.003 | 0.993 ± 0.000 | 0.99 / 0.05 | 3 | 0 (frozen 11.7M) | 1 s bank | 7 ms |
| Metal nut | PatchCore coreset 2048, 100% (140 imgs) | 0.997 ± 0.000 | 0.993 ± 0.000 | 0.98 / 0.03 | 3 | 0 (frozen 11.7M) | 3 s bank | 7 ms |
| Metal nut | PatchCore random 2048, 100% (140 imgs) | 0.981 ± 0.012 | 0.993 ± 0.000 | 0.93 / 0.02 | 3 | 0 (frozen 11.7M) | 0 s bank | 7 ms |
| Metal nut | PatchCore coreset 512, 100% (140 imgs) | 0.998 ± 0.003 | 0.993 ± 0.000 | 0.98 / 0.03 | 3 | 0 (frozen 11.7M) | 1 s bank | 7 ms |

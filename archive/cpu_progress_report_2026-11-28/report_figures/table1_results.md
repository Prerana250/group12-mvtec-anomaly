| Category | Method / configuration | Image AUROC (mean ± sd) | Pixel AUROC | Recall / FPR at thr. | Seeds | Trainable params | Train / fit time | Inference / img (CPU) |
|---|---|---|---|---|---|---|---|---|
| Cable | Autoencoder, 20% (29 imgs) | 0.623 ± 0.008 | 0.905 ± 0.009 | 0.04 / 0.02 | 3 | 1.91M | 5.0 min | 24 ms |
| Cable | Autoencoder, 100% (144 imgs) | 0.639 ± 0.007 | 0.923 ± 0.010 | 0.01 / 0.00 | 3 | 1.91M | 8.6 min | 11 ms |
| Cable | PatchCore coreset 2048, 5% (7 imgs) | 0.942 ± 0.016 | 0.989 ± 0.001 | 0.68 / 0.02 | 3 | 0 (frozen 11.7M) | 23 s bank | 105 ms |
| Cable | PatchCore coreset 2048, 20% (29 imgs) | 0.955 ± 0.013 | 0.990 ± 0.001 | 0.78 / 0.02 | 3 | 0 (frozen 11.7M) | 21 s bank | 105 ms |
| Cable | PatchCore random 2048, 20% (29 imgs) | 0.875 ± 0.021 | 0.987 ± 0.001 | 0.62 / 0.00 | 3 | 0 (frozen 11.7M) | 0 s bank | 110 ms |
| Cable | PatchCore coreset 2048, 50% (72 imgs) | 0.983 ± 0.009 | 0.991 ± 0.000 | 0.89 / 0.03 | 3 | 0 (frozen 11.7M) | 52 s bank | 105 ms |
| Cable | PatchCore coreset 2048, 100% (144 imgs) | 0.984 ± 0.001 | 0.991 ± 0.000 | 0.93 / 0.05 | 3 | 0 (frozen 11.7M) | 132 s bank | 105 ms |
| Cable | PatchCore random 2048, 100% (144 imgs) | 0.864 ± 0.010 | 0.987 ± 0.001 | 0.64 / 0.07 | 3 | 0 (frozen 11.7M) | 0 s bank | 109 ms |
| Cable | PatchCore coreset 512, 100% (144 imgs) | 0.970 ± 0.003 | 0.989 ± 0.001 | 0.86 / 0.03 | 3 | 0 (frozen 11.7M) | 32 s bank | 94 ms |
| Metal nut | Autoencoder, 20% (28 imgs) | 0.741 ± 0.038 | 0.944 ± 0.004 | 0.19 / 0.00 | 3 | 1.91M | 7.7 min | 24 ms |
| Metal nut | Autoencoder, 100% (140 imgs) | 0.816 ± 0.016 | 0.956 ± 0.002 | 0.37 / 0.00 | 3 | 1.91M | 8.1 min | 11 ms |
| Metal nut | PatchCore coreset 2048, 5% (7 imgs) | 0.970 ± 0.016 | 0.990 ± 0.002 | 0.92 / 0.05 | 3 | 0 (frozen 11.7M) | 22 s bank | 115 ms |
| Metal nut | PatchCore coreset 2048, 20% (28 imgs) | 0.987 ± 0.007 | 0.993 ± 0.000 | 0.96 / 0.03 | 3 | 0 (frozen 11.7M) | 28 s bank | 115 ms |
| Metal nut | PatchCore random 2048, 20% (28 imgs) | 0.974 ± 0.005 | 0.992 ± 0.000 | 0.92 / 0.00 | 3 | 0 (frozen 11.7M) | 0 s bank | 117 ms |
| Metal nut | PatchCore coreset 2048, 50% (70 imgs) | 0.997 ± 0.003 | 0.993 ± 0.000 | 0.99 / 0.05 | 3 | 0 (frozen 11.7M) | 75 s bank | 113 ms |
| Metal nut | PatchCore coreset 2048, 100% (140 imgs) | 0.997 ± 0.000 | 0.993 ± 0.000 | 0.98 / 0.03 | 3 | 0 (frozen 11.7M) | 94 s bank | 115 ms |
| Metal nut | PatchCore random 2048, 100% (140 imgs) | 0.981 ± 0.012 | 0.993 ± 0.000 | 0.93 / 0.02 | 3 | 0 (frozen 11.7M) | 0 s bank | 117 ms |
| Metal nut | PatchCore coreset 512, 100% (140 imgs) | 0.998 ± 0.003 | 0.993 ± 0.000 | 0.98 / 0.03 | 3 | 0 (frozen 11.7M) | 39 s bank | 101 ms |

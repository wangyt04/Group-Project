# VR-Caps illumination study — aggregated results

## Arm: delivered

### Illumination (independent variable)

| condition | non-uniformity | lateral R/L | mean grey | dark px % |
|---|---|---|---|---|
| A | -0.100 | 1.012 | 26.4 | 5.594 |
| B1 | 0.514 | 1.009 | 39.2 | 0.154 |
| B2 | 0.528 | 1.474 | 37.9 | 0.158 |

### Depth estimation (EndoDAC zero-shot, global scale)

| condition | AbsRel | SqRel | RMSE mm | d<1.25 | scale drift CV |
|---|---|---|---|---|---|
| A | 0.3903 | 5.6893 | 16.16 | 0.3594 | 0.1306 |
| B1 | 0.3753 | 5.4117 | 15.71 | 0.3792 | 0.1272 |
| B2 | 0.3776 | 5.4153 | 15.65 | 0.3797 | 0.1307 |

Paired per-sequence comparison against A (n = number of sequences; sign test is exact, two-sided):

| metric | contrast | n | mean diff | s.d. | favour A | sign p | t-test p | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| AbsRel | B1 - A | 6 | -0.0150 | 0.0194 | 1/6 | 1.000 | 0.116 | 0.156 |
| AbsRel | B2 - A | 6 | -0.0127 | 0.0155 | 1/6 | 1.000 | 0.101 | 0.094 |
| d<1.25 | B1 - A | 6 | +0.0198 | 0.0116 | 0/6 | 1.000 | 0.009 | 0.031 |
| d<1.25 | B2 - A | 6 | +0.0203 | 0.0169 | 0/6 | 1.000 | 0.032 | 0.031 |

With six sequences the sign test cannot go below p = 0.031 even when every sequence agrees, so it is reported alongside the paired t-test and Wilcoxon signed-rank test rather than alone.

### Reconstruction, poses = gtpose

| condition / depth | depth L1 mm | Chamfer mm | complete mm | recall@1mm | PSNR* | off-path depth L1 mm | off-path PSNR* |
|---|---|---|---|---|---|---|---|
| A / gt depth | 0.211 | 0.248 | 0.278 | 0.9939 | 29.90 | 0.456 | 27.85 |
| A / pred depth | 16.615 | 7.940 | 11.169 | 0.0584 | 30.68 | 16.491 | 26.65 |
| A / **depth-error contribution** |  | 7.692 |  |  |  |  |  |
| B1 / gt depth | 0.210 | 0.248 | 0.278 | 0.9939 | 29.52 | 0.455 | 25.93 |
| B1 / pred depth | 16.159 | 7.575 | 10.447 | 0.0623 | 29.98 | 15.782 | 24.74 |
| B1 / **depth-error contribution** |  | 7.327 |  |  |  |  |  |
| B2 / gt depth | 0.210 | 0.248 | 0.278 | 0.9938 | 29.95 | 0.455 | 26.27 |
| B2 / pred depth | 16.205 | 7.375 | 10.006 | 0.0637 | 30.12 | 15.940 | 24.93 |
| B2 / **depth-error contribution** |  | 7.127 |  |  |  |  |  |

\* PSNR is measured against each condition's own ground-truth images, which differ in brightness and contrast. It is meaningful within a condition and **not** comparable across conditions.

### Reconstruction, poses = track

| condition / depth | depth L1 mm | Chamfer mm | complete mm | recall@1mm | PSNR* | ATE mm | lost |
|---|---|---|---|---|---|---|---|
| A / gt depth | 4.092 | 0.339 | 0.369 | 0.9450 | 28.18 | 1.265 | 7.0 |
| A / pred depth | 15.992 | 32.705 | 37.861 | 0.0204 | 24.01 | 21.623 | 156.3 |
| A / **depth-error contribution** |  | 32.366 |  |  |  |  |  |
| B1 / gt depth | 4.348 | 0.341 | 0.372 | 0.9448 | 27.16 | 1.378 | 8.5 |
| B1 / pred depth | 17.956 | 33.827 | 36.368 | 0.0242 | 19.22 | 24.113 | 168.5 |
| B1 / **depth-error contribution** |  | 33.486 |  |  |  |  |  |
| B2 / gt depth | 4.197 | 0.336 | 0.364 | 0.9486 | 27.64 | 1.164 | 2.7 |
| B2 / pred depth | 17.355 | 33.139 | 39.249 | 0.0228 | 19.26 | 24.549 | 170.7 |
| B2 / **depth-error contribution** |  | 32.803 |  |  |  |  |  |

\* PSNR is measured against each condition's own ground-truth images, which differ in brightness and contrast. It is meaningful within a condition and **not** comparable across conditions.

## Arm: matched

### Illumination (independent variable)

| condition | non-uniformity | lateral R/L | mean grey | dark px % |
|---|---|---|---|---|
| A | -0.102 | 1.010 | 34.6 | 1.398 |
| B1 | 0.514 | 1.009 | 34.2 | 0.632 |
| B2 | 0.528 | 1.474 | 33.2 | 0.582 |

### Depth estimation (EndoDAC zero-shot, global scale)

| condition | AbsRel | SqRel | RMSE mm | d<1.25 | scale drift CV |
|---|---|---|---|---|---|
| A | 0.3704 | 5.3345 | 15.78 | 0.3770 | 0.1298 |
| B1 | 0.3848 | 5.5669 | 15.92 | 0.3690 | 0.1289 |
| B2 | 0.3858 | 5.5515 | 15.86 | 0.3691 | 0.1304 |

Paired per-sequence comparison against A (n = number of sequences; sign test is exact, two-sided):

| metric | contrast | n | mean diff | s.d. | favour A | sign p | t-test p | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| AbsRel | B1 - A | 6 | +0.0145 | 0.0178 | 5/6 | 0.219 | 0.103 | 0.094 |
| AbsRel | B2 - A | 6 | +0.0155 | 0.0219 | 5/6 | 0.219 | 0.144 | 0.219 |
| d<1.25 | B1 - A | 6 | -0.0080 | 0.0110 | 5/6 | 0.219 | 0.136 | 0.156 |
| d<1.25 | B2 - A | 6 | -0.0079 | 0.0162 | 5/6 | 0.219 | 0.287 | 0.312 |

With six sequences the sign test cannot go below p = 0.031 even when every sequence agrees, so it is reported alongside the paired t-test and Wilcoxon signed-rank test rather than alone.

### Reconstruction, poses = gtpose

| condition / depth | depth L1 mm | Chamfer mm | complete mm | recall@1mm | PSNR* | off-path depth L1 mm | off-path PSNR* |
|---|---|---|---|---|---|---|---|
| A / gt depth | 0.211 | 0.247 | 0.278 | 0.9939 | 27.73 | 0.456 | 25.72 |
| A / pred depth | 16.058 | 7.482 | 10.406 | 0.0654 | 28.51 | 16.252 | 24.78 |
| A / **depth-error contribution** |  | 7.234 |  |  |  |  |  |
| B1 / gt depth | 0.210 | 0.247 | 0.278 | 0.9939 | 30.59 | 0.454 | 27.10 |
| B1 / pred depth | 16.289 | 7.805 | 10.838 | 0.0600 | 30.86 | 16.504 | 25.66 |
| B1 / **depth-error contribution** |  | 7.557 |  |  |  |  |  |
| B2 / gt depth | 0.210 | 0.248 | 0.278 | 0.9939 | 30.97 | 0.455 | 27.37 |
| B2 / pred depth | 16.304 | 7.791 | 10.800 | 0.0606 | 31.10 | 16.194 | 26.00 |
| B2 / **depth-error contribution** |  | 7.543 |  |  |  |  |  |

\* PSNR is measured against each condition's own ground-truth images, which differ in brightness and contrast. It is meaningful within a condition and **not** comparable across conditions.

### Reconstruction, poses = track

| condition / depth | depth L1 mm | Chamfer mm | complete mm | recall@1mm | PSNR* | ATE mm | lost |
|---|---|---|---|---|---|---|---|
| A / gt depth | 4.362 | 0.354 | 0.380 | 0.9432 | 25.95 | 1.569 | 9.7 |
| A / pred depth | 18.240 | 39.892 | 33.052 | 0.0259 | 19.23 | 33.271 | 155.7 |
| A / **depth-error contribution** |  | 39.539 |  |  |  |  |  |
| B1 / gt depth | 4.448 | 0.330 | 0.357 | 0.9480 | 28.46 | 1.099 | 2.3 |
| B1 / pred depth | 17.687 | 35.537 | 36.489 | 0.0257 | 20.51 | 23.208 | 166.3 |
| B1 / **depth-error contribution** |  | 35.207 |  |  |  |  |  |
| B2 / gt depth | 4.050 | 0.340 | 0.368 | 0.9429 | 28.87 | 1.266 | 5.3 |
| B2 / pred depth | 18.812 | 33.539 | 38.878 | 0.0223 | 21.60 | 20.576 | 167.0 |
| B2 / **depth-error contribution** |  | 33.199 |  |  |  |  |  |

\* PSNR is measured against each condition's own ground-truth images, which differ in brightness and contrast. It is meaningful within a condition and **not** comparable across conditions.


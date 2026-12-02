# Few-Shot Top-1 Accuracy Summary (% Mean ± SD across 5 Seeds)

| Dataset | Method | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CIFAR-10 (10 classes) | Baseline (Linear Probe) | — | 65.11 ± 6.62 | 76.03 ± 4.42 | 83.99 ± 1.96 | 87.91 ± 1.37 | 89.90 ± 0.88 |
| CIFAR-10 (10 classes) | Text-Init Linear Probe | — | 62.90 ± 6.02 | 73.06 ± 4.66 | 83.07 ± 2.33 | 87.36 ± 0.90 | 88.84 ± 0.63 |
| CIFAR-10 (10 classes) | Text-Init + Logit Mix (Ours) | — | 90.22 ± 0.38 | 90.51 ± 0.24 | 90.70 ± 0.28 | 91.29 ± 0.40 | 91.65 ± 0.34 |
| CIFAR-10 (10 classes) | Zero-Shot | 89.82 ± 0.00 | — | — | — | — | — |
| Oxford-IIIT Pet (37 classes) | Baseline (Linear Probe) | — | 37.63 ± 3.92 | 49.42 ± 1.49 | 64.39 ± 1.59 | 74.06 ± 1.04 | 80.47 ± 0.65 |
| Oxford-IIIT Pet (37 classes) | Text-Init Linear Probe | — | 20.75 ± 3.27 | 48.17 ± 1.35 | 58.44 ± 1.06 | 65.50 ± 0.97 | 70.09 ± 0.85 |
| Oxford-IIIT Pet (37 classes) | Text-Init + Logit Mix (Ours) | — | 88.62 ± 0.34 | 88.90 ± 0.27 | 89.44 ± 0.71 | 90.04 ± 0.34 | 90.25 ± 0.34 |
| Oxford-IIIT Pet (37 classes) | Zero-Shot | 88.42 ± 0.00 | — | — | — | — | — |
| CUB-200-2011 (200 classes) | Baseline (Linear Probe) | — | 27.85 ± 1.43 | 39.34 ± 1.39 | 51.96 ± 0.58 | 62.40 ± 0.21 | 69.75 ± 0.15 |
| CUB-200-2011 (200 classes) | Text-Init Linear Probe | — | 21.88 ± 1.57 | 26.03 ± 0.99 | 38.71 ± 0.46 | 44.26 ± 0.74 | 47.92 ± 0.81 |
| CUB-200-2011 (200 classes) | Text-Init + Logit Mix (Ours) | — | 54.93 ± 0.56 | 57.03 ± 0.43 | 61.64 ± 0.40 | 66.98 ± 0.37 | 72.19 ± 0.24 |
| CUB-200-2011 (200 classes) | Zero-Shot | 53.05 ± 0.00 | — | — | — | — | — |

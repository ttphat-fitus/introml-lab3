# Few-Shot Primary Metric Summary (% Mean ± SD across 5 Seeds; Zero-Shot is One Fixed Run: Top-1 Accuracy for CIFAR-10 & CUB-200-2011; Mean Per-Class Accuracy for Oxford-IIIT Pet)

| Dataset | Primary Metric | Method | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CIFAR-10 (10 classes) | Top-1 Accuracy | Baseline (Linear Probe) | — | 65.11 ± 6.62 | 76.03 ± 4.42 | 83.99 ± 1.96 | 87.91 ± 1.37 | 89.90 ± 0.88 |
| CIFAR-10 (10 classes) | Top-1 Accuracy | Init – text | — | 76.70 ± 4.34 | 83.42 ± 3.21 | 83.99 ± 2.25 | 87.88 ± 0.89 | 89.24 ± 0.58 |
| CIFAR-10 (10 classes) | Top-1 Accuracy | Init – random | — | 62.90 ± 6.02 | 73.06 ± 4.66 | 83.07 ± 2.33 | 87.36 ± 0.90 | 88.84 ± 0.63 |
| CIFAR-10 (10 classes) | Top-1 Accuracy | Zero-Shot + Linear Probe Mix (Ours) | — | 90.22 ± 0.38 | 90.51 ± 0.24 | 90.70 ± 0.28 | 91.29 ± 0.40 | 91.65 ± 0.34 |
| CIFAR-10 (10 classes) | Top-1 Accuracy | Zero-Shot | 89.82 (single run) | — | — | — | — | — |
| Oxford-IIIT Pet (37 classes) | Mean Per-Class Accuracy | Baseline (Linear Probe) | — | 37.62 ± 3.90 | 49.42 ± 1.50 | 64.44 ± 1.61 | 74.10 ± 1.06 | 80.50 ± 0.65 |
| Oxford-IIIT Pet (37 classes) | Mean Per-Class Accuracy | Init – text | — | 74.92 ± 1.90 | 58.41 ± 1.40 | 69.19 ± 1.30 | 74.92 ± 1.24 | 78.64 ± 0.80 |
| Oxford-IIIT Pet (37 classes) | Mean Per-Class Accuracy | Init – random | — | 20.72 ± 3.26 | 48.16 ± 1.34 | 58.45 ± 1.00 | 65.54 ± 1.01 | 70.15 ± 0.87 |
| Oxford-IIIT Pet (37 classes) | Mean Per-Class Accuracy | Zero-Shot + Linear Probe Mix (Ours) | — | 88.46 ± 0.33 | 88.77 ± 0.28 | 89.34 ± 0.72 | 89.97 ± 0.34 | 90.22 ± 0.34 |
| Oxford-IIIT Pet (37 classes) | Mean Per-Class Accuracy | Zero-Shot | 88.22 (single run) | — | — | — | — | — |
| CUB-200-2011 (200 classes) | Top-1 Accuracy | Baseline (Linear Probe) | — | 27.85 ± 1.43 | 39.34 ± 1.39 | 51.96 ± 0.58 | 62.40 ± 0.21 | 69.75 ± 0.15 |
| CUB-200-2011 (200 classes) | Top-1 Accuracy | Init – text | — | 42.34 ± 1.32 | 48.65 ± 0.82 | 48.21 ± 1.42 | 53.67 ± 0.67 | 56.97 ± 0.67 |
| CUB-200-2011 (200 classes) | Top-1 Accuracy | Init – random | — | 21.88 ± 1.57 | 26.03 ± 0.99 | 38.71 ± 0.46 | 44.26 ± 0.74 | 47.92 ± 0.81 |
| CUB-200-2011 (200 classes) | Top-1 Accuracy | Zero-Shot + Linear Probe Mix (Ours) | — | 54.93 ± 0.56 | 57.03 ± 0.43 | 61.64 ± 0.40 | 66.98 ± 0.37 | 72.19 ± 0.24 |
| CUB-200-2011 (200 classes) | Top-1 Accuracy | Zero-Shot | 53.05 (single run) | — | — | — | — | — |

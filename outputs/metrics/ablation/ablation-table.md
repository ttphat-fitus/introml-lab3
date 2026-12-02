# R21 ablation of the few-shot improvement

Primary metric per dataset (CIFAR-10, CUB-200: top-1 accuracy; Oxford-IIIT Pet: mean per-class accuracy), in %, mean ± std over the 5 few-shot seeds on the official test split. Δ = ablated − full (negative means the removed component helps); 95% CI is a Student-t interval over seeds. "better" = seeds where the full method beats the ablation; "sig." = seeds whose exact McNemar test is significant after Holm correction within the dataset.

## cifar10

| Removed component | Full arm | Ablated arm | k | Full | Ablated | Δ | 95% CI of Δ | better | sig. |
|---|---|---|---|---|---|---|---|---|---|
| text_initialization | text_init_sgd | random_init_sgd (r20) | 1 | 76.70 ± 4.34 | 62.90 ± 6.02 | -13.80 | [-16.08, -11.52] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 2 | 83.42 ± 3.21 | 73.06 ± 4.66 | -10.37 | [-14.00, -6.73] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 4 | 83.99 ± 2.25 | 83.07 ± 2.33 | -0.92 | [-1.14, -0.70] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 8 | 87.88 ± 0.89 | 87.36 ± 0.90 | -0.52 | [-0.58, -0.47] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 16 | 89.24 ± 0.58 | 88.84 ± 0.63 | -0.40 | [-0.54, -0.26] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 1 | 90.22 ± 0.38 | 65.11 ± 6.62 | -25.12 | [-33.14, -17.09] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 2 | 90.51 ± 0.24 | 76.03 ± 4.42 | -14.49 | [-19.97, -9.00] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 4 | 90.70 ± 0.28 | 83.99 ± 1.96 | -6.70 | [-8.94, -4.47] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 8 | 91.29 ± 0.40 | 87.91 ± 1.37 | -3.38 | [-4.83, -1.93] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 16 | 91.65 ± 0.34 | 89.90 ± 0.88 | -1.75 | [-2.57, -0.93] | 5/5 | 5/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 1 | 90.22 ± 0.38 | 89.82 ± 0.00 | -0.40 | [-0.88, 0.07] | 5/5 | 1/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 2 | 90.51 ± 0.24 | 89.82 ± 0.00 | -0.69 | [-1.00, -0.39] | 5/5 | 4/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 4 | 90.70 ± 0.28 | 89.82 ± 0.00 | -0.88 | [-1.23, -0.53] | 5/5 | 5/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 8 | 91.29 ± 0.40 | 89.82 ± 0.00 | -1.47 | [-1.96, -0.97] | 5/5 | 5/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 16 | 91.65 ± 0.34 | 89.82 ± 0.00 | -1.83 | [-2.25, -1.41] | 5/5 | 5/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 1 | 90.22 ± 0.38 | 90.22 ± 0.38 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 2 | 90.51 ± 0.24 | 90.51 ± 0.24 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 4 | 90.70 ± 0.28 | 90.41 ± 0.61 | -0.29 | [-0.71, 0.13] | 3/5 | 2/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 8 | 91.29 ± 0.40 | 91.29 ± 0.40 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 16 | 91.65 ± 0.34 | 91.49 ± 0.21 | -0.16 | [-0.57, 0.24] | 4/5 | 1/5 |
| starting_prompt | zero_shot | zero_shot (single_prompt) | 0 | 89.82 ± 0.00 | 88.33 ± 0.00 | -1.49 |  | 1/1 | 1/1 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 1 | 76.70 ± 4.34 | 76.24 ± 4.52 | -0.46 | [-0.83, -0.09] | 5/5 | 5/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 2 | 83.42 ± 3.21 | 83.70 ± 3.17 | +0.28 | [-0.01, 0.57] | 0/5 | 1/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 4 | 83.99 ± 2.25 | 83.91 ± 2.29 | -0.08 | [-0.14, -0.02] | 4/5 | 0/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 8 | 87.88 ± 0.89 | 87.87 ± 0.90 | -0.01 | [-0.03, 0.00] | 4/5 | 0/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 16 | 89.24 ± 0.58 | 89.20 ± 0.58 | -0.04 | [-0.06, -0.01] | 5/5 | 0/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 1 | 90.22 ± 0.38 | 89.04 ± 0.48 | -1.19 | [-1.33, -1.05] | 5/5 | 5/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 2 | 90.51 ± 0.24 | 89.32 ± 1.08 | -1.19 | [-2.27, -0.11] | 5/5 | 4/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 4 | 90.70 ± 0.28 | 89.91 ± 0.78 | -0.78 | [-1.40, -0.16] | 5/5 | 3/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 8 | 91.29 ± 0.40 | 90.78 ± 0.53 | -0.50 | [-0.67, -0.33] | 5/5 | 4/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 16 | 91.65 ± 0.34 | 91.43 ± 0.48 | -0.22 | [-0.44, 0.00] | 4/5 | 1/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 1 | 65.11 ± 6.62 | 65.11 ± 6.62 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 2 | 76.03 ± 4.42 | 76.03 ± 4.42 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 4 | 83.99 ± 1.96 | 83.99 ± 1.96 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 8 | 87.91 ± 1.37 | 87.91 ± 1.37 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 16 | 89.90 ± 0.88 | 89.90 ± 0.88 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |

## oxford_iiit_pet

| Removed component | Full arm | Ablated arm | k | Full | Ablated | Δ | 95% CI of Δ | better | sig. |
|---|---|---|---|---|---|---|---|---|---|
| text_initialization | text_init_sgd | random_init_sgd (r20) | 1 | 74.92 ± 1.90 | 20.72 ± 3.26 | -54.19 | [-57.75, -50.64] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 2 | 58.41 ± 1.40 | 48.16 ± 1.34 | -10.24 | [-11.16, -9.32] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 4 | 69.19 ± 1.30 | 58.45 ± 1.00 | -10.73 | [-11.71, -9.75] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 8 | 74.92 ± 1.24 | 65.54 ± 1.01 | -9.38 | [-10.25, -8.51] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 16 | 78.64 ± 0.80 | 70.15 ± 0.87 | -8.49 | [-10.04, -6.94] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 1 | 88.46 ± 0.33 | 37.62 ± 3.90 | -50.84 | [-55.98, -45.69] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 2 | 88.77 ± 0.28 | 49.42 ± 1.50 | -39.34 | [-41.38, -37.30] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 4 | 89.34 ± 0.72 | 64.44 ± 1.61 | -24.90 | [-26.28, -23.52] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 8 | 89.97 ± 0.34 | 74.10 ± 1.06 | -15.87 | [-16.97, -14.76] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 16 | 90.22 ± 0.34 | 80.50 ± 0.65 | -9.72 | [-10.61, -8.83] | 5/5 | 5/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 1 | 88.46 ± 0.33 | 88.22 ± 0.00 | -0.24 | [-0.66, 0.17] | 4/5 | 0/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 2 | 88.77 ± 0.28 | 88.22 ± 0.00 | -0.55 | [-0.89, -0.20] | 5/5 | 0/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 4 | 89.34 ± 0.72 | 88.22 ± 0.00 | -1.12 | [-2.02, -0.22] | 5/5 | 1/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 8 | 89.97 ± 0.34 | 88.22 ± 0.00 | -1.75 | [-2.17, -1.32] | 5/5 | 4/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 16 | 90.22 ± 0.34 | 88.22 ± 0.00 | -2.00 | [-2.43, -1.58] | 5/5 | 4/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 1 | 88.46 ± 0.33 | 88.46 ± 0.33 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 2 | 88.77 ± 0.28 | 88.77 ± 0.28 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 4 | 89.34 ± 0.72 | 87.58 ± 1.04 | -1.76 | [-2.31, -1.21] | 5/5 | 5/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 8 | 89.97 ± 0.34 | 88.46 ± 0.68 | -1.50 | [-2.02, -0.99] | 5/5 | 4/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 16 | 90.22 ± 0.34 | 90.22 ± 0.34 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt | zero_shot | zero_shot (single_prompt) | 0 | 88.22 ± 0.00 | 84.80 ± 0.00 | -3.42 |  | 1/1 | 1/1 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 1 | 74.92 ± 1.90 | 56.46 ± 1.92 | -18.46 | [-21.54, -15.38] | 5/5 | 5/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 2 | 58.41 ± 1.40 | 58.11 ± 1.42 | -0.30 | [-0.61, 0.02] | 4/5 | 0/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 4 | 69.19 ± 1.30 | 68.68 ± 1.32 | -0.50 | [-0.87, -0.13] | 5/5 | 0/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 8 | 74.92 ± 1.24 | 74.57 ± 1.40 | -0.35 | [-0.72, 0.03] | 5/5 | 0/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 16 | 78.64 ± 0.80 | 78.33 ± 0.70 | -0.31 | [-0.71, 0.09] | 5/5 | 0/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 1 | 88.46 ± 0.33 | 84.99 ± 0.61 | -3.47 | [-4.21, -2.74] | 5/5 | 5/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 2 | 88.77 ± 0.28 | 85.40 ± 0.37 | -3.36 | [-3.95, -2.78] | 5/5 | 5/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 4 | 89.34 ± 0.72 | 85.84 ± 0.43 | -3.50 | [-4.17, -2.84] | 5/5 | 5/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 8 | 89.97 ± 0.34 | 85.45 ± 0.91 | -4.51 | [-5.36, -3.66] | 5/5 | 5/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 16 | 90.22 ± 0.34 | 86.61 ± 0.66 | -3.61 | [-4.38, -2.85] | 5/5 | 5/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 1 | 37.62 ± 3.90 | 37.62 ± 3.90 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 2 | 49.42 ± 1.50 | 49.42 ± 1.50 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 4 | 64.44 ± 1.61 | 64.44 ± 1.61 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 8 | 74.10 ± 1.06 | 74.10 ± 1.06 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 16 | 80.50 ± 0.65 | 80.50 ± 0.65 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |

## cub200

| Removed component | Full arm | Ablated arm | k | Full | Ablated | Δ | 95% CI of Δ | better | sig. |
|---|---|---|---|---|---|---|---|---|---|
| text_initialization | text_init_sgd | random_init_sgd (r20) | 1 | 42.34 ± 1.32 | 21.88 ± 1.57 | -20.46 | [-21.76, -19.15] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 2 | 48.65 ± 0.82 | 26.03 ± 0.99 | -22.62 | [-23.38, -21.85] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 4 | 48.21 ± 1.42 | 38.71 ± 0.46 | -9.50 | [-10.79, -8.21] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 8 | 53.67 ± 0.67 | 44.26 ± 0.74 | -9.41 | [-10.66, -8.16] | 5/5 | 5/5 |
| text_initialization | text_init_sgd | random_init_sgd (r20) | 16 | 56.97 ± 0.67 | 47.92 ± 0.81 | -9.05 | [-10.30, -7.80] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 1 | 54.93 ± 0.56 | 27.85 ± 1.43 | -27.08 | [-28.38, -25.77] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 2 | 57.03 ± 0.43 | 39.34 ± 1.39 | -17.69 | [-18.97, -16.41] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 4 | 61.64 ± 0.40 | 51.96 ± 0.58 | -9.68 | [-10.04, -9.32] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 8 | 66.98 ± 0.37 | 62.40 ± 0.21 | -4.58 | [-5.06, -4.11] | 5/5 | 5/5 |
| mixing_to_few_shot_only | logit_mix | linear_probe (r20) | 16 | 72.19 ± 0.24 | 69.75 ± 0.15 | -2.43 | [-2.64, -2.22] | 5/5 | 5/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 1 | 54.93 ± 0.56 | 53.05 ± 0.00 | -1.87 | [-2.57, -1.18] | 5/5 | 5/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 2 | 57.03 ± 0.43 | 53.05 ± 0.00 | -3.98 | [-4.51, -3.45] | 5/5 | 5/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 4 | 61.64 ± 0.40 | 53.05 ± 0.00 | -8.58 | [-9.08, -8.09] | 5/5 | 5/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 8 | 66.98 ± 0.37 | 53.05 ± 0.00 | -13.93 | [-14.39, -13.47] | 5/5 | 5/5 |
| mixing_to_zero_shot_only | logit_mix | zero_shot (r20) | 16 | 72.19 ± 0.24 | 53.05 ± 0.00 | -19.13 | [-19.42, -18.84] | 5/5 | 5/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 1 | 54.93 ± 0.56 | 54.93 ± 0.56 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 2 | 57.03 ± 0.43 | 57.25 ± 0.88 | +0.22 | [-0.40, 0.83] | 1/5 | 0/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 4 | 61.64 ± 0.40 | 61.64 ± 0.40 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 8 | 66.98 ± 0.37 | 65.76 ± 0.67 | -1.23 | [-1.85, -0.60] | 5/5 | 2/5 |
| alpha_selection | logit_mix | logit_mix (fixed_alpha) | 16 | 72.19 ± 0.24 | 71.27 ± 0.16 | -0.92 | [-1.07, -0.76] | 5/5 | 2/5 |
| starting_prompt | zero_shot | zero_shot (single_prompt) | 0 | 53.05 ± 0.00 | 51.78 ± 0.00 | -1.28 |  | 1/1 | 0/1 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 1 | 42.34 ± 1.32 | 42.34 ± 1.21 | -0.00 | [-0.18, 0.17] | 3/5 | 0/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 2 | 48.65 ± 0.82 | 48.67 ± 1.04 | +0.02 | [-0.30, 0.33] | 2/5 | 0/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 4 | 48.21 ± 1.42 | 48.03 ± 1.21 | -0.18 | [-0.64, 0.28] | 3/5 | 0/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 8 | 53.67 ± 0.67 | 53.43 ± 0.63 | -0.25 | [-0.61, 0.12] | 3/5 | 0/5 |
| starting_prompt | text_init_sgd | text_init_sgd (single_prompt) | 16 | 56.97 ± 0.67 | 56.73 ± 0.50 | -0.24 | [-0.54, 0.07] | 4/5 | 0/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 1 | 54.93 ± 0.56 | 53.55 ± 1.02 | -1.38 | [-2.18, -0.58] | 5/5 | 2/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 2 | 57.03 ± 0.43 | 56.48 ± 0.98 | -0.55 | [-1.26, 0.16] | 4/5 | 0/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 4 | 61.64 ± 0.40 | 60.48 ± 0.33 | -1.16 | [-1.55, -0.76] | 5/5 | 2/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 8 | 66.98 ± 0.37 | 66.24 ± 0.27 | -0.75 | [-1.10, -0.39] | 5/5 | 3/5 |
| starting_prompt | logit_mix | logit_mix (single_prompt) | 16 | 72.19 ± 0.24 | 71.72 ± 0.36 | -0.46 | [-0.73, -0.19] | 5/5 | 1/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 1 | 27.85 ± 1.43 | 27.85 ± 1.43 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 2 | 39.34 ± 1.39 | 39.34 ± 1.39 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 4 | 51.96 ± 0.58 | 51.96 ± 0.58 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 8 | 62.40 ± 0.21 | 62.40 ± 0.21 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |
| starting_prompt_control | linear_probe | linear_probe (single_prompt) | 16 | 69.75 ± 0.15 | 69.75 ± 0.15 | +0.00 | [0.00, 0.00] | 0/5 | 0/5 |

## Validation sensitivity of logit mixing (α × β)

Seed-mean primary metric (%) on the validation partition from the R20 selection run; **bold** = the setting selected for that k. These numbers are selection evidence, not test results.

### cifar10

| k | α | β=1 | β=10 | β=100 |
|---|---|---|---|---|
| 1 | 0 | 89.90 | 89.90 | 89.90 |
| 1 | 0.25 | 89.29 | 90.19 | 89.94 |
| 1 | 0.5 | 83.40 | **90.29** | 90.00 |
| 1 | 0.75 | 74.12 | 89.48 | 90.17 |
| 1 | 1 | 65.62 | 65.62 | 65.62 |
| 2 | 0 | 89.90 | 89.90 | 89.90 |
| 2 | 0.25 | 81.70 | 90.30 | 90.28 |
| 2 | 0.5 | 78.88 | 87.27 | **90.58** |
| 2 | 0.75 | 77.77 | 82.16 | 90.41 |
| 2 | 1 | 77.19 | 77.19 | 77.19 |
| 4 | 0 | 89.90 | 89.90 | 89.90 |
| 4 | 0.25 | 85.60 | 88.92 | **90.98** |
| 4 | 0.5 | 85.18 | 86.89 | 90.84 |
| 4 | 0.75 | 85.03 | 85.64 | 89.08 |
| 4 | 1 | 84.92 | 84.92 | 84.92 |
| 8 | 0 | 89.90 | 89.90 | 89.90 |
| 8 | 0.25 | 89.00 | 91.01 | 91.09 |
| 8 | 0.5 | 88.70 | 89.76 | **91.60** |
| 8 | 0.75 | 88.63 | 89.06 | 91.15 |
| 8 | 1 | 88.59 | 88.59 | 88.59 |
| 16 | 0 | 89.90 | 89.90 | 89.90 |
| 16 | 0.25 | 91.03 | 92.04 | 90.88 |
| 16 | 0.5 | 90.88 | 91.49 | 91.66 |
| 16 | 0.75 | 90.80 | 91.04 | **92.05** |
| 16 | 1 | 90.73 | 90.73 | 90.73 |

### oxford_iiit_pet

| k | α | β=1 | β=10 | β=100 |
|---|---|---|---|---|
| 1 | 0 | 86.40 | 86.40 | 86.40 |
| 1 | 0.25 | 56.91 | 85.47 | 86.67 |
| 1 | 0.5 | 47.35 | 75.29 | **87.34** |
| 1 | 0.75 | 43.12 | 58.23 | 85.90 |
| 1 | 1 | 40.77 | 40.77 | 40.77 |
| 2 | 0 | 86.40 | 86.40 | 86.40 |
| 2 | 0.25 | 64.07 | 85.27 | 86.67 |
| 2 | 0.5 | 57.12 | 76.41 | **87.63** |
| 2 | 0.75 | 54.26 | 64.77 | 86.02 |
| 2 | 1 | 53.23 | 53.23 | 53.23 |
| 4 | 0 | 86.40 | 86.40 | 86.40 |
| 4 | 0.25 | 71.48 | 81.32 | **88.44** |
| 4 | 0.5 | 70.13 | 75.08 | 86.74 |
| 4 | 0.75 | 69.53 | 71.69 | 82.02 |
| 4 | 1 | 69.21 | 69.21 | 69.21 |
| 8 | 0 | 86.40 | 86.40 | 86.40 |
| 8 | 0.25 | 80.77 | 85.23 | **89.15** |
| 8 | 0.5 | 80.17 | 82.61 | 89.02 |
| 8 | 0.75 | 80.01 | 80.82 | 85.72 |
| 8 | 1 | 79.69 | 79.69 | 79.69 |
| 16 | 0 | 86.40 | 86.40 | 86.40 |
| 16 | 0.25 | 86.52 | 89.44 | 89.92 |
| 16 | 0.5 | 86.14 | 87.33 | **90.30** |
| 16 | 0.75 | 85.98 | 86.47 | 89.55 |
| 16 | 1 | 85.93 | 85.93 | 85.93 |

### cub200

| k | α | β=1 | β=10 | β=100 |
|---|---|---|---|---|
| 1 | 0 | 52.83 | 52.83 | 52.83 |
| 1 | 0.25 | 34.73 | 53.40 | 53.60 |
| 1 | 0.5 | 30.10 | 45.57 | **54.37** |
| 1 | 0.75 | 28.23 | 35.77 | 54.13 |
| 1 | 1 | 26.97 | 26.97 | 26.97 |
| 2 | 0 | 52.83 | 52.83 | 52.83 |
| 2 | 0.25 | 40.10 | 49.60 | **56.67** |
| 2 | 0.5 | 39.17 | 43.10 | 56.30 |
| 2 | 0.75 | 38.93 | 40.27 | 50.07 |
| 2 | 1 | 38.67 | 38.67 | 38.67 |
| 4 | 0 | 52.83 | 52.83 | 52.83 |
| 4 | 0.25 | 51.57 | 58.87 | 57.83 |
| 4 | 0.5 | 50.13 | 54.50 | **61.30** |
| 4 | 0.75 | 49.73 | 51.80 | 59.47 |
| 4 | 1 | 49.53 | 49.53 | 49.53 |
| 8 | 0 | 52.83 | 52.83 | 52.83 |
| 8 | 0.25 | 62.10 | 66.23 | 59.93 |
| 8 | 0.5 | 61.53 | 63.93 | 65.30 |
| 8 | 0.75 | 61.20 | 62.17 | **66.57** |
| 8 | 1 | 61.20 | 61.20 | 61.20 |
| 16 | 0 | 52.83 | 52.83 | 52.83 |
| 16 | 0.25 | 69.27 | **71.00** | 62.77 |
| 16 | 0.5 | 69.10 | 70.10 | 69.67 |
| 16 | 0.75 | 68.97 | 69.33 | 70.97 |
| 16 | 1 | 68.97 | 68.97 | 68.97 |

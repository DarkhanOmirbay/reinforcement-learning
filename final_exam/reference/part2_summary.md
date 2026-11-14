# VisuoGrasp results

## Final ground-truth success per configuration

| configuration | seeds | GT success % [95% CI] | CV success % | false-confirmed episodes % | return | steps to 50% eval success (median) | minutes per run |
|---|---|---|---|---|---|---|---|
| SAC, M1 (CV-confirmed, D2), synergy-4 (main) | 5 | 21 [8, 34] | 9 [5, 13] | 3 | 98 | 40,000 (1/5 seeds) | 51 |
| M0 privileged contact | 5 | 23 [13, 32] | 9 [4, 14] | 3 | 159 | not reached | 51 |
| M2 (+ detector probabilities) | 3 | 19 [5, 32] | 11 [0, 27] | 4 | 112 | not reached | 49 |
| M3 (+ ensemble, uncertainty penalty) | 3 | 16 [10, 20] | 9 [5, 15] | 5 | 113 | not reached | 53 |
| K = 1, no hysteresis | 3 | 21 [5, 30] | 3 [0, 5] | 1 | 100 | not reached | 49 |
| K = 5 | 3 | 14 [10, 20] | 9 [5, 15] | 2 | 66 | not reached | 49 |
| TD3 | 3 | 19 [5, 27] | 2 [0, 7] | 0 | 139 | not reached | 45 |
| PPO | 3 | 14 [2, 22] | 13 [2, 25] | 4 | 100 | not reached | 17 |
| 16 joint actions | 3 | 0 [0, 0] | 0 [0, 0] | 0 | -30 | not reached | 46 |
| 2 synergies | 3 | 49 [47, 52] | 49 [48, 50] | 3 | 166 | 20,000 (3/3 seeds) | 45 |
| sparse reward | 3 | 18 [7, 28] | 16 [0, 30] | 2 | 21 | not reached | 68 |
| no contact term | 3 | 28 [15, 37] | 6 [0, 15] | 1 | 119 | not reached | 52 |
| no opposition bonus | 3 | 14 [8, 23] | 3 [0, 5] | 1 | 61 | not reached | 52 |
| all-CV reward | 3 | 20 [8, 27] | 4 [0, 7] | 0 | 99 | not reached | 51 |
| curriculum (large shapes first) | 3 | 17 [3, 37] | 6 [3, 10] | 3 | 105 | 120,000 (1/3 seeds) | 50 |
| level B, M1 | 3 | 32 [15, 47] | 11 [3, 23] | 1 | 229 | 180,000 (1/3 seeds) | 90 |
| level B, M0 | 3 | 27 [18, 43] | 12 [5, 22] | 3 | 194 | 200,000 (1/3 seeds) | 90 |

## Comparisons (difference of mean GT success; exact permutation test over seeds, Holm within each experiment)

| experiment | treatment | reference | difference (pp) | p | p (Holm) |
|---|---|---|---|---|---|
| E2 contact modes (level A) | M0 privileged contact | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | +2 | 0.873 | 1.000 |
| E2 contact modes (level A) | M2 (+ detector probabilities) | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -2 | 0.911 | 1.000 |
| E2 contact modes (level A) | M3 (+ ensemble, uncertainty penalty) | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -5 | 0.607 | 1.000 |
| E2 contact modes (level B) | level B, M0 | level B, M1 | -5 | 0.900 | 0.900 |
| E3 confirmation rule | K = 1, no hysteresis | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -0 | 1.000 | 1.000 |
| E3 confirmation rule | K = 5 | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -7 | 0.607 | 1.000 |
| E5 algorithms | TD3 | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -2 | 0.946 | 1.000 |
| E5 algorithms | PPO | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -7 | 0.589 | 1.000 |
| E6 action spaces | 16 joint actions | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -21 | 0.125 | 0.125 |
| E6 action spaces | 2 synergies | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | +28 | 0.036 | 0.071 |
| E8 reward ablations | sparse reward | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -3 | 0.714 | 1.000 |
| E8 reward ablations | no contact term | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | +7 | 0.589 | 1.000 |
| E8 reward ablations | no opposition bonus | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -7 | 0.625 | 1.000 |
| E8 reward ablations | all-CV reward | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -1 | 0.982 | 1.000 |
| Curriculum | curriculum (large shapes first) | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | -4 | 0.571 | 0.571 |
| Level B vs level A (M1) | level B, M1 | SAC, M1 (CV-confirmed, D2), synergy-4 (main) | +11 | 0.286 | 0.286 |

## E7 generalization (GT success %, mean over seeds [95% CI])

| policy | test1 | test2 | test3_ycb |
|---|---|---|---|
| A_M1 | 14 [3, 28] | 23 [14, 32] | 31 [10, 52] |
| A_M1_syn2 | 22 [17, 29] | 61 [40, 80] | 64 [54, 71] |
| B_M1 | 15 [8, 25] | 21 [8, 32] | 43 [21, 62] |
| A_M0 | 19 [9, 29] | 21 [10, 34] | 44 [27, 59] |
| scripted | 29 [29, 29] | 72 [72, 72] | 71 [71, 71] |

## E9 robustness (GT success %, mean over seeds [95% CI])

| policy | nominal | noise_x2 | light_dim | light_bright | camera_error | mass_x2 | friction_half |
|---|---|---|---|---|---|---|---|
| A_M1 | 25 [10, 41] | 25 [13, 38] | 23 [9, 36] | 27 [13, 42] | 24 [13, 36] | 20 [7, 34] | 23 [9, 38] |
| A_M1_syn2 | 59 [57, 60] | 56 [53, 57] | 56 [53, 57] | 57 [50, 60] | 56 [50, 60] | 41 [33, 50] | 58 [57, 60] |
| scripted | 63 [63, 63] | 63 [63, 63] | 63 [63, 63] | 63 [63, 63] | 63 [63, 63] | 53 [53, 53] | 63 [63, 63] |

## E1 detector benchmark

| condition | detector | precision | recall | F1 raw | F1 confirmed | false-contact rate | AUROC | ECE | delay (frames) |
|---|---|---|---|---|---|---|---|---|---|
| train families | D0 | 0.810 | 0.810 | 0.810 | 0.799 | 0.057 | 0.950 | 0.050 | 1.74 |
| train families | D1 | 0.861 | 0.944 | 0.900 | 0.869 | 0.046 | 0.990 | 0.025 | 1.25 |
| train families | D2 | 0.866 | 0.935 | 0.899 | 0.871 | 0.044 | 0.990 | 0.022 | 1.11 |
| train families | ensemble | 0.873 | 0.927 | 0.899 | 0.866 | 0.041 | 0.989 | 0.016 | 1.16 |
| unseen shapes (test-2) | D0 | 0.812 | 0.888 | 0.849 | 0.829 | 0.066 | 0.980 | 0.042 | 1.47 |
| unseen shapes (test-2) | D1 | 0.857 | 0.888 | 0.873 | 0.859 | 0.048 | 0.982 | 0.028 | 2.02 |
| unseen shapes (test-2) | D2 | 0.845 | 0.905 | 0.874 | 0.843 | 0.054 | 0.980 | 0.037 | 1.03 |
| unseen shapes (test-2) | ensemble | 0.859 | 0.915 | 0.886 | 0.858 | 0.049 | 0.985 | 0.017 | 1.43 |
| unseen lighting | D0 | 0.841 | 0.716 | 0.774 | 0.752 | 0.052 | 0.933 | 0.079 | 1.43 |
| unseen lighting | D1 | 0.871 | 0.914 | 0.892 | 0.875 | 0.053 | 0.986 | 0.016 | 1.69 |
| unseen lighting | D2 | 0.881 | 0.898 | 0.890 | 0.877 | 0.047 | 0.987 | 0.026 | 1.58 |
| unseen lighting | ensemble | 0.894 | 0.875 | 0.885 | 0.868 | 0.040 | 0.985 | 0.021 | 1.62 |
| 2x sensor noise | D0 | 0.368 | 0.878 | 0.519 | 0.541 | 0.370 | 0.801 | 0.281 | 0.68 |
| 2x sensor noise | D1 | 0.613 | 0.933 | 0.740 | 0.751 | 0.145 | 0.952 | 0.096 | 0.92 |
| 2x sensor noise | D2 | 0.662 | 0.913 | 0.767 | 0.763 | 0.115 | 0.965 | 0.077 | 0.78 |
| 2x sensor noise | ensemble | 0.607 | 0.929 | 0.734 | 0.735 | 0.148 | 0.955 | 0.144 | 0.74 |


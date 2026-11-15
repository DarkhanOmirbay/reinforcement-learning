# AnyGrasp: results

## Test grid (100 episodes per seed: 5 x 5 positions x 4 object yaws, hand starts at the centre)

| configuration | seeds | success % [95 % CI] | inner | edge | corner | elongated 45/90° | CV success | false-confirmed episodes |
|---|---|---|---|---|---|---|---|---|
| full RL (SAC, asym. critic + demos + curriculum) | 1 | 11 [5, 17] | 19 | 8 | 0 | 8 | 12 | 4 |
| residual RL on the controller | 1 | 43 [33, 53] | 58 | 38 | 25 | 52 | 39 | 1 |
| scripted controller (vision only) | 1 | 57 [47, 67] | 67 | 50 | 56 | 52 | 48 | 0 |
| scripted controller, no wrist yaw | 1 | 60 [50, 69] | 64 | 56 | 62 | 56 | 50 | 0 |

## Primary comparisons (pre-declared; paired sign-flip test over the shared grid episodes, Holm-corrected)

| comparison | subset (episodes) | difference (points) [95 % CI] | p | p (Holm) |
|---|---|---|---|---|
| full RL (SAC, asym. critic + demos + curriculum) vs scripted controller (vision only) | all test episodes (100) | -46 [-57, -34] | 0.0000 | 0.0000 |
| residual RL on the controller vs scripted controller (vision only) | all test episodes (100) | -14 [-28, +0] | 0.0063 | 0.0127 |
| residual RL on the controller vs full RL (SAC, asym. critic + demos + curriculum) | all test episodes (100) | +32 [+21, +43] | 0.0000 | 0.0000 |
| scripted controller (vision only) vs scripted controller, no wrist yaw | elongated objects at 45/90° (25) | -4 [-32, +24] | 1.0000 | 1.0000 |

## Differences to full RL (effect sizes, 95 % hierarchical bootstrap; paired p unadjusted)

| configuration | overall (points) [95 % CI] | corner | paired p |
|---|---|---|---|
| residual RL on the controller | +32 [+21, +43] | +25 [+6, +44] | 0.0000 |
| scripted controller (vision only) | +46 [+34, +57] | +56 [+31, +81] | 0.0000 |

Part 2 reference (centre placement, hand started above the object): level B (wrist control) 32%, best level A 49%, scripted claw 55%. Ours, inner zone (hand starts at the centre, must reach): 19%; whole table: 11%.

## Success per object family (test grid)

| configuration | box | capsule | cylinder | ellipsoid | sphere | torus |
|---|---|---|---|---|---|---|
| full RL (SAC, asym. critic + demos + curriculum) | 25 | 0 | 25 | 6 | 6 | 6 |
| residual RL on the controller | 81 | 6 | 44 | 61 | 61 | 0 |
| scripted controller (vision only) | 94 | 6 | 81 | 56 | 94 | 6 |
| scripted controller, no wrist yaw | 100 | 6 | 88 | 61 | 100 | 0 |

## Outcome categories (share of test episodes, %)

| configuration | success | never reached | pushed | off table | no grasp | not lifted | dropped |
|---|---|---|---|---|---|---|---|
| full RL (SAC, asym. critic + demos + curriculum) | 11 | 11 | 5 | 46 | 0 | 16 | 11 |
| residual RL on the controller | 43 | 1 | 1 | 28 | 0 | 13 | 14 |
| scripted controller (vision only) | 57 | 1 | 2 | 26 | 0 | 9 | 5 |
| scripted controller, no wrist yaw | 60 | 1 | 2 | 21 | 0 | 10 | 6 |

## E7 generalisation and E9 robustness (ground-truth success %, 40 episodes per condition, uniform placements)

| policy | test1 | test2 | test3_ycb | nominal | noise_x2 | light_dim | light_bright | hand_cam_error | top_cam_error | top_cam_error_large | mass_x2 | friction_half | random_start |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full RL (SAC, asym. critic + demos + curriculum) | 10 [2, 20] | 15 [5, 28] | 25 [12, 38] | 12 [2, 22] | 15 [5, 28] | 18 [8, 30] | 12 [2, 22] | 18 [8, 30] | 12 [2, 22] | 20 [8, 32] | 10 [2, 20] | 15 [5, 28] | 8 [0, 18] |
| scripted controller (vision only) | 40 [25, 55] | 45 [30, 60] | 82 [70, 92] | 65 [50, 80] | 50 [35, 65] | 55 [40, 70] | 57 [42, 72] | 60 [45, 75] | 57 [42, 72] | 60 [45, 75] | 52 [38, 68] | 60 [45, 75] | 60 [45, 75] |

## E4 exploitation (over all E7/E9 episodes)

| policy | false-confirmed episodes (CV success without real success) | false-confirmed frames |
|---|---|---|
| full RL (SAC, asym. critic + demos + curriculum) | 2.9% | 14.0% |
| scripted controller (vision only) | 1.7% | 9.1% |

## Perception benchmark (G0): scripted controller and perception (100-episode test grid, HOME start)

Scripted reach-and-grasp: **57%** ground-truth success (inner 67%, edge 50%, corner 56%); per object yaw 0°: 64%, 135°: 48%, 45°: 56%, 90°: 60%.
Per family: box 94%, capsule 6%, cylinder 81%, ellipsoid 56%, sphere 94%, torus 6%.
Outcomes: dropped 5, never_reached 1, not_lifted 9, off_table 26, pushed 2, success 57.

Localisation (x, y): median error 2.4 mm at t = 0, 5.0 mm while hovering; narrow-axis error 0.2° (elongated objects).

| detector (confirmed contact) | inner F1 | edge F1 | corner F1 | all: precision | recall | F1 |
|---|---|---|---|---|---|---|
| D0 | 0.770 | 0.735 | 0.741 | 0.815 | 0.694 | 0.750 |
| D2 (run) | 0.903 | 0.871 | 0.891 | 0.889 | 0.883 | 0.886 |
| D2 Part 2 (old) | 0.903 | 0.871 | 0.891 | 0.889 | 0.883 | 0.886 |

Rotation (scripted controller without turning the wrist): 60% overall; elongated objects at 45 and 90 degrees 56% without yaw vs 52% with yaw (25 episodes).

G0 checks:
- PASS: scripted success >= 40 %
- PASS: corner within 15 points of inner
- PASS: localisation (x, y) < 1 cm at t = 0
- PASS: localisation (x, y) < 1 cm while hovering
- PASS: narrow axis < 15 degrees
- PASS: detector F1 >= 0.85 in every zone

G0 verdict: PASS

Training speed (steps/s per run): 1 in parallel: 60.4, 8 in parallel: 39.2

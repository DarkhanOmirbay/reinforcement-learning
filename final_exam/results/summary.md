# AnyGrasp: results

## Test grid (100 episodes per seed: 5 x 5 positions x 4 object yaws, hand starts at the centre)

| configuration | seeds | success % [95 % CI] | inner | edge | corner | elongated 45/90° | CV success | force-confirmed success | false-confirmed episodes |
|---|---|---|---|---|---|---|---|---|---|
| residual RL + force-sensor grasp confirmation | 1 | 37 [27, 46] | 53 | 27 | 31 | 32 | 37 | 40 | 5 |
| full RL (SAC, asym. critic + demos + curriculum) | 1 | 11 [5, 17] | 19 | 8 | 0 | 8 | 12 | - | 4 |
| residual RL on the controller | 1 | 43 [33, 53] | 58 | 38 | 25 | 52 | 39 | - | 1 |
| scripted controller (CV contact + force-confirmed grasp) | 1 | 61 [51, 70] | 67 | 54 | 69 | 52 | 45 | 59 | 0 |
| scripted controller, no wrist yaw | 1 | 60 [50, 69] | 61 | 58 | 62 | 56 | 50 | 59 | 0 |

## Primary comparisons (pre-declared; paired sign-flip test over the shared grid episodes, Holm-corrected)

| comparison | subset (episodes) | difference (points) [95 % CI] | p | p (Holm) |
|---|---|---|---|---|
| residual RL + force-sensor grasp confirmation vs scripted controller (CV contact + force-confirmed grasp) | all test episodes (100) | -24 [-37, -10] | 0.0000 | 0.0000 |
| residual RL + force-sensor grasp confirmation vs full RL (SAC, asym. critic + demos + curriculum) | all test episodes (100) | +26 [+15, +37] | 0.0000 | 0.0000 |
| full RL (SAC, asym. critic + demos + curriculum) vs scripted controller (CV contact + force-confirmed grasp) | all test episodes (100) | -50 [-61, -38] | 0.0000 | 0.0000 |
| residual RL on the controller vs scripted controller (CV contact + force-confirmed grasp) | all test episodes (100) | -18 [-31, -4] | 0.0010 | 0.0020 |
| residual RL on the controller vs full RL (SAC, asym. critic + demos + curriculum) | all test episodes (100) | +32 [+21, +43] | 0.0000 | 0.0000 |
| scripted controller (CV contact + force-confirmed grasp) vs scripted controller, no wrist yaw | elongated objects at 45/90° (25) | -4 [-32, +24] | 1.0000 | 1.0000 |

## Differences to full RL (effect sizes, 95 % hierarchical bootstrap; paired p unadjusted)

| configuration | overall (points) [95 % CI] | corner | paired p |
|---|---|---|---|
| residual RL on the controller | +32 [+21, +43] | +25 [+6, +44] | 0.0000 |
| scripted controller (CV contact + force-confirmed grasp) | +50 [+39, +61] | +69 [+44, +88] | 0.0000 |

Part 2 reference (centre placement, hand started above the object): level B (wrist control) 32%, best level A 49%, scripted claw 55%. Here (hand starts at the centre, must reach), inner zone / whole table: residual RL + force-sensor grasp confirmation 53 / 37%; full RL (SAC, asym. critic + demos + curriculum) 19 / 11%; residual RL on the controller 58 / 43%; scripted controller (CV contact + force-confirmed grasp) 67 / 61%; scripted controller, no wrist yaw 61 / 60%.

## Success per object family (test grid)

| configuration | box | capsule | cylinder | ellipsoid | sphere | torus |
|---|---|---|---|---|---|---|
| residual RL + force-sensor grasp confirmation | 56 | 6 | 56 | 39 | 56 | 6 |
| full RL (SAC, asym. critic + demos + curriculum) | 25 | 0 | 25 | 6 | 6 | 6 |
| residual RL on the controller | 81 | 6 | 44 | 61 | 61 | 0 |
| scripted controller (CV contact + force-confirmed grasp) | 94 | 6 | 81 | 61 | 100 | 19 |
| scripted controller, no wrist yaw | 100 | 6 | 88 | 61 | 100 | 0 |

## Outcome categories (share of test episodes, %)

| configuration | success | never reached | pushed | off table | no grasp | not lifted | dropped |
|---|---|---|---|---|---|---|---|
| residual RL + force-sensor grasp confirmation | 37 | 0 | 3 | 34 | 0 | 12 | 14 |
| full RL (SAC, asym. critic + demos + curriculum) | 11 | 11 | 5 | 46 | 0 | 16 | 11 |
| residual RL on the controller | 43 | 1 | 1 | 28 | 0 | 13 | 14 |
| scripted controller (CV contact + force-confirmed grasp) | 61 | 1 | 2 | 25 | 0 | 9 | 2 |
| scripted controller, no wrist yaw | 60 | 1 | 2 | 20 | 0 | 10 | 7 |

## Grasp confirmation: CV and force sensors (every decision of the test episodes, against ground truth: thumb and a finger holding the object)

| policy | CV: precision / recall / F1 | force sensors: precision / recall / F1 | CV and force: precision / recall / F1 | force-confirmed vs true success (both / true only / force only) |
|---|---|---|---|---|
| residual RL + force-sensor grasp confirmation | 0.89 / 0.89 / 0.89 | 0.78 / 0.97 / 0.87 | 0.95 / 0.88 / 0.91 | 36 / 1 / 4 |
| scripted controller (CV contact + force-confirmed grasp) | 0.95 / 0.86 / 0.91 | 0.91 / 0.98 / 0.94 | 0.98 / 0.86 / 0.92 | 59 / 2 / 0 |
| scripted controller, no wrist yaw | 0.95 / 0.91 / 0.93 | 0.89 / 0.98 / 0.93 | 0.97 / 0.91 / 0.94 | 58 / 2 / 1 |

## E7 generalisation and E9 robustness (ground-truth success %, 40 episodes per condition, uniform placements)

| policy | test1 | test2 | test3_ycb | nominal | noise_x2 | light_dim | light_bright | hand_cam_error | top_cam_error | top_cam_error_large | mass_x2 | friction_half | random_start |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full RL (SAC, asym. critic + demos + curriculum) | 10 [2, 20] | 15 [5, 28] | 25 [12, 38] | 12 [2, 22] | 15 [5, 28] | 18 [8, 30] | 12 [2, 22] | 18 [8, 30] | 12 [2, 22] | 20 [8, 32] | 10 [2, 20] | 15 [5, 28] | 8 [0, 18] |
| scripted controller (CV contact + force-confirmed grasp) | 40 [25, 55] | 45 [30, 60] | 82 [70, 92] | 65 [50, 80] | 50 [35, 65] | 55 [40, 70] | 57 [42, 72] | 60 [45, 75] | 57 [42, 72] | 60 [45, 75] | 52 [38, 68] | 60 [45, 75] | 60 [45, 75] |

## E4 exploitation (over all E7/E9 episodes)

| policy | false-confirmed episodes (CV success without real success) | false-confirmed frames |
|---|---|---|
| full RL (SAC, asym. critic + demos + curriculum) | 2.9% | 14.0% |
| scripted controller (CV contact + force-confirmed grasp) | 1.7% | 9.1% |

## Perception benchmark (G0): scripted controller and perception (100-episode test grid, HOME start)

Scripted reach-and-grasp: **61%** ground-truth success (inner 67%, edge 54%, corner 69%); per object yaw 0°: 56%, 135°: 68%, 45°: 60%, 90°: 60%.
Per family: box 94%, capsule 6%, cylinder 81%, ellipsoid 61%, sphere 100%, torus 19%.
Outcomes: dropped 2, never_reached 1, not_lifted 9, off_table 25, pushed 2, success 61.

Grasp confirmation (thumb + at least one finger holding the object, every decision; against ground truth):

| confirmed by | precision | recall | F1 |
|---|---|---|---|
| CV (D2 + confirmation) | 0.952 | 0.865 | 0.906 |
| fingertip force sensors | 0.910 | 0.979 | 0.943 |
| CV and force sensors | 0.984 | 0.859 | 0.917 |

Force-confirmed success (force sensors feel the grasp and the wrist feels the weight for 3 s): 59% against 61% ground truth (both 59, ground truth only 2, force only 0 episodes).

Localisation (x, y): median error 2.4 mm at t = 0, 5.0 mm while hovering; narrow-axis error 0.2° (elongated objects).

| detector (confirmed contact) | inner F1 | edge F1 | corner F1 | all: precision | recall | F1 |
|---|---|---|---|---|---|---|
| D0 | 0.788 | 0.745 | 0.717 | 0.840 | 0.689 | 0.757 |
| D2 (run) | 0.898 | 0.862 | 0.889 | 0.907 | 0.856 | 0.881 |
| D2 Part 2 (old) | 0.898 | 0.862 | 0.889 | 0.907 | 0.856 | 0.881 |

Rotation (scripted controller without turning the wrist): 60% overall; elongated objects at 45 and 90 degrees 56% without yaw vs 52% with yaw (25 episodes).

G0 checks:
- PASS: scripted success >= 40 %
- PASS: corner within 15 points of inner
- PASS: localisation (x, y) < 1 cm at t = 0
- PASS: localisation (x, y) < 1 cm while hovering
- PASS: narrow axis < 15 degrees
- PASS: detector F1 >= 0.85 in every zone
- PASS: force-sensor grasp confirmation F1 >= 0.85
- PASS: force-confirmed success agrees with ground truth in >= 90 % of episodes

G0 verdict: PASS

Training speed (steps/s per run): 1 in parallel: 60.4, 8 in parallel: 39.2

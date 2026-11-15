## G0: scripted controller and perception (100-episode test grid, HOME start)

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
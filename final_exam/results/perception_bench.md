## G0: scripted controller and perception (100-episode test grid, HOME start)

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
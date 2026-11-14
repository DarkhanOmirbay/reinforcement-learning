# VisuoGrasp-Anywhere (final exam)

This continues Project 2 part 2 ([VisuoGrasp](../Project%202%202nd%20half%20(In%20group%20by%203%20person)/)), with
**Darkhan Omirbay and Beknur Yerzhanov**.

At the defense the professor asked for two things:

- the agent must grasp objects **anywhere on the table** (edges, corners, any angle), not only in the middle;
- the project must improve overall.

This folder does both and leaves the Part 2 folder unchanged.

## What is new

| | Part 2 | Final exam |
|---|---|---|
| Object placement | table centre ±2 cm | uniform over the whole 90 × 90 cm table, any yaw |
| Hand start | right above the object | table centre at evaluation; anywhere in training |
| Wrist | 3 slides, ±15 cm around the start | 3 slides over the whole table + **yaw about the pinch point** |
| Cameras | palm; side camera aimed at the true object | palm; **side camera on the wrist**; **overhead camera** (2.2 m, whole table) |
| Lighting | 2 spotlights at the centre (corners about half as bright) | 2 directional lights, no clipping from 0.4× to 1.8× |
| Object estimate | median of the object points | tracker: overhead / close-up fusion, narrow axis (min-width sweep) |
| Baseline | scripted claw grasp (hand placed above the object) | vision-only scripted **reach-and-grasp controller** |
| Learning | SAC, 10 demos (level B: never successful) | **asymmetric SAC** + 100 demos in their own buffer + reach curriculum + potential-based shaping; **residual SAC** |
| Training | 120k–200k steps, restarts from 0 | 500k steps, **resumes** from 50k-step checkpoints |
| Evaluation | 60 test episodes | fixed **100-episode grid** over the table + E7/E9 with uniform placements |

Measured before any RL training (G0, 100-episode test grid):

- **Scripted controller:** 57% success, with no loss in the corners (inner 67%, edge 50%, corner 56%).
- **Object localisation:** median error 2.4 mm.
- **Narrow-axis estimate:** median error 0.2°.
- **Part 2's D2 contact detector:** F1 0.87–0.90 in every zone.
- **Training speed:** 39 steps/s per run with 8 runs in parallel.

## How to run

Open `train_final.ipynb` from this folder (kernel: the repo's `.venv`) and run the cells in order. Each long cell:

- shows a live dashboard;
- keeps the Mac awake;
- can be stopped and resumed (interrupted runs continue from their last checkpoint).

| Cell | What | Time in `max` mode |
|---|---|---|
| 1–2 | tests (16), speed test | 5 min |
| 3 | contact detectors: data over the whole table + D1/D2 training | 35 min |
| 4 | G0: perception benchmark + scripted baseline | 2 min |
| 5–6 | S0: 6 pilots, then the go/no-go decision (`decision.json`) | 1.2 h |
| 7–10 | S1–S4: 32 runs × 500k steps | 4 × 4.5 h |
| 11 | evaluation E7 / E9 / E4 | 1.2 h |
| 12–14 | analysis, videos, report | 10 min |

You can also run the steps from a terminal:

```bash
python tests/run_tests.py
python -m anygrasp.run_experiments --stages S1 --workers 8
python -m anygrasp.evaluate_runs --workers 8
python -m anygrasp.analysis
python -m anygrasp.media --figures --scripted --videos
```

## Layout

| Path | Contents |
|---|---|
| `anygrasp/` | the package |
| `tests/` | `test_anygrasp.py` (pytest-compatible) and `run_tests.py` (no pytest needed) |
| `models/` | `d1_old.pt`, `d2_old.pt` (Part 2), then `d1.pt`, `d2.pt`, `d2_fixed.pt` after cell 3 |
| `reference/` | Part 2's results and report (quoted in the new report) |
| `report/report.tex` | the combined paper-style report; results sections are filled in after the stages |
| `runs/`, `results/`, `figures/`, `videos/` | written by the notebook |

Modules in `anygrasp/`:

| Module | Role |
|---|---|
| `scene.py` | 4-DoF wrist, cameras, lights |
| `placement.py` | placement, zones, test grid, curriculum |
| `localize.py` | object tracker and true footprint geometry |
| `env.py` | environment: observation, privileged critic state, reward |
| `controller.py` | scripted reach-and-grasp controller and residual policy |
| `agents.py` | asymmetric SAC |
| `train.py` | training loop: demos, curriculum, residual RL, resume |
| `experiments.py` | the 32 runs and 6 pilots, stages |
| `run_experiments.py`, `dashboard.py` | parallel runner and live dashboards |
| `dataset.py`, `train_detectors.py` | contact detectors |
| `perception_bench.py`, `speedtest.py` | G0 checks |
| `pilots.py` | go/no-go decision |
| `evaluate_runs.py` | E7/E9/E4 |
| `analysis.py` | tables, statistics, figures |
| `media.py` | videos and figures |

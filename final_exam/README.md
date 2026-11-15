# VisuoGrasp-Anywhere (final exam)

This continues Project 2 part 2 ([VisuoGrasp](../Project%202%202nd%20half%20(In%20group%20by%203%20person)/)), with
**Darkhan Omirbay and Beknur Yerzhanov**.

At the defense the professor asked that the agent grasp objects **anywhere on the table** (near edges, in corners,
at any angle), not only in the middle. We keep Part 2's agent (SAC with two finger synergies, contact confirmed by
vision with Part 2's D2 detector) and make it work over the whole table. The Part 2 folder is unchanged.

**Experiments:** two training runs, full RL (500k steps) and residual RL on the scripted controller (250k steps),
tested on a fixed grid of 100 episodes over the whole table and compared with the scripted controller and Part 2.

## What changed against Part 2

| | Part 2 | Final exam |
|---|---|---|
| Object placement | table centre ±2 cm | uniform over the whole 90 × 90 cm table, any angle |
| Hand start | right above the object | table centre at test time; anywhere in training |
| Wrist | 3 slides, ±15 cm around the start | 3 slides over the whole table + **yaw about the pinch point** |
| Cameras | palm; side camera aimed at the true object | palm; **side camera on the wrist**; **overhead camera** (2.2 m, whole table) |
| Lighting | 2 spotlights at the centre (corners about half as bright) | 2 directional lights, no clipping from 0.4× to 1.8× |
| Object estimate | median of the object points | tracker: overhead / close-up fusion, object orientation (min-width sweep) |
| Agent | SAC, 2 synergies, D2 contact | the same, plus wrist actions; demonstrations in their own buffer, reach curriculum, asymmetric critic |
| Training | restarts from 0 after an interruption | resumes from 50k-step checkpoints |
| Test | 60 episodes at the centre | 100-episode grid over the whole table |

## Results (100-episode test grid over the whole table, hand starting at the centre)

| Policy | Training | All | Inner | Edge | Corner |
|---|---|---|---|---|---|
| Scripted reach-and-grasp controller (vision only) | none | **57%** | 67% | 50% | **56%** |
| Residual RL (SAC corrections on the controller) | 250k steps, 1.5 h | 43% | 58% | 38% | 25% |
| Full RL (Part 2's SAC, learns everything) | 500k steps, 2.9 h | 11% | 19% | 8% | 0% |

- The redesigned system grasps anywhere: the controller is as good in the corners as in the middle, at Part 2's
  level (55% with centred objects).
- Full RL learned nearby grasps (about 30% during training), then its critic diverged and it collapsed.
- Residual RL was stable and far better than full RL, but its corrections made lifts less secure: it did not beat
  the controller.
- Turning the wrist did not help on these compact objects: the controller without yaw scores 60%.

Details: `report/report.pdf`, `results/summary.md`, videos in `videos/`.

**Measured before training** (100-episode test grid):

- **Scripted controller:** 57% success, with no loss in the corners (inner 67%, edge 50%, corner 56%).
- **Object localisation:** median error 2.4 mm.
- **Orientation estimate:** median error 0.2°.
- **Part 2's D2 detector:** F1 0.87–0.90 in every zone, without retraining.

## How to run

Open `train_final.ipynb` from this folder (kernel: the repo's `.venv`) and run the cells in order.

| Cell | What | Time |
|---|---|---|
| 1 | tests (16) | 20 s |
| 2 | check before training: scripted controller + perception on the test grid | 1 min |
| 3 | **training run 1: full RL** (live dashboard; stop and resume any time) | about 2.9 h |
| 3b | **training run 2: residual RL** on the controller | about 1.5 h |
| 4–6 | results, videos, report | 10 min |
| optional | unseen objects and robustness (testing only) | 25 min |

From a terminal:

```bash
python tests/run_tests.py
python -m anygrasp.perception_bench --workers 8
python -m anygrasp.train --config main --seed 0 --out runs/main/seed0
python -m anygrasp.analysis
python -m anygrasp.media --figures --scripted --videos
```

## Layout

| Path | Contents |
|---|---|
| `anygrasp/` | the package |
| `tests/` | `test_anygrasp.py` (pytest-compatible) and `run_tests.py` (no pytest needed) |
| `models/` | `d1_old.pt`, `d2_old.pt` (Part 2's detectors; the agent uses D2) |
| `reference/` | Part 2's results and report (quoted in the new report) |
| `report/report.tex` | the combined paper-style report; results are filled in after the run |
| `runs/`, `results/`, `figures/`, `videos/` | written by the notebook |

Modules in `anygrasp/`:

| Module | Role |
|---|---|
| `scene.py` | 4-DoF wrist, cameras, lights |
| `placement.py` | placement, zones, test grid, curriculum |
| `localize.py` | object tracker and true footprint geometry |
| `env.py` | environment: observation, privileged critic state, reward |
| `controller.py` | scripted reach-and-grasp controller |
| `agents.py` | SAC with an asymmetric critic and a demonstration buffer |
| `train.py` | training loop: demos, curriculum, validation, resume, test grid |
| `experiments.py` | the configuration |
| `run_experiments.py`, `dashboard.py` | runner and live dashboard |
| `perception_bench.py` | check before training |
| `evaluate_runs.py` | optional: unseen objects and robustness |
| `analysis.py` | tables, statistics, figures |
| `media.py` | videos and figures |

`dataset.py`, `train_detectors.py`, `speedtest.py` and the residual-RL option are kept but not part of the experiment.

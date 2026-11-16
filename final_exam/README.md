# VisuoGrasp-Anywhere (final exam)

This continues Project 2 part 2 ([VisuoGrasp](../Project%202%202nd%20half%20(In%20group%20by%203%20person)/)), with
**Darkhan Omirbay and Beknur Yerzhanov**.

The professor's task ([`desc_official.txt`](desc_official.txt)): *"grasp objects at any place; contact confirmed with
CV; grasping with DRL; grasp confirmation with a force sensor."* We keep Part 2's agent (SAC with two finger
synergies, contact confirmed by Part 2's D2 vision detector), make the hand reach and see the whole table, and add
force sensors on the fingertips and in the wrist. The Part 2 folder is unchanged.

**Experiments:** three training runs, tested on a fixed grid of 100 episodes over the whole table and compared with
the scripted controller and Part 2:
- full RL (500k steps);
- residual RL on the scripted controller (250k steps);
- the final agent, residual RL with force-confirmed grasps (200k steps).

## What changed against Part 2

| | Part 2 | Final exam |
|---|---|---|
| Object placement | table centre ±2 cm | uniform over the whole 90 × 90 cm table, any angle |
| Hand start | right above the object | table centre at test time; anywhere in training |
| Wrist | 3 slides, ±15 cm around the start | 3 slides over the whole table + **yaw about the pinch point** |
| Cameras | palm; side camera aimed at the true object | palm; **side camera on the wrist**; **overhead camera** (2.2 m, whole table) |
| Lighting | 2 spotlights at the centre (corners about half as bright) | 2 directional lights, no clipping from 0.4× to 1.8× |
| Force sensing | none | **touch sensor on every fingertip, force sensor in the wrist** |
| Confirmation | contact by CV | contact by CV; **grasp and hold by the force sensors** |
| Object estimate | median of the object points | tracker: overhead / close-up fusion, object orientation (min-width sweep) |
| Agent | SAC, 2 synergies, D2 contact | the same, plus wrist actions; demonstrations in their own buffer, reach curriculum, asymmetric critic |
| Training | restarts from 0 after an interruption | resumes from 50k-step checkpoints |
| Test | 60 episodes at the centre | 100-episode grid over the whole table |

## Results (100-episode test grid over the whole table, hand starting at the centre)

| Policy | Training | All | Inner | Edge | Corner |
|---|---|---|---|---|---|
| Scripted reach-and-grasp controller (vision + force) | none | **61%** | 67% | 54% | **69%** |
| Scripted controller, vision only | none | 57% | 67% | 50% | 56% |
| Residual RL (SAC corrections ±0.5 on the controller) | 250k steps, 1.5 h | 43% | 58% | 38% | 25% |
| Final agent: residual RL + force (±0.2) | 200k steps, 1.1 h | 37% | 53% | 27% | 31% |
| Full RL (Part 2's SAC, learns everything) | 500k steps, 2.9 h | 11% | 19% | 8% | 0% |

Against the professor's four requirements:

| Requirement | Result |
|---|---|
| **Any place** | Done. The controller is as good in the corners (69%) as in the middle (67%), above Part 2's 55% with centred objects. |
| **Contact by CV** | Done. Part 2's D2 detector works everywhere on the table (F1 0.87–0.90 in every zone). |
| **Grasp by force sensor** | Done. The fingertip sensors confirm grasps (F1 0.94, better than vision's 0.91). The wrist weighs a held object to 0.004 N. The robot's force-confirmed success matches the truth in 98% of episodes, and the force check halved dropped objects. |
| **Grasping with DRL** | Partly. All three SAC agents grasp over the whole table, and the residual agents reach the corners, but none beats the hand-designed controller. |

Why the DRL agents fall short:
- Full RL learned nearby grasps (about 30%), then its critic diverged and it collapsed.
- The residual agents were stable, but their corrections disturbed the controller's squeeze and lift.

Turning the wrist did not help on these compact objects: the controller without yaw scores 60%.

Details: `report/report.pdf`, `results/summary.md`, videos in `videos/`.

**Perception and force** (100-episode test grid, no training):

- **Object localisation:** median error 2.4 mm.
- **Orientation estimate:** median error 0.2°.
- **Part 2's D2 detector:** F1 0.87–0.90 in every zone, without retraining.
- **Fingertip force sensors:** grasp confirmation F1 0.94.
- **Wrist weight measurement:** error 0.004 N (0.3%).

## Live demo (Streamlit, local)

```bash
streamlit run final_exam/app.py        # Streamlit is installed in the repo's .venv
```

- **exp1:** grasp anywhere (Darkhan). Pick an object, its position on the table, its angle and the agent (controller,
  final DRL agent, residual RL, full RL). It simulates the episode and shows the video with the fingertip forces, the
  wrist load and the force-confirmed success.
- **exp2:** pick and place anywhere (Beknur). It runs his trained policy and scripted baseline on any route, and has
  his 3-joint arm explorer. It needs his files in `final_exam/beknur/` (`code/VisuoGrasp_Part2/` from
  `VisuoGrasp_v2.zip` and `outputs/` from his Drive folder); these are not in git because they are large.

The report has the second experiment as Section "Experiment 2" with a side-by-side table.

## How to run

Open `train_final.ipynb` from this folder (kernel: the repo's `.venv`) and run the cells in order.

| Cell | What | Time |
|---|---|---|
| 1 | tests (16) | 20 s |
| 2 | check before training: scripted controller + perception on the test grid | 1 min |
| 3 | **training run 1: full RL** (live dashboard; stop and resume any time) | about 2.9 h |
| 3b | **training run 2: residual RL** on the controller | about 1.5 h |
| 3c | **training run 3: final agent**, residual RL with force-confirmed grasps | about 1.1 h |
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

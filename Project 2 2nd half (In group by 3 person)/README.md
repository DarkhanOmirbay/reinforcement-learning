# VisuoGrasp: deep RL grasping with vision-confirmed contact (Project 2, Part 2)

Track M (MuJoCo 3.17, Python). A 16-DoF Allegro hand with a palm RGB-D camera and a side camera grasps procedural
objects and YCB objects; the contact signal used by the RL agent comes from a vision-based detector, simulator contact
is used only for detector labels and the final ground-truth evaluation. The brief is
`VisuoGrasp_DRL_Grasping_Project_Instructions.pdf`.

**Read first:** `report/report.pdf` (paper-style report) and `VisuoGrasp_Study_Guide.pdf` (theory and how everything
was built). Results tables: `results/summary.md`.

## Results (all 55 runs, 17 configurations)

| | Ground-truth success (test, mean over seeds) |
|---|---|
| scripted claw grasp (reference) | 55% |
| **SAC, CV-confirmed contact (D2), 2 synergies** | **49%** (3 seeds: 52, 47, 50; CV success also 49%) |
| SAC, level B (agent also moves the wrist), M1 / M0 | 32% / 27% |
| SAC, main configuration (M1, 4 synergies) / privileged contact M0 | 21% / 23% |
| TD3 / PPO | 19% / 14% |
| 16 joint actions | 0% |
| reward ablations, curriculum, M2, M3, confirmation K = 1 / 5 | 14-28%, none significantly different from the main configuration |

E1 detector benchmark: learned detector D2 reaches F1 0.90 on training shapes and 0.87 on unseen shapes (geometric D0:
0.81 / 0.85) and is robust to unseen lighting. No sign of detector exploitation (0-5% false-confirmed episodes).
Full tables with confidence intervals and tests: `results/summary.md`; the paper-style report: `report/report.pdf`.

## Running the experiments (from the notebook)

Open `run_local.ipynb` in this folder and run the cells top to bottom. Each stage trains in the background with a
live dashboard (progress, speed, time left, evaluation success); stopping a cell and running it again resumes.

| Stage | Experiments | Runs |
|---|---|---|
| S1 | main result: SAC with CV-confirmed contact (M1, detector D2) vs privileged contact (M0), level A, 5 seeds | 10 |
| S2 | E2/E3: contact modes M2 and M3, confirmation K = 1 and K = 5 | 12 |
| S3 | E5/E6: TD3 and PPO; 16 joint actions and 2 synergies | 12 |
| S4 | E8: sparse reward, no contact term, no opposition bonus, all-CV reward; curriculum | 15 |
| S5 | level B (agent also moves the wrist), M1 vs M0 | 6 |
| Evaluation | E7 generalization (test-1, test-2, YCB test-3), E9 robustness, scripted reference | - |

Trained detectors are in `models/`; finished runs (configuration, learning curves, final evaluation, best
checkpoint) are in `runs/<configuration>/seed<k>/`.

## Layout

```
visuograsp/
  objects.py        procedural object families (train / test-1 / test-2), saturated colours for segmentation
  scene.py          MJCF: table, Allegro hand (Menagerie) palm-down on a 3-DoF wrist, palm + side cameras, object
  perception.py     cameras (one renderer), colour mask, back-projection, D0 detector, confirmation, GT labels
  env.py            VisuoGraspEnv: levels A/B, modes M0-M3, joint or synergy actions, reward, success
  scripted.py       scripted claw grasp (milestone M1 baseline, detector data source)
  dataset.py        contact datasets: scalar (data/contacts_draft.npz) and image patches for D1/D2 (--patches)
  detectors.py      D1 CNN patch classifier and D2 temporal detector (features shared by data, training and env)
  train_detectors.py  trains D1 and D2 -> models/d1.pt, models/d2.pt
  e1_benchmark.py   E1: D0, D1, D2 and their ensemble on full rollouts under four conditions
  ycb.py            test-3: 12 YCB objects (python -m visuograsp.ycb --download)
  vec.py            subprocess vector environment for PPO
  experiments.py    every training configuration and the stages S1-S5
  run_experiments.py  runs a stage in parallel processes (resumable)
  dashboard.py      live dashboard used by run_local.ipynb
  evaluate_runs.py  E7 / E9 evaluation of trained policies and the scripted reference
  analysis.py       tables, bootstrap CIs, permutation tests (Holm), figures -> results/summary.md
  detector_eval.py  D0 metrics (P/R/F1, AUROC, ECE, delay, by family / visibility, K sweep)
  agents.py         SAC and TD3 (ported from our Part 1 implementations) and PPO
  train.py          training loop with progress/ETA logging and ground-truth evaluation
  evaluate.py       per-family evaluation of the scripted claw grasp (train / test-1 / test-2)
  media.py          figures and videos
  gripper_variant.py  Robotiq 2F-85 parallel-jaw variant with the same cameras, objects and detector
assets/menagerie/   Wonik Allegro hand and Robotiq 2F-85 from MuJoCo Menagerie (BSD), see SOURCE.txt
assets/ycb/         12 YCB meshes (CC BY 4.0), see SOURCE.txt
pilots/             tuning pilots (action parameterization, learning rate, reward scale)
tests/              pytest suite
```

## Reproduce (from this folder, with the repository's uv environment)

```bash
PY=../.venv/bin/python
$PY -m visuograsp.ycb --download                                   # YCB meshes (already included in assets/ycb)
$PY -m visuograsp.dataset --patches                                # D1/D2 patch dataset, ~7 min, 242 MB
$PY -m visuograsp.train_detectors --epochs 12                      # models/d1.pt, models/d2.pt, ~5 min
$PY -m visuograsp.e1_benchmark --episodes 3                        # E1, ~2 min
$PY -m visuograsp.run_experiments --stage S1 --workers 8           # or run the stages from run_local.ipynb
$PY -m visuograsp.evaluate_runs --workers 7                        # E7 / E9
$PY -m visuograsp.analysis                                         # results/summary.md and figures
$PY -m visuograsp.train --config A_M1_syn2 --seed 0 --out runs/test   # one run (~50 min)
$PY -m visuograsp.media --policy runs/A_M1_syn2/seed0              # videos of a trained policy
uv run --project .. --with pytest python -m pytest -q tests
```

Speed: about 75 environment steps per second per core with two rendered cameras and the D2 detector; one 120k-step
SAC run takes about 50 minutes on one core.

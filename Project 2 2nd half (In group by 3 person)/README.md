# VisuoGrasp: deep RL grasping with vision-confirmed contact (Project 2, Part 2)

Track M (MuJoCo 3.17, Python). A 16-DoF Allegro hand with a palm RGB-D camera and a side camera grasps procedural
objects and YCB objects; the contact signal used by the RL agent comes from a vision-based detector, simulator contact
is used only for detector labels and the final ground-truth evaluation. The brief is
`VisuoGrasp_DRL_Grasping_Project_Instructions.pdf`.

**Read first:** `report/report.pdf` (paper-style report) and `VisuoGrasp_Study_Guide.pdf` (theory and how everything
was built). Results tables: `results/summary.md`.

## What was run (this submission)

| Experiment | Status |
|---|---|
| E1 detector benchmark (D0 geometric, D1 CNN, D2 temporal, ensemble) | done: D2 F1 0.90 on training shapes, 0.87 on unseen shapes |
| S1: E2 main result, SAC with CV-confirmed contact (M1) vs privileged contact (M0), 5 seeds each | done |
| S2: E2 modes M2 and M3, E3 confirmation K = 1 and K = 5, 3 seeds each | done |
| E4 exploitation, E7 generalization (test-1, test-2, YCB), E9 robustness | done |
| scripted claw-grasp baseline, Robotiq gripper variant | done |
| S3 (E5 TD3/PPO, E6 action spaces), S4 (E8 reward ablations, curriculum), S5 (level B) | implemented and configured, **not trained** |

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
  evaluate.py       per-family evaluation of the scripted policy or a checkpoint (train / test-1 / test-2)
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
$PY -m visuograsp.dataset --episodes 4 --out data/contacts_draft.npz      # ~1 min
$PY -m visuograsp.detector_eval --data data/contacts_draft.npz            # figures/detector_d0.png
$PY -m visuograsp.evaluate --policy scripted --episodes 10                # ~5 min
$PY -m visuograsp.train --algo sac --level A --mode M1 --action synergy \
    --families sphere,box,cylinder,ellipsoid --size-range 0.05,0.08 \
    --steps 15000 --warmup 1000 --demo-episodes 5 --out runs/pilot_sac_synergy_A_M1   # ~4 min
$PY -m visuograsp.media                                                   # figures + videos, ~5 min
$PY -m visuograsp.gripper_variant --episodes 5                            # gripper variant, ~3 min
uv run --project .. --with pytest python -m pytest -q tests
```

Speed: about 120 environment steps per second on one Apple M1 core including rendering both cameras and running
the detector.

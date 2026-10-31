# VisuoGrasp (Project 2, Part 2, group): draft

Deep RL grasping with an Allegro hand where **contact is confirmed by computer vision**, not read from the simulator.
Track M (MuJoCo 3.17, Python). The brief is in `VisuoGrasp_DRL_Grasping_Project_Instructions.pdf`. This folder holds
the draft the supervisor asked for:

> show more working variants as a draft, where there should be a camera on the robot hand and different objects;
> already choose a computer vision algorithm, how you are going to train DRL and what the reward function is.

| Asked for | Where it is |
|---|---|
| camera on the robot hand | palm RGB-D camera on the Allegro palm (128x128, 90 deg), plus a fixed side RGB-D camera: `visuograsp/scene.py`, `figures/perception_pipeline.png` |
| different objects, working variants | 11 procedural families (6 train, 5 unseen test-2), test-1 scale/aspect variants; scripted grasp per family: `figures/variants_grasp_mosaic.png`, `figures/scripted_baseline.png`, `videos/`; second hand: Robotiq 2F-85 gripper with its own camera (`visuograsp/gripper_variant.py`, `figures/gripper_variant.png`) |
| computer vision algorithm | D0 geometric depth-gap detector + K-frame confirmation with hysteresis (now); D1 CNN patch classifier and D2 temporal detector next: `visuograsp/perception.py`, `figures/detector_d0.png`, `results/detector_d0.md` |
| how DRL is trained | SAC (primary), TD3, PPO on state observation S1; modes M0-M3; curriculum; pilot runs: `visuograsp/train.py`, `figures/pilot_learning_curves.png` |
| reward function | brief 6.1, implemented with per-term logging: `VisuoGraspEnv._reward` in `visuograsp/env.py`, `figures/episode_timeline_sphere.png` |

The draft report is `report/draft.pdf`.

## Layout

```
visuograsp/
  objects.py        procedural object families (train / test-1 / test-2), saturated colours for segmentation
  scene.py          MJCF: table, Allegro hand (Menagerie) palm-down on a 3-DoF wrist, palm + side cameras, object
  perception.py     cameras (one renderer), colour mask, back-projection, D0 detector, confirmation, GT labels
  env.py            VisuoGraspEnv: levels A/B, modes M0-M3, joint or synergy actions, reward, success
  scripted.py       scripted claw grasp (milestone M1 baseline, detector data source)
  dataset.py        contact dataset from perturbed scripted rollouts -> data/contacts_draft.npz
  detector_eval.py  D0 metrics (P/R/F1, AUROC, ECE, delay, by family / visibility, K sweep)
  agents.py         SAC and TD3 (ported from our Part 1 implementations)
  train.py          training loop with progress/ETA logging and ground-truth evaluation
  evaluate.py       per-family evaluation of the scripted policy or a checkpoint (train / test-1 / test-2)
  media.py          figures and videos
  gripper_variant.py  Robotiq 2F-85 parallel-jaw variant with the same cameras, objects and detector
assets/menagerie/   Wonik Allegro hand and Robotiq 2F-85 from MuJoCo Menagerie (BSD), see SOURCE.txt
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

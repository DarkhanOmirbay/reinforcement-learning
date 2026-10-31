"""Contact dataset from scripted rollouts (brief 5.4): one row per fingertip per decision step.

Policies: the scripted claw grasp with a random per-finger closure scale (0.55-1.1: fingers that stop short of the
object give hard negatives, the fingertip close to but not touching the object), random timing and Gaussian action
noise. Columns: detector outputs (fused gap, per-camera gaps, probability, confirmed flag), the ground-truth label
(normal force > 0.2 N), the exact pad-object distance from the simulator, and episode metadata. Splits are by
object family (train families vs the unseen test-2 families), never by frame.

    python -m visuograsp.dataset --episodes 4 --out data/contacts_draft.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .env import EnvConfig, VisuoGraspEnv
from .objects import TEST2_FAMILIES, TRAIN_FAMILIES, sample_object
from .perception import true_gaps
from .scripted import ScriptedGrasp

FIELDS = ["episode", "t", "finger", "gap", "gap_wrist", "gap_side", "prob", "confirmed", "gt", "true_gap", "height"]


def rollout(env, obj, seed, rng, horizon=120):
    env.reset(seed=seed, obj=obj)
    closure = np.repeat(rng.uniform(0.55, 1.1, 4), 4)
    pol = ScriptedGrasp(env, close_start=int(rng.integers(10, 20)), close_steps=int(rng.integers(12, 30)),
                        closure=closure)
    noise = rng.uniform(0.0, 0.3)
    rows = []
    for t in range(horizon):
        a = pol(t)
        a[:16] += noise * rng.normal(size=16)
        _, _, _, _, info = env.step(a)
        tg = true_gaps(env.model, env.data)
        cg = env.detector.cam_gaps
        for i in range(4):
            rows.append([t, i, env.gaps[i], cg["wrist_cam"][i], cg["side_cam"][i], env.cv_prob[i],
                         env.cv_confirmed[i], info["gt_contact"][i], tg[i], info["height"]])
    return rows, info


def collect(episodes_per_family=4, seed=0, horizon=120, out=None):
    env = VisuoGraspEnv(EnvConfig(level="A", mode="M1"))
    rng = np.random.default_rng(seed)
    data, fams, sets, success = [], [], [], []
    ep = 0
    t0 = time.time()
    for split, families in (("train", TRAIN_FAMILIES), ("test2", TEST2_FAMILIES)):
        for fam in families:
            for _ in range(episodes_per_family):
                rows, info = rollout(env, sample_object(rng, fam), seed * 10000 + ep, rng, horizon)
                data += [[ep] + r for r in rows]
                fams += [fam] * len(rows)
                sets += [split] * len(rows)
                success.append(info["success"])
                ep += 1
            print(f"{split:5s} {fam:10s} done  ({ep} episodes, {time.time() - t0:5.0f} s)", flush=True)
    arr = np.array(data, dtype=np.float64)
    result = {k: arr[:, j] for j, k in enumerate(FIELDS)}
    result["family"] = np.array(fams)
    result["split"] = np.array(sets)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=4, help="episodes per object family")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--out", default="data/contacts_draft.npz")
    a = ap.parse_args()
    collect(a.episodes, a.seed, a.horizon, a.out)

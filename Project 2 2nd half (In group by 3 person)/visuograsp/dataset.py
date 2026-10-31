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





# ---------------------------------------------------------------------------------------- patch dataset (D1 / D2)
def patch_rollout(env, obj, seed, rng, horizon, random_policy, keep_far):
    from .detectors import HIST, N_SCALAR
    env.reset(seed=seed, obj=obj)
    if random_policy:       # persistent random joint motion: mostly negatives, some accidental contacts
        pol, a = None, np.zeros(env.n_act)
    else:
        pol = ScriptedGrasp(env, close_start=int(rng.integers(10, 20)), close_steps=int(rng.integers(12, 30)),
                            closure=np.repeat(rng.uniform(0.5, 1.15, 4), 4))
        noise = rng.uniform(0.0, 0.3)
    hist = np.zeros((4, HIST, N_SCALAR), np.float32)
    out = []
    for t in range(horizon):
        if pol is None:
            a = np.clip(0.8 * a + 0.5 * rng.normal(size=env.n_act), -1, 1)
            act = a + np.r_[0.15 * np.ones(16)][:env.n_act]          # drift towards closing
        else:
            act = pol(t)
            act[:16] += noise * rng.normal(size=16)
        _, _, _, _, info = env.step(act)
        patches, scalars = env.features
        hist = np.concatenate([hist[:, 1:], scalars[:, None]], axis=1)
        tg = true_gaps(env.model, env.data)
        for i in range(4):
            near = info["gt_contact"][i] or tg[i] < 0.02 or env.gaps[i] < 0.02
            if near or rng.random() < keep_far:
                out.append((t, i, patches[i], hist[i].copy(), info["gt_contact"][i], tg[i], env.det_probs["D0"][i]))
    return out


def collect_patches(out="data/patches.npz", per_family=(30, 12, 6), seed=1, horizon=120, keep_far=0.2):
    """Train families (randomized lighting 0.6-1.4), unseen test-2 families, and a held-out lighting set (train
    families under 0.4x or 1.8x light). Patches are stored as uint8 (RGB, mask) and int8 (relative depth)."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("episode", "t", "finger", "gt", "true_gap", "d0", "family", "split", "light")}
    patches_u8, depth_i8, hists = [], [], []
    ep = 0
    t0 = time.time()
    plan = [("train", TRAIN_FAMILIES, per_family[0], None), ("test2", TEST2_FAMILIES, per_family[1], None),
            ("light", TRAIN_FAMILIES, per_family[2], "holdout")]
    for split, fams, n_ep, light in plan:
        for fam in fams:
            for k in range(n_ep):
                ls = float(rng.choice([0.4, 1.8])) if light else None
                env = VisuoGraspEnv(EnvConfig(level="A", mode="M1", features=True, light_scale=ls))
                rows = patch_rollout(env, sample_object(rng, fam), seed * 100000 + ep, rng, horizon,
                                     random_policy=rng.random() < 0.2, keep_far=keep_far)
                env.cams.close()
                for t, i, p, h, g, tg, d0 in rows:
                    patches_u8.append(np.round(np.concatenate([p[0:4], p[5:9]]) * 255).astype(np.uint8))
                    depth_i8.append(np.round(p[[4, 9]] * 127).astype(np.int8))
                    hists.append(h)
                    for key, val in zip(cols, (ep, t, i, g, tg, d0, fam, split, ls or 0.0)):
                        cols[key].append(val)
                ep += 1
            print(f"{split:5s} {fam:10s} done ({ep} episodes, {len(hists):,} samples, {time.time() - t0:5.0f} s)",
                  flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, rgbm=np.stack(patches_u8), depth=np.stack(depth_i8), hist=np.stack(hists),
                        **{k: np.array(v) for k, v in cols.items()})
    return len(hists)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=4, help="episodes per object family")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--out", default="data/contacts_draft.npz")
    ap.add_argument("--patches", action="store_true", help="patch dataset for D1/D2 (data/patches.npz)")
    a = ap.parse_args()
    if a.patches:
        collect_patches(a.out if a.out != "data/contacts_draft.npz" else "data/patches.npz", seed=a.seed)
    else:
        collect(a.episodes, a.seed, a.horizon, a.out)

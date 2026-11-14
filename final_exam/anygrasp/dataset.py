"""Contact patch dataset for the learned detectors D1/D2 (brief 5.4), collected over the whole table.

Rollouts of the scripted reach-and-grasp controller with a random closing amount (0.5-1: fingers that stop short of
the object give hard negatives), random action noise (0, 0.1 or 0.3: jittery approaches, accidental and partial
contacts) and uniform object placements with HOME or random hand starts. One sample per fingertip pad per decision:
the patches and scalar features of ``detectors.extract`` (palm + side camera), the 5-frame scalar history, the
ground-truth label (normal force > 0.2 N), the exact pad-object distance and the zone. Samples near contact are all
kept, far ones with probability ``keep_far``. Splits by object family and lighting, never by frame: ``train``
(training families, lighting 0.6-1.4), ``test2`` (unseen families), ``light`` (training families under 0.4x or 1.8x).

    python -m anygrasp.dataset --out data/patches.npz --workers 8
    python -m anygrasp.dataset --out data/patches_fixed.npz --side-cam fixed_wide --workers 8
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COLS = ("episode", "t", "finger", "gt", "true_gap", "d0", "family", "split", "light", "zone")


def _episode(args):
    import torch

    torch.set_num_threads(1)
    from .controller import ReachGraspController
    from .detectors import HIST, N_SCALAR
    from .env import AnyGraspEnv, EnvConfig
    from .objects import sample_object
    from .perception import true_gaps
    from .placement import HOME_START, random_start, sample_uniform_xy

    ep, split, fam, light, seed, horizon, keep_far, side_cam = args
    rng = np.random.default_rng(seed)
    env = AnyGraspEnv(EnvConfig(detector="D0", features=True, light_scale=light, side_cam_mode=side_cam))
    obj = sample_object(rng, fam)
    xy = sample_uniform_xy(rng, obj)
    start = HOME_START if rng.random() < 0.5 else random_start(rng)
    obs = env.reset(seed=seed, obj=obj, xy=xy, yaw=float(rng.uniform(0, np.pi)), start=start)
    noise = float(rng.choice([0.0, 0.1, 0.3], p=[0.4, 0.3, 0.3]))
    ctl = ReachGraspController(env, noise=noise, rng=rng)
    close_max = float(rng.uniform(0.5, 1.0))
    hist = np.zeros((4, HIST, N_SCALAR), np.float32)
    rows = []
    for t in range(horizon):
        a = ctl(obs)
        if ctl.phase in ("close", "lift", "hold"):                      # stop the closing short (hard negatives)
            a[1] = min(a[1], (close_max - env.syn[1]) / 0.08)
        obs, _, term, trunc, info = env.step(np.clip(a, -1, 1))
        patches, scalars = env.features
        hist = np.concatenate([hist[:, 1:], scalars[:, None]], axis=1)
        tg = true_gaps(env.model, env.data)
        for i in range(4):
            near = info["gt_contact"][i] or tg[i] < 0.02 or env.gaps[i] < 0.02
            if near or rng.random() < keep_far:
                rows.append((t, i, np.round(np.concatenate([patches[i][0:4], patches[i][5:9]]) * 255).astype(np.uint8),
                             np.round(patches[i][[4, 9]] * 127).astype(np.int8), hist[i].copy(),
                             bool(info["gt_contact"][i]), float(tg[i]), float(env.det_probs["D0"][i])))
        if term or trunc:
            break
    env.cams.close()
    return ep, split, fam, light or 0.0, env.zone, rows


def collect_patches(out="data/patches.npz", per_family=(30, 12, 6), seed=1, horizon=170, keep_far=0.2,
                    side_cam="wrist", workers=8):
    from .objects import TEST2_FAMILIES, TRAIN_FAMILIES
    from .placement import SEED_DATA

    rng = np.random.default_rng(seed)
    jobs, ep = [], 0
    for split, fams, n_ep in (("train", TRAIN_FAMILIES, per_family[0]), ("test2", TEST2_FAMILIES, per_family[1]),
                              ("light", TRAIN_FAMILIES, per_family[2])):
        for fam in fams:
            for _ in range(n_ep):
                light = float(rng.choice([0.4, 1.8])) if split == "light" else None
                jobs.append((ep, split, fam, light, SEED_DATA + 100_000 * seed + ep, horizon, keep_far, side_cam))
                ep += 1
    cols = {k: [] for k in COLS}
    rgbm, depth, hists = [], [], []
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, (e, split, fam, light, zone, rows) in enumerate(pool.imap_unordered(_episode, jobs)):
            for t, i, p8, d2, h, g, tg, d0 in rows:
                rgbm.append(p8)
                depth.append(d2)
                hists.append(h)
                for key, val in zip(COLS, (e, t, i, g, tg, d0, fam, split, light, zone)):
                    cols[key].append(val)
            if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                print(f"{k + 1}/{len(jobs)} episodes, {len(hists):,} samples, {time.time() - t0:.0f} s", flush=True)
    path = ROOT / out
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rgbm=np.stack(rgbm), depth=np.stack(depth), hist=np.stack(hists),
                        **{k: np.array(v) for k, v in cols.items()})
    y = np.array(cols["gt"])
    print(f"saved {path.name}: {len(hists):,} samples ({y.mean():.1%} contact), side camera '{side_cam}'", flush=True)
    return len(hists)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/patches.npz")
    ap.add_argument("--side-cam", default="wrist", choices=["wrist", "fixed_wide"])
    ap.add_argument("--per-family", type=int, nargs=3, default=[30, 12, 6])
    ap.add_argument("--horizon", type=int, default=170)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    collect_patches(a.out, tuple(a.per_family), a.seed, a.horizon, side_cam=a.side_cam, workers=a.workers)


if __name__ == "__main__":
    main()

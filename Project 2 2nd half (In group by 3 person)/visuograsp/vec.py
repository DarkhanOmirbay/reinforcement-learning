"""Subprocess vector environment (one VisuoGraspEnv, and therefore one renderer, per process) for PPO.

Episodes reset automatically; the step result of a finished episode carries the final observation and summary in
``info`` so that time-limit truncation can be bootstrapped correctly.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np


def _worker(conn, cfg, base_seed):
    import torch

    torch.set_num_threads(1)
    from .env import VisuoGraspEnv

    env = VisuoGraspEnv(cfg)
    episode = 0
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            conn.send(env.reset(seed=base_seed + episode))
            episode += 1
        elif cmd == "step":
            obs, r, term, trunc, info = env.step(arg)
            small = {"success": info["success"], "cv_success": info["cv_success"], "family": info["family"],
                     "false_confirmed": int(np.sum(info["cv_confirmed"] & ~info["gt_contact"]))}
            if term or trunc:
                small["final_obs"] = obs
                obs = env.reset(seed=base_seed + episode)
                episode += 1
            conn.send((obs, r, term, trunc, small))
        elif cmd == "close":
            if env.cams is not None:
                env.cams.close()
            conn.close()
            return


class SubprocVecEnv:
    def __init__(self, cfg, n, seed):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, cfg, seed * 1_000_003 + i * 100_000), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.n = n

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return np.stack([c.recv() for c in self.conns])

    def step(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        out = [c.recv() for c in self.conns]
        obs, r, term, trunc, info = zip(*out)
        return np.stack(obs), np.array(r), np.array(term), np.array(trunc), list(info)

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)

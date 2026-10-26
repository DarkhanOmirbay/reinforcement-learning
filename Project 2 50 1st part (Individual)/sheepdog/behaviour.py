"""E4 behaviour statistics: how the shaped-reward and event-only-reward policies act on the same test episodes.

  python -m sheepdog.behaviour --runs runs --out results/behaviour.json

Per decision: bark intensity, dog speed (fraction of its top speed), distance from the dog to the flock centroid and
flock spread; per episode: success, decisions used, fraction penned. Seeds 0-2 of each pair (the seeds E4 shares).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .agents import load_agent
from .env import SheepDogEnv, make_config
from .evaluate import agent_policy

PAIRS = [("dqn", "dqn_sparse"), ("td3", "td3_sparse"), ("sac", "sac_sparse")]


def episode_stats(env, policy, seed):
    obs, info = env.reset(seed=seed)
    bark, speed, dist, spread = [], [], [], []
    while True:
        obs, _, term, trunc, info = env.step(policy(obs))
        centroid, sp, _ = env.flock_stats()
        bark.append(env.bark)
        speed.append(np.linalg.norm(env.dog_vel) / env.cfg.dog_speed)
        if centroid is not None:
            dist.append(np.linalg.norm(env.dog - centroid))
            spread.append(sp)
        if term or trunc:
            break
    return {"bark": float(np.mean(bark)), "barking_share": float(np.mean(np.array(bark) > 0.5)),
            "speed": float(np.mean(speed)), "dog_flock_distance": float(np.mean(dist)) if dist else np.nan,
            "spread": float(np.mean(spread)) if spread else np.nan, "decisions": info["t"],
            "success": bool(info["success"]), "frac_penned": info["frac_penned"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/behaviour.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=30)
    args = p.parse_args()
    torch.set_num_threads(1)
    env = SheepDogEnv(make_config(2))
    out = {}
    for pair in PAIRS:
        for name in pair:
            per_seed = []
            for seed in args.seeds:
                ckpt = Path(args.runs) / name / f"seed{seed}" / "final.pt"
                if not ckpt.exists():
                    continue
                agent, _ = load_agent(ckpt)
                eps = [episode_stats(env, agent_policy(agent), s) for s in range(70_000, 70_000 + args.episodes)]
                per_seed.append({k: float(np.nanmean([e[k] for e in eps])) for k in eps[0]})
            if per_seed:
                out[name] = {"seeds": len(per_seed),
                             **{k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}}
                print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Demo videos and trajectory overlays of the best policy of each algorithm, on the same test seeds.

  python -m sheepdog.make_media --runs runs --videos videos --figures figures

"Best" = the seed with the highest final success rate (ties: higher return). The heuristic shepherd is
included as a reference. All policies run on identical episodes (same seeds -> same flock, dog and layout).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .agents import load_agent
from .baselines import HeuristicShepherd
from .env import PENNED, SheepDogEnv, make_config
from .evaluate import agent_policy
from .render import draw, rollout_frames, save_video

DEMO_SEEDS = [70_000, 70_001, 70_002]
NAMES = {"dqn": "DQN", "td3": "TD3", "sac": "SAC", "heuristic": "Heuristic",
         "td3_sparse": "TD3, sparse reward", "sac_sparse": "SAC, sparse reward"}


def best_checkpoint(runs_dir, algo, seeds=None):
    best = None
    for f in Path(runs_dir).glob(f"{algo}/seed*/final.json"):
        if seeds is not None and int(f.parent.name[4:]) not in seeds:
            continue
        s = json.loads(f.read_text())["summary"]
        key = (s["success_rate"], s["return"])
        if best is None or key > best[0]:
            best = (key, f.parent / "final.pt", f.parent.name)
    return best


def policies(runs_dir, cfg):
    out = []
    for algo in ("dqn", "td3", "sac"):
        b = best_checkpoint(runs_dir, algo)
        if b:
            agent, _ = load_agent(b[1])
            out.append((algo, b[2], agent_policy(agent)))
    out.append(("heuristic", "-", HeuristicShepherd(False, cfg.n_sheep)))
    return out


def trajectory_figure(env, pols, seed, path):
    fig, axes = plt.subplots(1, len(pols), figsize=(3.3 * len(pols), 3.6))
    for ax, (algo, tag, pol) in zip(np.atleast_1d(axes), pols):
        frames, info = rollout_frames(env, pol, seed)
        dog = np.array([f["dog"] for f in frames])
        cent = np.array([f["pos"][f["status"] == 0].mean(0) if (f["status"] == 0).any() else [np.nan, np.nan]
                         for f in frames])
        draw(ax, env, frames[-1], trail=dog)
        ax.plot(cent[:, 0], cent[:, 1], color="#2a78d6", lw=1.2, ls="--", alpha=0.8)
        ax.scatter([dog[0, 0]], [dog[0, 1]], marker="s", s=25, color="#eb6834", zorder=5)
        n_pen = int((frames[-1]["status"] == PENNED).sum())
        ax.set_title(f"{NAMES[algo]} ({tag}): {n_pen}/{len(frames[-1]['status'])} penned in {info['t']} steps",
                     fontsize=8)
    fig.suptitle(f"Same episode (seed {seed}): dog path (orange), flock-centroid path (blue dashed)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def reward_behaviour_figure(runs_dir, path, seed=70_001):
    """E4: the best shaped-reward and event-only policies (seeds 0-2) of TD3 and SAC on the same episode."""
    pols = []
    for algo in ("td3", "td3_sparse", "sac", "sac_sparse"):
        b = best_checkpoint(runs_dir, algo, seeds={0, 1, 2})
        if b:
            agent, _ = load_agent(b[1])
            pols.append((algo, b[2], agent_policy(agent)))
    trajectory_figure(SheepDogEnv(make_config(2)), pols, seed, path)


def environment_figure(path, seed=70_005):
    """Initial states of the three difficulty levels."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    titles = {1: "Level 1: 5 sheep, empty field", 2: "Level 2: 20 sheep, obstacles (main)",
              3: "Level 3: 40 sheep, wolf, sensor noise"}
    for ax, level in zip(axes, (1, 2, 3)):
        env = SheepDogEnv(make_config(level))
        env.reset(seed=seed)
        draw(ax, env, title=titles[level])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--videos", default="videos")
    p.add_argument("--figures", default="figures")
    p.add_argument("--level", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=DEMO_SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    Path(args.videos).mkdir(parents=True, exist_ok=True)
    Path(args.figures).mkdir(parents=True, exist_ok=True)
    environment_figure(Path(args.figures) / "environment_levels.png")
    reward_behaviour_figure(args.runs, Path(args.figures) / "e4_behaviour.png")
    cfg = make_config(args.level)
    env = SheepDogEnv(cfg)
    pols = policies(args.runs, cfg)
    trajectory_figure(env, pols, args.seeds[0], Path(args.figures) / "trajectories.png")
    for seed in args.seeds:
        for algo, tag, pol in pols:
            frames, info = rollout_frames(env, pol, seed)
            name = f"level{args.level}_seed{seed}_{algo}.mp4"
            save_video(env, frames, Path(args.videos) / name, title=f"{NAMES[algo]}")
            print(f"{name}: penned {info['n_penned']}/{cfg.n_sheep} in {info['t']} steps", flush=True)


if __name__ == "__main__":
    main()

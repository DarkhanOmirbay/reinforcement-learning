"""Evaluation: deterministic episodes on fixed seeds, with the diagnostics used by E7.

CLI: evaluate saved checkpoints (and the baselines) under named test conditions for E1, E3 and E5:

  python -m sheepdog.evaluate --runs runs --out results/eval.jsonl --conditions main l3_40 unseen_layouts ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .agents import load_agent
from .baselines import HeuristicShepherd, RandomPolicy
from .env import SheepDogEnv, make_config

FINAL_EVAL_SEEDS = list(range(60_000, 60_030))
PERIODIC_EVAL_SEEDS = list(range(50_000, 50_010))

# Test conditions. "main" is the level-2 training distribution (fresh seeds); the others are E3 and E5.
CONDITIONS = {
    "main": dict(level=2),
    "unseen_layouts": dict(level=2, layout_pool=(1000, 1100)),                              # E3
    "sheep_40": dict(level=2, n_sheep=40),                                                  # E3
    "sheep_40_unseen": dict(level=2, n_sheep=40, layout_pool=(1000, 1100)),                 # E3
    "level3": dict(level=3),                                                                # E3: wolf + noise
    **{f"obs_noise_{s}": dict(level=2, obs_noise=s) for s in (0.02, 0.05, 0.1, 0.2)},       # E5
    **{f"speed_jitter_{j}": dict(level=2, sheep_speed_jitter=j) for j in (0.1, 0.2, 0.3, 0.4)},  # E5
}


def condition_config(name, **extra):
    spec = dict(CONDITIONS[name])
    level = spec.pop("level")
    return make_config(level, **spec, **extra)


def agent_policy(agent):
    return lambda obs: agent.to_env(agent.act(obs, explore=False))


def run_episode(env, policy, seed, gamma=0.99, agent=None):
    """One deterministic episode. With ``agent``, also records the critic's estimate Q(s0, a0) and, for SAC,
    the discounted entropy bonus along the trajectory (soft return)."""
    obs, info = env.reset(seed=seed)
    q0 = agent.q_value(obs) if agent is not None else None
    has_entropy = agent is not None and hasattr(agent, "entropy")
    ret, disc, ent_bonus, g = 0.0, 0.0, 0.0, 1.0
    t = 0
    while True:
        if has_entropy and t > 0:
            ent_bonus += g * agent.alpha * agent.entropy(obs)
        obs, r, term, trunc, info = env.step(policy(obs))
        ret += r
        disc += g * r
        g *= gamma
        t += 1
        if term or trunc:
            break
    out = {"seed": seed, "return": ret, "disc_return": disc, "success": bool(info["success"]),
           "frac_penned": info["frac_penned"], "n_lost": info["n_lost"], "steps": info["t"],
           "all_remaining_penned": bool(info["all_remaining_penned"])}
    if q0 is not None:
        out["q0"] = q0
        if has_entropy:
            out["soft_disc_return"] = disc + ent_bonus
    return out


def summarize(eps):
    succ = [e["steps"] for e in eps if e["success"]]
    s = {"n": len(eps), "return": float(np.mean([e["return"] for e in eps])),
         "success_rate": float(np.mean([e["success"] for e in eps])),
         "frac_penned": float(np.mean([e["frac_penned"] for e in eps])),
         "n_lost": float(np.mean([e["n_lost"] for e in eps])),
         "steps": float(np.mean([e["steps"] for e in eps])),
         "steps_to_success": float(np.mean(succ)) if succ else None}
    if "q0" in eps[0]:
        s["q0"] = float(np.mean([e["q0"] for e in eps]))
        s["disc_return"] = float(np.mean([e["disc_return"] for e in eps]))
        s["q_bias"] = s["q0"] - s["disc_return"]
        if "soft_disc_return" in eps[0]:
            s["soft_disc_return"] = float(np.mean([e["soft_disc_return"] for e in eps]))
            s["soft_q_bias"] = s["q0"] - s["soft_disc_return"]
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs", help="directory with <run>/seed<k>/final.pt")
    parser.add_argument("--select", nargs="*", default=None, help="run names to evaluate (default: all)")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--baselines", action="store_true", help="also evaluate random and heuristic dogs")
    parser.add_argument("--out", default="results/eval.jsonl")
    parser.add_argument("--episodes", type=int, default=len(FINAL_EVAL_SEEDS))
    args = parser.parse_args()
    torch.set_num_threads(1)

    seeds = list(range(70_000, 70_000 + args.episodes))   # test seeds, never used in training or tuning
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["run"], r["seed"], r["condition"]))
    f = open(out, "a")

    policies = []
    for ckpt in sorted(Path(args.runs).glob("*/seed*/final.pt")):
        run, seed = ckpt.parent.parent.name, int(ckpt.parent.name.replace("seed", ""))
        if args.select and run not in args.select:
            continue
        policies.append((run, seed, ckpt))
    if args.baselines:
        policies += [("random", 0, None), ("heuristic", 0, None)]

    for run, seed, ckpt in policies:
        for cond in args.conditions:
            if (run, seed, cond) in done:
                continue
            cfg = condition_config(cond)
            env = SheepDogEnv(cfg)
            if ckpt is None:
                pol = RandomPolicy(discrete=False, seed=0) if run == "random" else HeuristicShepherd(False, cfg.n_sheep)
                eps = [run_episode(env, pol, s) for s in seeds]
            else:
                agent, _ = load_agent(ckpt)
                eps = [run_episode(env, agent_policy(agent), s) for s in seeds]
            rec = {"run": run, "seed": seed, "condition": cond, **summarize(eps), "episodes": eps}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{run:22} seed{seed} {cond:18} success={rec['success_rate']:.2f} penned={rec['frac_penned']:.2f}",
                  flush=True)


if __name__ == "__main__":
    main()

"""Training loop shared by DQN, TD3 and SAC.

  python -m sheepdog.train --config configs/sac.yaml --seed 0 --out runs/sac/seed0

Writes ``config.json``, ``log.jsonl`` (episodes, periodic evaluations with diagnostics), ``final.pt`` and
``final.json`` (evaluation of the final policy on 30 fixed seeds).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from .agents import make_agent, save_agent
from .env import SheepDogEnv, make_config
from .evaluate import FINAL_EVAL_SEEDS, PERIODIC_EVAL_SEEDS, agent_policy, run_episode, summarize


def deep_merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if "base" in raw:
        raw = deep_merge(load_config(path.parent / raw.pop("base")), raw)
    return raw


def evaluate(agent, cfg, seeds, gamma):
    env = SheepDogEnv(cfg)
    return [run_episode(env, agent_policy(agent), s, gamma, agent=agent) for s in seeds]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--level", type=int, default=None, help="override the environment level")
    parser.add_argument("--eval-every", type=int, default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)

    cfg = load_config(args.config)
    if args.total_steps:
        cfg["train"]["total_steps"] = args.total_steps
    if args.level:
        cfg["env"]["level"] = args.level
    if args.eval_every:
        cfg["train"]["eval_every"] = args.eval_every
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({**cfg, "seed": args.seed}, open(out / "config.json", "w"), indent=2)

    tr = cfg["train"]
    env_cfg = make_config(cfg["env"]["level"], **{k: (tuple(v) if isinstance(v, list) else v)
                                                   for k, v in cfg["env"].get("overrides", {}).items()})
    env = SheepDogEnv(env_cfg)
    agent = make_agent(cfg["agent"], cfg.get("agent_params", {}), args.seed)
    gamma = cfg.get("agent_params", {}).get("gamma", 0.99)
    rng = np.random.default_rng(args.seed + 12345)

    total, warmup = tr["total_steps"], tr["warmup_steps"]
    log = open(out / "log.jsonl", "w")
    t0 = time.time()
    obs, _ = env.reset(seed=int(rng.integers(2**31)))
    ep_ret, ep_idx, next_eval = 0.0, 0, tr["eval_every"]
    metrics = defaultdict(list)
    last_eval = {}

    def write_progress(step):
        """Small file read by the progress dashboard (sheepdog.dashboard)."""
        tmp = out / "progress.json.tmp"
        tmp.write_text(json.dumps({"step": step, "total": total, "wall": time.time() - t0, **last_eval}))
        tmp.replace(out / "progress.json")

    for step in range(1, total + 1):
        if step % 1000 == 0:
            write_progress(step)
        agent.on_step(step, total)
        a = agent.random_action() if step <= warmup else agent.act(obs, explore=True)
        nobs, r, term, trunc, info = env.step(agent.to_env(a))
        agent.store(obs, a, r * tr.get("reward_scale", 1.0), nobs, term)   # done = true termination only
        obs = nobs
        ep_ret += r
        if step > warmup:
            for _ in range(tr.get("updates_per_step", 1)):
                for k, v in agent.update().items():
                    metrics[k].append(v)
        if term or trunc:
            ep_idx += 1
            log.write(json.dumps({"type": "episode", "step": step, "episode": ep_idx, "return": ep_ret,
                                  "success": info["success"], "frac_penned": info["frac_penned"],
                                  "n_lost": info["n_lost"], "len": info["t"]}) + "\n")
            obs, _ = env.reset(seed=int(rng.integers(2**31)))
            ep_ret = 0.0
        if step >= next_eval or step == total:
            s = summarize(evaluate(agent, env_cfg, PERIODIC_EVAL_SEEDS, gamma))
            rec = {"type": "eval", "step": step, "wall": time.time() - t0, **s,
                   **{k: float(np.nanmean(v)) for k, v in metrics.items() if v}}
            if hasattr(agent, "epsilon"):
                rec["epsilon"] = agent.epsilon
            log.write(json.dumps(rec) + "\n")
            log.flush()
            metrics.clear()
            last_eval = {"success_rate": s["success_rate"], "frac_penned": s["frac_penned"]}
            print(f"[{out}] step={step} success={s['success_rate']:.2f} penned={s['frac_penned']:.2f} "
                  f"return={s['return']:.1f} q_bias={s.get('q_bias', float('nan')):.1f} "
                  f"wall={time.time() - t0:.0f}s", flush=True)
            next_eval += tr["eval_every"]

    save_agent(agent, cfg["agent"], cfg.get("agent_params", {}), out / "final.pt")
    final = evaluate(agent, env_cfg, FINAL_EVAL_SEEDS, gamma)
    json.dump({"summary": summarize(final), "episodes": final, "wall": time.time() - t0, "steps": total},
              open(out / "final.json", "w"), indent=1)
    log.close()


if __name__ == "__main__":
    main()

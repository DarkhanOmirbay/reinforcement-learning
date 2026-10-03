from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import yaml

from .agent import DQNAgent, DQNConfig
from .env import EnvConfig, RescueRobotEnv
from .evaluate import evaluate_policy, summarize


def apply_ablation(cfg, ablation):
    cfg = copy.deepcopy(cfg)
    if ablation == "no_target":
        cfg["dqn"]["use_target_network"] = False
    elif ablation == "no_battery_obs":
        cfg["env"]["drop_battery_obs"] = True
    elif ablation != "none":
        raise ValueError(f"unknown ablation {ablation}")
    return cfg


def epsilon_at(step, total, eps_start, eps_end, decay_fraction):
    horizon = max(1, int(decay_fraction * total))
    frac = min(1.0, step / horizon)
    return eps_start + frac * (eps_end - eps_start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ablation", default="none", choices=["none", "no_target", "no_battery_obs"])
    parser.add_argument("--out", default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    args = parser.parse_args()

    raw = yaml.safe_load(open(args.config))
    raw = apply_ablation(raw, args.ablation)
    if args.total_steps is not None:
        raw["train"]["total_steps"] = args.total_steps

    tag = f"{args.ablation}_seed{args.seed}"
    out = Path(args.out or f"artifacts/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    json.dump(raw, open(out / "config.json", "w"), indent=2)

    env_cfg = EnvConfig(size=raw["env"]["size"], max_steps=raw["env"]["max_steps"],
                        drop_battery_obs=raw["env"]["drop_battery_obs"])
    env = RescueRobotEnv(env_cfg)
    dqn_cfg = DQNConfig(**{k: (tuple(v) if k == "hidden" else v) for k, v in raw["dqn"].items()})
    agent = DQNAgent(env.obs_dim, env.action_space.n, dqn_cfg, seed=args.seed)

    tr = raw["train"]
    rng = np.random.default_rng(args.seed + 100)
    train_lo, train_hi = tr["train_map_seeds"]
    val_lo, val_hi = tr["validation_map_seeds"]
    val_seeds = list(range(val_lo, val_hi + 1))

    log = open(out / "train_log.jsonl", "w")
    total_steps = tr["total_steps"]
    step = 0
    episode = 0
    start_time = time.time()
    next_eval = tr["eval_every"]

    while step < total_steps:
        map_seed = int(rng.integers(train_lo, train_hi + 1))
        emergency = None
        if rng.random() < tr["emergency_prob"]:
            emergency = {"types": list(tr["emergency_types"]),
                         "trigger_frac": float(rng.uniform(*tr["emergency_trigger_range"]))}
        obs, info = env.reset(options={"map_seed": map_seed, "emergency": emergency})
        ep_return, losses = 0.0, []
        while True:
            eps = epsilon_at(step, total_steps, tr["eps_start"], tr["eps_end"], tr["eps_decay_fraction"])
            action = agent.act(obs, eps)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.store(obs, action, reward, next_obs, terminated)
            step += 1
            ep_return += reward
            if agent.ready(step):
                losses.append(agent.learn())
                agent.maybe_sync_target(step)
            obs = next_obs
            if terminated or truncated or step >= total_steps:
                break
        episode += 1
        rec = {"type": "episode", "episode": episode, "env_steps": step, "map_seed": map_seed,
               "emergency": emergency is not None, "epsilon": round(eps, 4), "return": ep_return,
               "success": bool(info["success"]), "victims_rescued": info["victims_rescued"],
               "victims_total": info["victims_total"], "battery_failure": bool(info["battery_failure"]),
               "steps": info["steps"], "hazard_contacts": info["hazard_contacts"],
               "collisions": info["collisions"], "loss": float(np.mean(losses)) if losses else None}
        log.write(json.dumps(rec) + "\n")

        if step >= next_eval or step >= total_steps:
            records = evaluate_policy(env, lambda o: agent.greedy(o), val_seeds)
            summ = summarize(records, env_cfg.max_steps)
            log.write(json.dumps({"type": "validation", "env_steps": step, **summ}) + "\n")
            log.flush()
            print(f"[{tag}] steps={step} val_success={summ['success_rate']:.2f} "
                  f"elapsed={time.time() - start_time:.0f}s", flush=True)
            next_eval += tr["eval_every"]

    log.close()
    agent.save(out / "checkpoint_final.pt")
    print(f"[{tag}] done: checkpoint saved to {out / 'checkpoint_final.pt'}", flush=True)


if __name__ == "__main__":
    main()

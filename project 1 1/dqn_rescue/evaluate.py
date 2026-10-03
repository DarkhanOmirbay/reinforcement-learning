from __future__ import annotations

import numpy as np


def run_episode(env, act_fn, map_seed, emergency=None):
    obs, info = env.reset(options={"map_seed": map_seed, "emergency": emergency})
    ret = 0.0
    while True:
        obs, reward, terminated, truncated, info = env.step(act_fn(obs))
        ret += reward
        if terminated or truncated:
            break
    record = dict(info)
    record["return"] = ret
    record["map_seed"] = int(map_seed)
    record["truncated"] = bool(truncated and not terminated)
    return record


def evaluate_policy(env, act_fn, map_seeds, emergency=None):
    return [run_episode(env, act_fn, s, emergency) for s in map_seeds]


def summarize(records, max_steps):
    success = np.array([r["success"] for r in records], dtype=float)
    rescued = np.array([r["victims_rescued"] / r["victims_total"] for r in records], dtype=float)
    returns = np.array([r["return"] for r in records], dtype=float)
    battery_fail = np.array([r["battery_failure"] for r in records], dtype=float)
    hazard = np.array([r["hazard_contacts"] for r in records], dtype=float)
    collisions = np.array([r["collisions"] for r in records], dtype=float)
    energy = np.array([r["energy_used"] for r in records], dtype=float)
    rescued_count = np.array([r["victims_rescued"] for r in records], dtype=float)
    success_steps = [r["steps"] for r in records if r["success"]]
    per100 = np.where(energy > 0, rescued_count / np.maximum(energy, 1e-9) * 100.0, 0.0)
    n = len(records)

    def ci(x):
        if len(x) < 2:
            return 0.0
        return 1.96 * float(np.std(x, ddof=1)) / np.sqrt(len(x))

    return {
        "episodes": n,
        "success_rate": float(success.mean()),
        "success_rate_ci95": ci(success),
        "victims_rescued_fraction": float(rescued.mean()),
        "victims_rescued_fraction_ci95": ci(rescued),
        "return_mean": float(returns.mean()),
        "return_ci95": ci(returns),
        "battery_failure_rate": float(battery_fail.mean()),
        "hazard_contacts_mean": float(hazard.mean()),
        "collisions_mean": float(collisions.mean()),
        "energy_efficiency_rescued_per_100_energy": float(per100.mean()),
        "steps_to_success_mean": float(np.mean(success_steps)) if success_steps else None,
        "steps_to_success_n": len(success_steps),
    }


# ---------------------------------------------------------------------------
# Command-line evaluation: checkpoints and baselines over the fixed map sets.
# ---------------------------------------------------------------------------
import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from .agent import DQNAgent  # noqa: E402
from .baselines import RandomPolicy, RuleBasedPolicy  # noqa: E402
from .env import EnvConfig, RescueRobotEnv  # noqa: E402

TEST_SEEDS = list(range(10000, 10050))  # held out: never used in training or validation
SEEN_SEEDS = list(range(0, 50))  # drawn from the training map range
EMERGENCY_TEST = {"types": ["fire", "drain"], "trigger_frac": 0.45}  # unseen combination and timing


def conditions():
    return {
        "seen_maps": (SEEN_SEEDS, None),
        "unseen_standard": (TEST_SEEDS, None),
        "unseen_emergency": (TEST_SEEDS, EMERGENCY_TEST),
    }


def make_env_from_config(config_path):
    if config_path is None:
        return RescueRobotEnv(EnvConfig())
    raw = json.load(open(config_path))
    return RescueRobotEnv(EnvConfig(size=raw["env"]["size"], max_steps=raw["env"]["max_steps"],
                                    drop_battery_obs=raw["env"]["drop_battery_obs"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True, choices=["dqn", "random", "rule"])
    parser.add_argument("--run-dir", default=None, help="artifacts directory of a DQN run (dqn only)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.run_name or (Path(args.run_dir).name if args.run_dir else args.policy)

    if args.policy == "dqn":
        run_dir = Path(args.run_dir)
        env = make_env_from_config(run_dir / "config.json")
        net = DQNAgent.load_policy(run_dir / "checkpoint_final.pt")
        import torch

        def act_fn(obs):
            with torch.no_grad():
                return int(torch.argmax(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)), dim=1).item())
    else:
        env = make_env_from_config(None)
        policy = RandomPolicy(6, seed=0) if args.policy == "random" else RuleBasedPolicy(EnvConfig())
        act_fn = policy.act

    rows = []
    for cond, (seeds, emergency) in conditions().items():
        records = evaluate_policy(env, act_fn, seeds, emergency)
        summary = summarize(records, env.cfg.max_steps)
        with open(out_dir / f"{name}__{cond}.json", "w") as f:
            json.dump({"summary": summary, "episodes": records}, f, indent=1, default=float)
        rows.append({"policy": args.policy, "run": name, "condition": cond, **summary})
        print(f"{name:28s} {cond:18s} success={summary['success_rate']:.2f} "
              f"rescued={summary['victims_rescued_fraction']:.2f} battery_fail={summary['battery_failure_rate']:.2f}",
              flush=True)

    csv_path = out_dir / f"{name}__summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

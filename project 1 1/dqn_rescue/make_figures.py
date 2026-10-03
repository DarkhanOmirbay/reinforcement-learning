from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .agent import DQNAgent
from .baselines import RuleBasedPolicy
from .env import EnvConfig, RescueRobotEnv
from .evaluate import EMERGENCY_TEST, TEST_SEEDS, conditions, make_env_from_config
from .plots import load_jsonl, plot_trajectories, plot_training_curves, save_gif
from . import plots as P

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402


def seed_stats(values):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), 0.0
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def load_results(results_dir: Path, run_name: str):
    out = {}
    for cond in conditions():
        path = results_dir / f"{run_name}__{cond}.json"
        out[cond] = json.load(open(path))["summary"]
    return out


def grouped_bars(groups, out_path, ylabel, title, metric):
    """groups: {policy_label: {condition: (mean, ci)}}"""
    conds = list(conditions().keys())
    labels = list(groups.keys())
    width = 0.8 / len(labels)
    x = np.arange(len(conds))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, label in enumerate(labels):
        means = [groups[label][c][0] for c in conds]
        errs = [groups[label][c][1] for c in conds]
        ax.bar(x + (i - (len(labels) - 1) / 2) * width, means, width, yerr=errs, capsize=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(["seen maps", "unseen maps", "unseen + emergency"])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def record_episode(env, act_fn, map_seed, emergency=None):
    obs, info = env.reset(options={"map_seed": map_seed, "emergency": emergency})
    snaps = [env.snapshot()]
    while True:
        obs, reward, terminated, truncated, info = env.step(act_fn(obs))
        snaps.append(env.snapshot())
        if terminated or truncated:
            break
    return snaps, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--results", default="results")
    parser.add_argument("--figures", default="figures")
    parser.add_argument("--main", default="main_seed")
    args = parser.parse_args()

    figs = Path(args.figures)
    figs.mkdir(parents=True, exist_ok=True)
    results = Path(args.results)
    arts = Path(args.artifacts)

    main_runs = sorted(p.name for p in arts.glob(f"{args.main}*") if p.is_dir())
    no_target = sorted(p.name for p in arts.glob("no_target_seed*") if p.is_dir())
    no_batt = sorted(p.name for p in arts.glob("no_battery_obs_seed*") if p.is_dir())

    # 1. training curves across seeds
    logs = {name: load_jsonl(arts / name / "train_log.jsonl") for name in main_runs}
    plot_training_curves(logs, figs / "training_curves.png")

    # 2. aggregate across seeds for each policy and condition
    def run_summaries(names):
        return [load_results(results, n) for n in names]

    groups = {}
    main_sums = run_summaries(main_runs)
    groups["DQN (main)"] = {c: seed_stats([s[c]["success_rate"] for s in main_sums]) for c in conditions()}
    for pol in ["random", "rule"]:
        s = load_results(results, pol)
        groups[{"random": "Random", "rule": "Rule-based"}[pol]] = {c: (s[c]["success_rate"], s[c]["success_rate_ci95"]) for c in conditions()}
    grouped_bars(groups, figs / "final_performance.png", "Mission success rate",
                 "Final performance (mean and 95% CI across seeds; baselines single policy)", "success")

    # 3. ablations on unseen standard maps
    abl = {"DQN (main)": seed_stats([s["unseen_standard"]["success_rate"] for s in main_sums])}
    if no_target:
        abl["no target network"] = seed_stats([load_results(results, n)["unseen_standard"]["success_rate"] for n in no_target])
    if no_batt:
        abl["no battery observation"] = seed_stats([load_results(results, n)["unseen_standard"]["success_rate"] for n in no_batt])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(list(abl.keys()), [v[0] for v in abl.values()], yerr=[v[1] for v in abl.values()], capsize=5)
    ax.set_ylabel("Mission success (unseen maps)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Controlled ablations (mean and 95% CI across seeds)")
    fig.tight_layout()
    fig.savefig(figs / "ablations.png", dpi=150)
    plt.close(fig)

    # 4. trajectories from the first main-seed checkpoint
    run_dir = arts / main_runs[0]
    env = make_env_from_config(run_dir / "config.json")
    net = DQNAgent.load_policy(run_dir / "checkpoint_final.pt")

    def act_fn(obs):
        with torch.no_grad():
            return int(torch.argmax(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)), dim=1).item())

    success_traj = None
    failure_traj = None
    for seed in TEST_SEEDS:
        snaps, info = record_episode(env, act_fn, seed, None)
        if info["success"] and success_traj is None:
            success_traj = {"snapshots": snaps, "title": f"DQN success (unseen map {seed}, {len(snaps)-1} steps)"}
        if not info["success"] and failure_traj is None and info["battery_failure"]:
            failure_traj = {"snapshots": snaps, "title": f"DQN battery failure (unseen map {seed})"}
        if success_traj and failure_traj:
            break
    if success_traj and failure_traj:
        plot_trajectories(success_traj, failure_traj, figs / "trajectories.png")
        save_gif(success_traj["snapshots"], figs / "demo_standard.gif", "standard")
    emerg_snaps, emerg_info = record_episode(env, act_fn, TEST_SEEDS[0], EMERGENCY_TEST)
    save_gif(emerg_snaps, figs / "demo_emergency.gif", "emergency")

    print("figures written to", figs)


if __name__ == "__main__":
    main()

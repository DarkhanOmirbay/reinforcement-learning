from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .env import ACTION_NAMES  # noqa: E402


def load_jsonl(path):
    return [json.loads(line) for line in open(path)]


def smooth(x, window):
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def plot_training_curves(run_logs: dict, out_path: Path, window=30):
    """run_logs: {label: [train_log records]} for seeds of the same configuration."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, recs in run_logs.items():
        ep = [r for r in recs if r["type"] == "episode"]
        val = [r for r in recs if r["type"] == "validation"]
        steps = np.array([r["env_steps"] for r in ep])
        succ = np.array([float(r["success"]) for r in ep])
        s_sm = smooth(succ, window)
        axes[0].plot(steps[window - 1:], s_sm, label=label, alpha=0.9)
        vs = np.array([v["env_steps"] for v in val])
        vsr = np.array([v["success_rate"] for v in val])
        vr = np.array([v["victims_rescued_fraction"] for v in val])
        axes[1].plot(vs, vsr, marker="o", label=f"{label} success")
        axes[1].plot(vs, vr, marker="x", linestyle="--", label=f"{label} rescued fraction")
    axes[0].set_xlabel("Environment steps")
    axes[0].set_ylabel(f"Training mission success ({window}-episode average)")
    axes[0].set_title("Training success across seeds")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Environment steps")
    axes[1].set_ylabel("Validation (greedy, 20 unseen-to-training maps)")
    axes[1].set_title("Validation performance")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_final_bars(summaries: dict, out_path: Path, metric="success_rate", ci_key="success_rate_ci95",
                    title="Final performance", ylabel="Mission success rate"):
    """summaries: {policy_or_condition label: {condition: summary}} flattened to label -> (mean, ci)."""
    labels = list(summaries.keys())
    means = [summaries[l][0] for l in labels]
    errs = [summaries[l][1] for l in labels]
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(labels)), 4.5))
    ax.bar(labels, means, yerr=errs, capsize=5)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def draw_snapshot(ax, snap, path=None, title=""):
    size = snap["walls"].shape[0]
    for r in range(size):
        for c in range(size):
            if snap["walls"][r, c]:
                color = "black"
            elif snap["hazards"][r, c]:
                color = "orangered"
            else:
                color = "white"
            ax.add_patch(patches.Rectangle((c, size - 1 - r), 1, 1, facecolor=color, edgecolor="gray", lw=0.5))
    for c_ in snap["chargers"]:
        ax.text(c_[1] + 0.5, size - 1 - c_[0] + 0.5, "C", ha="center", va="center", fontsize=11,
                fontweight="bold", color="green")
    for v, done in zip(snap["victims"], snap["rescued"]):
        ax.text(v[1] + 0.5, size - 1 - v[0] + 0.5, "V" if not done else "v", ha="center", va="center",
                fontsize=12, fontweight="bold", color="royalblue" if not done else "gray")
    if path:
        xs = [c + 0.5 for (_, c) in path]
        ys = [size - 1 - r + 0.5 for (r, _) in path]
        ax.plot(xs, ys, color="magenta", lw=1.5, marker="o", markersize=2)
    r, c = snap["pos"]
    ax.add_patch(patches.Circle((c + 0.5, size - 1 - r + 0.5), 0.35, color="gold", ec="black", zorder=5))
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)


def plot_trajectories(success_traj, failure_traj, out_path: Path):
    """Each *_traj is a dict with keys snapshots (list of snapshot dicts), title."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, traj in zip(axes, [success_traj, failure_traj]):
        snap = traj["snapshots"][-1]
        path = [s["pos"] for s in traj["snapshots"]]
        draw_snapshot(ax, snap, path=path, title=traj["title"])
    fig.text(0.5, 0.01, "V = pending victim, v = rescued, C = charger, orange = hazard/fire, black = wall, "
             "magenta = robot path", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_gif(snapshots, out_path: Path, title_prefix=""):
    from matplotlib.animation import PillowWriter, FuncAnimation
    fig, ax = plt.subplots(figsize=(5, 5))

    def update(i):
        ax.clear()
        draw_snapshot(ax, snapshots[i], title=f"{title_prefix} step {snapshots[i]['step']}")
        return []

    anim = FuncAnimation(fig, update, frames=len(snapshots), interval=200)
    anim.save(out_path, writer=PillowWriter(fps=5))
    plt.close(fig)

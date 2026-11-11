"""
Training curves of one or more dpo.py runs, for the report.

  python plot.py outputs/dpo outputs/dpo_rpo            # -> outputs/curves.png
  ... --out figure.png

Four panels: loss, reward margin, preference accuracy, and the two implicit rewards on
the held-out pairs (solid = chosen, dashed = rejected). Thin lines are the training
batches (rolling mean over 5 steps), dots are the held-out pairs.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]     # fixed order: run 1, 2, 3, 4
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def label(args):
    name = "DPO" if not args["rpo_alpha"] else f"DPO + RPO (α={args['rpo_alpha']:g})"
    return f"{name}, β={args['beta']:g}"


def smooth(xs, k=5):
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="output directories of dpo.py")
    ap.add_argument("--out", default="outputs/curves.png")
    args = ap.parse_args()

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    panels = [("loss", "loss"), ("rewards/margins", "reward margin  (chosen − rejected)"),
              ("rewards/accuracies", "preference accuracy"),
              (None, "implicit reward  β·log π/π_ref   (solid: chosen, dashed: rejected)")]
    for run, color in zip(args.runs, COLORS):
        log = json.loads((Path(run) / "train_log.json").read_text())
        train = [h for h in log["log_history"] if "loss" in h]
        evals = [h for h in log["log_history"] if "eval_loss" in h]
        steps, esteps = [h["step"] for h in train], [h["step"] for h in evals]
        name = label(log["args"])
        for ax, (key, _) in zip(axes.flat, panels):
            if key is None:          # chosen and rejected rewards of the same run, held-out pairs
                ax.plot(esteps, [h["eval_rewards/chosen"] for h in evals], color=color, lw=2, marker="o", ms=5)
                ax.plot(esteps, [h["eval_rewards/rejected"] for h in evals], color=color, lw=2, ls="--",
                        marker="o", ms=5, mfc=SURFACE)
                continue
            ax.plot(steps, smooth([h[key] for h in train]), color=color, lw=1.2, alpha=0.6)
            ax.plot(esteps, [h["eval_" + key] for h in evals], color=color, lw=0, marker="o", ms=5,
                    label=name if key == "loss" else None)

    for ax, (key, title) in zip(axes.flat, panels):
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        if key in ("rewards/margins", None):
            ax.axhline(0, color=MUTED, lw=0.8)
    for ax in axes[1]:
        ax.set_xlabel("optimizer step")
    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.text(0.01, 0.005, "lines: training batches, rolling mean of 5 steps;  dots: held-out pairs",
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

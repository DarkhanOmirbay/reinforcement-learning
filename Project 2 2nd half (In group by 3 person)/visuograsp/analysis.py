"""Aggregate all runs and evaluations into tables, statistics and figures (brief 8).

    python -m visuograsp.analysis

Statistics: mean over seeds with a 95% bootstrap confidence interval; comparisons as the difference of means with an
exact two-sided permutation test over seeds, Holm-corrected within each experiment. Works with whatever stages have
finished (missing configurations are skipped).
"""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS, RES, FIG = ROOT / "runs", ROOT / "results", ROOT / "figures"
LABEL = {"A_M1": "SAC, M1 (CV-confirmed, D2), synergy-4 (main)", "A_M0": "M0 privileged contact",
         "A_M2": "M2 (+ detector probabilities)", "A_M3": "M3 (+ ensemble, uncertainty penalty)",
         "A_M1_K1": "K = 1, no hysteresis", "A_M1_K5": "K = 5", "A_M1_td3": "TD3", "A_M1_ppo": "PPO",
         "A_M1_joint": "16 joint actions", "A_M1_syn2": "2 synergies", "A_M1_sparse": "sparse reward",
         "A_M1_nocontact": "no contact term", "A_M1_noopp": "no opposition bonus", "A_M1_allcv": "all-CV reward",
         "A_M1_curriculum": "curriculum (large shapes first)", "B_M1": "level B, M1", "B_M0": "level B, M0"}
COMPARISONS = {   # experiment: [(treatment, reference)]
    "E2 contact modes (level A)": [("A_M0", "A_M1"), ("A_M2", "A_M1"), ("A_M3", "A_M1")],
    "E2 contact modes (level B)": [("B_M0", "B_M1")],
    "E3 confirmation rule": [("A_M1_K1", "A_M1"), ("A_M1_K5", "A_M1")],
    "E5 algorithms": [("A_M1_td3", "A_M1"), ("A_M1_ppo", "A_M1")],
    "E6 action spaces": [("A_M1_joint", "A_M1"), ("A_M1_syn2", "A_M1")],
    "E8 reward ablations": [("A_M1_sparse", "A_M1"), ("A_M1_nocontact", "A_M1"), ("A_M1_noopp", "A_M1"),
                            ("A_M1_allcv", "A_M1")],
    "Curriculum": [("A_M1_curriculum", "A_M1")],
    "Level B vs level A (M1)": [("B_M1", "A_M1")],
}
CURVE_GROUPS = {"E2 (level A): contact modes": ["A_M1", "A_M0", "A_M2", "A_M3"],
                "E3: confirmation rule": ["A_M1", "A_M1_K1", "A_M1_K5"],
                "E5: algorithms": ["A_M1", "A_M1_td3", "A_M1_ppo"],
                "E6: action spaces": ["A_M1", "A_M1_syn2", "A_M1_joint"],
                "E8: reward ablations": ["A_M1", "A_M1_sparse", "A_M1_nocontact", "A_M1_noopp", "A_M1_allcv"],
                "Curriculum": ["A_M1", "A_M1_curriculum"],
                "Level B": ["B_M1", "B_M0"]}


# ----------------------------------------------------------------------------------------------- statistics
def bootstrap_ci(x, n=10_000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float(x[0]),) * 3 if len(x) else (np.nan,) * 3
    boots = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(axis=1)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def permutation_test(a, b):
    """Exact two-sided permutation test of mean(a) - mean(b) over all splits of the pooled seeds."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled, obs = np.concatenate([a, b]), abs(a.mean() - b.mean())
    count = total = 0
    for idx in itertools.combinations(range(len(pooled)), len(a)):
        m = np.zeros(len(pooled), bool)
        m[list(idx)] = True
        count += abs(pooled[m].mean() - pooled[~m].mean()) >= obs - 1e-12
        total += 1
    return count / total


def holm(p):
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def fmt(m, lo, hi, pct=True):
    k = 100 if pct else 1
    return f"{k * m:.0f} [{k * lo:.0f}, {k * hi:.0f}]" if pct else f"{m:.1f} [{lo:.1f}, {hi:.1f}]"


# ----------------------------------------------------------------------------------------------- loading
def load_runs():
    runs = {}
    for f in sorted(RUNS.glob("*/seed*/final.json")):
        name, seed = f.parent.parent.name, int(f.parent.name[4:])
        d = json.loads(f.read_text())
        ev = list(csv.DictReader(open(f.parent / "eval.csv")))
        ep = list(csv.DictReader(open(f.parent / "episodes.csv")))
        runs.setdefault(name, {})[seed] = {"final": d, "eval": ev, "episodes": ep}
    return runs


def load_eval_runs():
    p = RES / "eval_runs.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def steps_to(ev, thr):
    for r in ev:
        if float(r["success"]) >= thr:
            return int(r["step"])
    return None


# ----------------------------------------------------------------------------------------------- figures
COLORS = ["tab:blue", "tab:gray", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]


def training_curve(seed_runs, window=40, grid=None):
    """Trailing mean of training-episode success, interpolated on a step grid, one row per seed."""
    rows = []
    for r in seed_runs.values():
        step = np.array([int(e["step"]) for e in r["episodes"]])
        succ = np.array([int(e["success"]) for e in r["episodes"]], float)
        if len(step) == 0:
            continue
        ma = np.array([succ[max(0, i - window + 1): i + 1].mean() for i in range(len(succ))])
        rows.append(np.interp(grid, step, ma, left=np.nan, right=np.nan))
    return np.array(rows)


def fig_curves(runs, path):
    groups = [(t, [c for c in cs if c in runs]) for t, cs in CURVE_GROUPS.items()]
    groups = [(t, cs) for t, cs in groups if len(cs) > 1 or (cs and t == "Level B")]
    if not groups:
        return
    cols = 2
    rows = int(np.ceil(len(groups) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.4 * rows), squeeze=False)
    for ax in axes.ravel()[len(groups):]:
        ax.axis("off")
    for ax, (title, cs) in zip(axes.ravel(), groups):
        for c, color in zip(cs, COLORS):
            total = max(json.loads((RUNS / c / f"seed{s}" / "config.json").read_text())["steps"] for s in runs[c])
            grid = np.linspace(0, total, 120)
            ys = training_curve(runs[c], grid=grid)
            if len(ys) == 0:
                continue
            m = np.nanmean(ys, axis=0)
            ax.plot(grid, m, color=color, lw=1.8, label=f"{LABEL.get(c, c)} ({len(ys)} seeds)")
            if len(ys) > 1:
                ax.fill_between(grid, np.nanmin(ys, axis=0), np.nanmax(ys, axis=0), color=color, alpha=0.15)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("environment steps")
        ax.set_ylabel("GT success (training episodes,\n40-episode trailing mean)")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_final_bars(table, path):
    names = [n for n in LABEL if n in table]
    if not names:
        return
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(names))
    gt = np.array([table[n]["success"] for n in names])
    cv = np.array([table[n]["cv_success"] for n in names])
    ax.bar(x - 0.2, [g[0] for g in gt], 0.4, yerr=[[g[0] - g[1] for g in gt], [g[2] - g[0] for g in gt]],
           color="tab:blue", capsize=3, label="ground-truth success (95% CI over seeds)")
    ax.bar(x + 0.2, [c[0] for c in cv], 0.4, color="tab:blue", alpha=0.4, hatch="//", label="CV success")
    for n, xi in zip(names, x):
        ax.scatter(np.full(len(table[n]["per_seed"]), xi - 0.2), table[n]["per_seed"], s=10, color="k", zorder=3)
    ax.set_xticks(x, [LABEL[n].split(" (")[0] if n != "A_M1" else "main (M1)" for n in names], rotation=35, ha="right",
                  fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("final success (60 test episodes per seed)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_e4(runs, path):
    names = [n for n in LABEL if n in runs]
    if not names:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for k, n in enumerate(names):
        gt = [r["final"]["summary"]["success"] for r in runs[n].values()]
        cv = [r["final"]["summary"]["cv_success"] for r in runs[n].values()]
        axes[0].scatter(gt, cv, s=22, color=COLORS[k % len(COLORS)], marker="os^Dv<>"[k // len(COLORS) % 7],
                        label=LABEL[n].split(" (")[0] if n != "A_M1" else "main (M1)")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("ground-truth success")
    axes[0].set_ylabel("CV success")
    axes[0].set_title("E4: per-seed CV vs ground-truth success (above the line = CV over-reports)", fontsize=9)
    axes[0].legend(fontsize=6, ncol=2)
    fc = [np.mean([r["final"]["summary"]["false_confirmed_episode"] for r in runs[n].values()]) for n in names]
    ff = [np.mean([r["final"]["summary"]["false_confirmed_frames"] for r in runs[n].values()]) for n in names]
    x = np.arange(len(names))
    axes[1].bar(x - 0.2, fc, 0.4, color="tab:red", label="false-confirmed episodes (CV success, GT failure)")
    axes[1].bar(x + 0.2, ff, 0.4, color="tab:orange", label="frames with a false confirmed contact")
    axes[1].set_xticks(x, [n for n in names], rotation=45, ha="right", fontsize=7)
    axes[1].set_title("E4: exploitation indicators (final evaluation)", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


EVAL_POLICIES = {"A_M1": ("SAC M1, synergy-4 (main)", "tab:blue"), "A_M1_syn2": ("SAC M1, synergy-2", "tab:green"),
                 "B_M1": ("SAC M1, level B", "tab:purple"), "A_M0": ("SAC M0 (privileged)", "tab:gray"),
                 "scripted": ("scripted claw grasp", "tab:olive")}


def fig_eval_conditions(evals, conds, path, title):
    pols = [p for p in EVAL_POLICIES if any(e["policy"] == p and e["condition"] in conds for e in evals)]
    if not pols:
        return {}
    out = {}
    width = 0.8 / len(pols)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    x = np.arange(len(conds))
    for k, p in enumerate(pols):
        vals = []
        for c in conds:
            s = [e["summary"]["success"] for e in evals if e["policy"] == p and e["condition"] == c]
            vals.append(bootstrap_ci(s) if s else (np.nan,) * 3)
        out[p] = dict(zip(conds, vals))
        m = np.array([v[0] for v in vals])
        err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
        ax.bar(x + (k - (len(pols) - 1) / 2) * width, m, width, yerr=np.nan_to_num(err), capsize=2,
               color=EVAL_POLICIES[p][1], label=EVAL_POLICIES[p][0])
    ax.set_xticks(x, conds, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ground-truth success")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, ncol=len(pols))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------------------------- main
def main():
    runs = load_runs()
    evals = load_eval_runs()
    FIG.mkdir(exist_ok=True)
    table, lines = {}, ["# VisuoGrasp results", ""]
    lines += ["## Final ground-truth success per configuration", "",
              "| configuration | seeds | GT success % [95% CI] | CV success % | false-confirmed episodes % | return | "
              "steps to 50% eval success (median) | minutes per run |", "|---|---|---|---|---|---|---|---|"]
    for n in [n for n in LABEL if n in runs] + [n for n in runs if n not in LABEL]:
        seeds = runs[n]
        succ = [r["final"]["summary"]["success"] for r in seeds.values()]
        cv = [r["final"]["summary"]["cv_success"] for r in seeds.values()]
        fce = [r["final"]["summary"]["false_confirmed_episode"] for r in seeds.values()]
        ret = [r["final"]["summary"]["return"] for r in seeds.values()]
        st = [steps_to(r["eval"], 0.5) for r in seeds.values()]
        reached = [s for s in st if s is not None]
        table[n] = {"success": bootstrap_ci(succ), "cv_success": bootstrap_ci(cv), "per_seed": succ,
                    "false_confirmed_episode": float(np.mean(fce))}
        lines.append(f"| {LABEL.get(n, n)} | {len(seeds)} | {fmt(*table[n]['success'])} | {fmt(*table[n]['cv_success'])}"
                     f" | {100 * np.mean(fce):.0f} | {np.mean(ret):.0f} | "
                     f"{(f'{int(np.median(reached)):,} ({len(reached)}/{len(st)} seeds)') if reached else 'not reached'} | "
                     f"{np.mean([r['final']['wall'] for r in seeds.values()]) / 60:.0f} |")
    lines += ["", "## Comparisons (difference of mean GT success; exact permutation test over seeds, Holm within "
                  "each experiment)", "", "| experiment | treatment | reference | difference (pp) | p | p (Holm) |",
              "|---|---|---|---|---|---|"]
    comparisons = {}
    for exp, pairs in COMPARISONS.items():
        rows = [(t, r) for t, r in pairs if t in runs and r in runs]
        if not rows:
            continue
        ps, diffs = [], []
        for t, r in rows:
            a = [x["final"]["summary"]["success"] for x in runs[t].values()]
            b = [x["final"]["summary"]["success"] for x in runs[r].values()]
            ps.append(permutation_test(a, b))
            diffs.append(np.mean(a) - np.mean(b))
        for (t, r), d, p, ph in zip(rows, diffs, ps, holm(np.array(ps))):
            comparisons[f"{t} vs {r}"] = {"difference": d, "p": p, "p_holm": ph}
            lines.append(f"| {exp} | {LABEL.get(t, t)} | {LABEL.get(r, r)} | {100 * d:+.0f} | {p:.3f} | {ph:.3f} |")
    e7 = fig_eval_conditions(evals, ["test1", "test2", "test3_ycb"], FIG / "e7_generalization.png",
                             "E7: generalization (test-1: 3/9 cm and extreme aspect; test-2: unseen shapes; test-3: YCB)")
    e9 = fig_eval_conditions(evals, ["nominal", "noise_x2", "light_dim", "light_bright", "camera_error", "mass_x2",
                                     "friction_half"],
                             FIG / "e9_robustness.png", "E9: robustness to test-time shifts (training families)")
    for title, res in (("E7 generalization", e7), ("E9 robustness", e9)):
        if not res:
            continue
        conds = list(next(iter(res.values())))
        lines += ["", f"## {title} (GT success %, mean over seeds [95% CI])", "",
                  "| policy | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for p, vals in res.items():
            lines.append(f"| {p} | " + " | ".join(fmt(*vals[c]) if vals[c][0] == vals[c][0] else "-" for c in conds) + " |")
    e1 = RES / "e1_detectors.md"
    if e1.exists():
        lines += ["", "## E1 detector benchmark", "", e1.read_text()]
    fig_curves(runs, FIG / "learning_curves.png")
    fig_final_bars(table, FIG / "final_success.png")
    fig_e4(runs, FIG / "e4_exploitation.png")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    (RES / "summary.json").write_text(json.dumps({"table": table, "comparisons": comparisons, "e7": e7, "e9": e9},
                                                 indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

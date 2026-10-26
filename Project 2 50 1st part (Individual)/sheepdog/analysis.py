"""Figures and tables for experiments E1-E7.

  python -m sheepdog.analysis --runs runs --eval results/eval.jsonl --figures figures --tables results

Statistics: means with 95% percentile-bootstrap intervals over seeds, the interquartile mean (Agarwal et al. 2021),
and exact two-sided permutation tests on the difference of seed means with Holm correction (no SciPy needed).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ALGO_COLOR = {"dqn": PALETTE[0], "td3": PALETTE[1], "sac": PALETTE[2], "heuristic": INK_2, "random": "#a8a7a1",
              "dqn_varsize": "#8db8ec", "td3_varsize": "#f4a582", "sac_varsize": "#76d3b0"}   # lighter = same family
LABEL = {"dqn": "DQN (Double+Dueling+PER)", "td3": "TD3", "sac": "SAC (learned α)",
         "dqn_vanilla": "DQN vanilla", "dqn_double": "+ Double", "dqn_dueling": "+ Dueling", "dqn_per": "+ PER",
         "td3_no_twin": "TD3 w/o twin critics", "td3_no_delay": "TD3 w/o delayed updates",
         "td3_no_smoothing": "TD3 w/o target smoothing", "sac_fixed_alpha": "SAC (fixed α=0.2)",
         "dqn_sparse": "DQN, sparse reward", "td3_sparse": "TD3, sparse reward", "sac_sparse": "SAC, sparse reward",
         "heuristic": "Heuristic shepherd", "random": "Random dog",
         "dqn_varsize": "DQN, trained on 10-20 sheep", "td3_varsize": "TD3, trained on 10-20 sheep",
         "sac_varsize": "SAC, trained on 10-20 sheep"}
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": INK_2, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "font.size": 9, "legend.frameon": False})


# ----------------------------------------------------------------------------------------------- statistics
def bootstrap_ci(x, stat=np.mean, n=10_000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    boots = stat(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return float(stat(x)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def iqm(x, axis=None):
    x = np.sort(np.asarray(x, dtype=float), axis=-1)
    n = x.shape[-1]
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return x[..., lo:hi].mean(axis=-1)


def permutation_test(a, b):
    """Exact two-sided permutation test of mean(a) - mean(b) (all splits of the pooled seeds)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    count = total = 0
    for idx in itertools.combinations(range(len(pooled)), len(a)):
        mask = np.zeros(len(pooled), bool)
        mask[list(idx)] = True
        count += abs(pooled[mask].mean() - pooled[~mask].mean()) >= obs - 1e-12
        total += 1
    return count / total


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


# ----------------------------------------------------------------------------------------------- loading
def load_runs(runs_dir):
    runs = {}
    for final in sorted(Path(runs_dir).glob("*/seed*/final.json")):
        d = final.parent
        evals = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines() if '"type": "eval"' in l]
        fin = json.loads(final.read_text())
        runs.setdefault(d.parent.name, []).append({"seed": int(d.name[4:]), "evals": evals, "final": fin})
    return runs


def load_eval(path):
    """All evaluation records: the given file plus any results/eval_*.jsonl written by parallel evaluation."""
    path = Path(path)
    files = sorted(set(path.parent.glob("eval*.jsonl")) | ({path} if path.exists() else set()))
    return [json.loads(l) for f in files for l in f.read_text().splitlines()]


def curve(runs, key, smooth=1):
    """Step grid and per-seed matrix of an eval metric (missing values as NaN)."""
    steps = sorted({e["step"] for r in runs for e in r["evals"]})
    m = np.full((len(runs), len(steps)), np.nan)
    for i, r in enumerate(runs):
        for e in r["evals"]:
            v = e.get(key)
            if v is not None:
                m[i, steps.index(e["step"])] = v
    if smooth > 1:   # trailing moving average over the last `smooth` evaluations (no padding at the edges)
        m = np.array([[np.nanmean(row[max(0, j - smooth + 1):j + 1]) for j in range(len(row))] for row in m])
    return np.array(steps), m


def band(ax, x, m, color, label, lw=1.8):
    mean = np.nanmean(m, axis=0)
    if m.shape[0] > 1:
        rng = np.random.default_rng(0)
        boots = np.nanmean(m[rng.integers(0, m.shape[0], size=(2000, m.shape[0]))], axis=1)
        lo, hi = np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0)
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(x, mean, color=color, lw=lw, label=label)


def final_metric(runs, key):
    return [r["final"]["summary"][key] for r in runs if r["final"]["summary"].get(key) is not None]


def fmt_ci(x, pct=False, digits=1):
    m, lo, hi = bootstrap_ci(x)
    if np.isnan(m):
        return "n/a"
    s = 100.0 if pct else 1.0
    return f"{m * s:.{digits}f} [{lo * s:.{digits}f}, {hi * s:.{digits}f}]"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def same_seeds(runs, names):
    """Restrict every run list to the seeds all the named variants share (paired, fair comparison)."""
    present = [n for n in names if n in runs]
    if not present:
        return {}
    common = set.intersection(*[{r["seed"] for r in runs[n]} for n in present])
    return {n: [r for r in runs[n] if r["seed"] in common] for n in present}


def baseline_ref(evals, run, cond="main", key="success_rate"):
    vals = [r[key] for r in evals if r["run"] == run and r["condition"] == cond]
    return float(np.mean(vals)) if vals else None


# ----------------------------------------------------------------------------------------------- figures
def fig_curves(runs, names, path, evals=None, title_suffix=""):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, (key, ylabel) in enumerate([("success_rate", "success rate (all sheep penned)"), ("return", "episode return")]):
        ax = axes[k]
        for i, n in enumerate(names):
            if n not in runs:
                continue
            x, m = curve(runs[n], key)
            band(ax, x / 1000, m, ALGO_COLOR.get(n, PALETTE[i % len(PALETTE)]), f"{LABEL.get(n, n)} (n={len(runs[n])})")
        if evals:
            for b in ("heuristic", "random"):
                v = baseline_ref(evals, b, key=key)
                if v is not None:
                    ax.axhline(v, color=ALGO_COLOR[b], ls="--", lw=1, label=LABEL[b])
        ax.set_xlabel("environment steps (thousands)")
        ax.set_title(ylabel + title_suffix)
    axes[0].set_ylim(-0.02, 1.02)
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_family_curves(runs, families, path, key="success_rate"):
    fig, axes = plt.subplots(1, len(families), figsize=(4.2 * len(families), 3.4), sharey=True)
    for ax, (title, names) in zip(np.atleast_1d(axes), families):
        for i, n in enumerate(names):
            if n in runs:
                x, m = curve(runs[n], key)
                band(ax, x / 1000, m, PALETTE[i % len(PALETTE)], f"{LABEL.get(n, n)} (n={len(runs[n])})")
        ax.set_title(title)
        ax.set_xlabel("environment steps (thousands)")
        ax.legend(fontsize=7, loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel(key.replace("_", " "))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_bars(groups, path, ylabel, pct=True):
    """groups: list of (group title, [(label, values, color)])."""
    fig, axes = plt.subplots(1, len(groups), figsize=(3.6 * len(groups), 3.4), sharey=True,
                             gridspec_kw={"width_ratios": [max(1, len(g[1])) for g in groups]})
    for ax, (title, bars) in zip(np.atleast_1d(axes), groups):
        for i, (label, vals, color) in enumerate(bars):
            m, lo, hi = bootstrap_ci(vals)
            s = 100 if pct else 1
            ax.bar(i, m * s, color=color, width=0.7, edgecolor=SURFACE, linewidth=2)
            if not np.isnan(lo):
                ax.errorbar(i, m * s, yerr=[[m * s - lo * s], [hi * s - m * s]], color=INK, capsize=3, lw=1)
            ax.scatter(np.full(len(vals), i) + np.linspace(-0.15, 0.15, len(vals)), np.asarray(vals) * s,
                       s=10, color=INK, zorder=3, alpha=0.6)
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([b[0] for b in bars], rotation=25, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--eval", default="results/eval.jsonl")
    p.add_argument("--figures", default="figures")
    p.add_argument("--tables", default="results")
    args = p.parse_args()
    runs, evals = load_runs(args.runs), load_eval(args.eval)
    fig_dir, tab_dir = Path(args.figures), Path(args.tables)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    report = []
    main_algos = [a for a in ("dqn", "td3", "sac") if a in runs]

    # ---------------- E1 main comparison
    fig_curves(runs, main_algos, fig_dir / "e1_learning_curves.png", evals)
    rows = []
    for a in main_algos:
        r = runs[a]
        succ = final_metric(r, "success_rate")
        rows.append([LABEL[a], len(r), fmt_ci(succ, pct=True), f"{100 * iqm(succ):.1f}",
                     fmt_ci(final_metric(r, "frac_penned"), pct=True), fmt_ci(final_metric(r, "return")),
                     fmt_ci(final_metric(r, "steps_to_success"), digits=0)])
    for b in ("heuristic", "random"):
        recs = [x for x in evals if x["run"] == b and x["condition"] == "main"]
        if recs:
            x = recs[0]
            rows.append([LABEL[b], "-", f"{100 * x['success_rate']:.1f}", "-", f"{100 * x['frac_penned']:.1f}",
                         f"{x['return']:.1f}", "n/a" if x["steps_to_success"] is None else f"{x['steps_to_success']:.0f}"])
    report.append("## E1: main comparison (level 2, final policy, 30 evaluation episodes per seed)\n\n" + md_table(
        ["method", "seeds", "success % [95% CI]", "IQM success %", "sheep penned %", "return", "decisions to success"],
        rows))
    tests = []
    pairs = list(itertools.combinations(main_algos, 2))
    for metric in ("success_rate", "return"):
        ps = [permutation_test(final_metric(runs[a], metric), final_metric(runs[b], metric)) for a, b in pairs]
        for (a, b), pv, padj in zip(pairs, ps, holm(np.array(ps)) if ps else []):
            da = np.mean(final_metric(runs[a], metric)) - np.mean(final_metric(runs[b], metric))
            tests.append([metric, f"{LABEL[a]} - {LABEL[b]}", f"{da:+.3f}", f"{pv:.3f}", f"{padj:.3f}"])
    if tests:
        report.append("Exact permutation tests over seeds (Holm-corrected within each metric):\n\n" + md_table(
            ["metric", "difference", "mean diff", "p", "p (Holm)"], tests))

    # ---------------- E6 sample efficiency and compute: return vs steps and vs wall-clock; time to a target
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    rows = []
    for a in main_algos:
        x, ret = curve(runs[a], "return")
        _, wall = curve(runs[a], "wall")
        band(axes[0], x / 1000, ret, ALGO_COLOR[a], LABEL[a])
        band(axes[1], np.nanmean(wall, axis=0) / 60, ret, ALGO_COLOR[a], LABEL[a])
        _, m = curve(runs[a], "success_rate", smooth=3)
        steps_to, wall_to, reached = [], [], 0
        for i in range(m.shape[0]):
            hit = np.flatnonzero(m[i] >= 0.7)
            if len(hit):
                reached += 1
                steps_to.append(x[hit[0]])
                wall_to.append(wall[i, hit[0]] / 60)
        rows.append([LABEL[a], f"{reached}/{m.shape[0]}", fmt_ci(steps_to, digits=0) if steps_to else "not reached",
                     fmt_ci(wall_to) if wall_to else "-",
                     f"{np.mean([r['final']['wall'] for r in runs[a]]) / 60:.1f}",
                     f"{np.mean([r['final']['steps'] for r in runs[a]]) / np.mean([r['final']['wall'] for r in runs[a]]):.0f}"])
    axes[0].set_xlabel("environment steps (thousands)")
    axes[1].set_xlabel("wall-clock time on one CPU core (minutes)")
    axes[0].set_ylabel("episode return")
    axes[0].set_title("return vs environment steps")
    axes[1].set_title("return vs wall-clock time")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "e6_sample_efficiency.png", dpi=150)
    plt.close(fig)
    report.append("## E6: sample efficiency and compute (time to a 70% success rate, 3-evaluation moving average)\n\n"
                  + md_table(["method", "seeds reaching target", "steps to target", "minutes to target",
                              "minutes per run", "steps per second"], rows))

    # ---------------- E2 ablations
    families = [("DQN", ["dqn_vanilla", "dqn_double", "dqn_dueling", "dqn_per", "dqn"]),
                ("TD3", ["td3", "td3_no_twin", "td3_no_delay", "td3_no_smoothing"]),
                ("SAC", ["sac", "sac_fixed_alpha"])]
    fams = [(t, [n for n in names if n in runs]) for t, names in families]
    fams = [f for f in fams if f[1]]
    e2runs = {}
    for t, names in fams:
        e2runs.update(same_seeds(runs, names))
    if fams:
        fig_family_curves(e2runs, fams, fig_dir / "e2_ablation_curves.png")
        fig_bars([(t, [(LABEL[n],
                        final_metric(e2runs[n], "success_rate"), PALETTE[i % 8]) for i, n in enumerate(names)])
                  for t, names in fams], fig_dir / "e2_ablation_bars.png", "final success rate (%)")
        rows, tests = [], []
        for t, names in fams:
            ref = {"DQN": "dqn_vanilla", "TD3": "td3", "SAC": "sac"}[t]
            for n in names:
                succ = final_metric(e2runs[n], "success_rate")
                ret = final_metric(e2runs[n], "return")
                _, sd = curve(e2runs[n], "success_rate")
                late = sd[:, -5:]
                stability = float(np.nanmean(np.nanstd(late, axis=1))) if late.size else np.nan
                if n != ref and ref in e2runs:
                    p = permutation_test(succ, final_metric(e2runs[ref], "success_rate"))
                    tests.append(p)
                    ptxt = f"{p:.3f}"
                else:
                    ptxt = "(reference)"
                rows.append([t, LABEL[n], len(e2runs[n]), fmt_ci(succ, pct=True), fmt_ci(ret),
                             f"{100 * stability:.1f}", ptxt])
        report.append("## E2: ablations (final policy; all variants of a family on the same seeds). Stability = mean over seeds of the std of the last 5 "
                      "evaluations' success rate (percentage points; lower is steadier). p: exact permutation test "
                      "on final success vs the family reference (uncorrected).\n\n" + md_table(
                          ["family", "variant", "seeds", "success % [95% CI]", "return", "late-training std (pp)", "p"], rows))

    # ---------------- E4 reward design
    pairs4 = [(a, f"{a}_sparse") for a in ("dqn", "td3", "sac") if a in runs and f"{a}_sparse" in runs]
    if pairs4:
        fig, axes = plt.subplots(1, len(pairs4), figsize=(4.2 * len(pairs4), 3.4), sharey=True)
        rows = []
        for ax, (a, s) in zip(np.atleast_1d(axes), pairs4):
            pr = same_seeds(runs, [a, s])
            for n, ls_color in ((a, ALGO_COLOR[a]), (s, INK_2)):
                x, m = curve(pr[n], "frac_penned")
                band(ax, x / 1000, m, ls_color, "shaped (brief)" if n == a else "sparse (events only)")
                rows.append([LABEL[a].split(" (")[0], "shaped" if n == a else "sparse", len(pr[n]),
                             fmt_ci(final_metric(pr[n], "success_rate"), pct=True),
                             fmt_ci(final_metric(pr[n], "frac_penned"), pct=True)])
            ax.set_title(LABEL[a].split(" (")[0])
            ax.set_xlabel("environment steps (thousands)")
            ax.legend(fontsize=8, loc="upper left")
        np.atleast_1d(axes)[0].set_ylabel("fraction of sheep penned")
        fig.tight_layout()
        fig.savefig(fig_dir / "e4_reward_design.png", dpi=150)
        plt.close(fig)
        report.append("## E4: sparse vs shaped reward (final policy; sparse = +10 per penned sheep, +50 when done, "
                      "-5 per lost sheep only)\n\n" + md_table(
                          ["algorithm", "reward", "seeds", "success % [95% CI]", "sheep penned %"], rows))
    beh_path = Path(args.tables) / "behaviour.json"
    if beh_path.exists():
        beh = json.loads(beh_path.read_text())
        rows = [[LABEL.get(n, n).split(" (")[0] if "_sparse" not in n else LABEL[n], b["seeds"],
                 f"{100 * b['barking_share']:.0f}", f"{100 * b['speed']:.0f}", f"{b['dog_flock_distance']:.1f}",
                 f"{b['spread']:.1f}", f"{b['decisions']:.0f}"] for n, b in beh.items()]
        report.append("## E4: behaviour of the shaped vs event-only policies (same 30 test episodes, seeds 0-2)\n\n"
                      + md_table(["policy", "seeds", "decisions barking %", "dog speed % of max",
                                  "dog-to-flock distance", "flock spread", "decisions per episode"], rows))

    # ---------------- E3 generalization and E5 robustness (from results/eval*.jsonl)
    if evals:
        def by(run, cond, key):
            return [x[key] for x in evals if x["run"] == run and x["condition"] == cond]
        varsize = [f"{a}_varsize" for a in ("dqn", "td3", "sac") if any(x["run"] == f"{a}_varsize" for x in evals)]
        baselines = [b for b in ("heuristic", "random") if any(x["run"] == b for x in evals)]
        who3 = list(main_algos) + varsize + baselines
        conds3 = [("main", "level 2 (20 sheep)"), ("unseen_layouts", "unseen layouts"),
                  ("sheep_40", "40 sheep"), ("sheep_40_unseen", "40 sheep + unseen"), ("level3", "level 3 (wolf, noise)")]
        rows, rows_ret = [], []
        for w in who3:
            row, row_ret = [LABEL[w]], [LABEL[w]]
            for c, _ in conds3:
                v, fp, rt = by(w, c, "success_rate"), by(w, c, "frac_penned"), by(w, c, "return")
                row.append(f"{100 * np.mean(v):.0f} / {100 * np.mean(fp):.0f}" if v else "n/a")
                row_ret.append(f"{np.mean(rt):.0f}" if rt else "n/a")
            rows.append(row)
            rows_ret.append(row_ret)
        report.append("## E3: generalization (success % / sheep penned %, mean over seeds, 30 test episodes each)\n\n"
                      + md_table(["method"] + [n for _, n in conds3], rows))
        report.append("## E3: return on the same configurations\n\n" + md_table(["method"] + [n for _, n in conds3], rows_ret))
        fig, ax = plt.subplots(figsize=(10, 3.6))
        width = 0.84 / max(1, len(who3))
        for i, w in enumerate(who3):
            means = [np.mean(by(w, c, "frac_penned")) if by(w, c, "frac_penned") else np.nan for c, _ in conds3]
            ax.bar(np.arange(len(conds3)) + i * width, np.array(means) * 100, width,
                   color=ALGO_COLOR.get(w, PALETTE[i]), label=LABEL[w], edgecolor=SURFACE, linewidth=1.2)
        ax.set_xticks(np.arange(len(conds3)) + width * (len(who3) - 1) / 2)
        ax.set_xticklabels([n for _, n in conds3])
        ax.set_ylabel("sheep penned (%)")
        ax.set_title("E3: generalization to unseen layouts, larger flocks and level 3")
        ax.legend(fontsize=7, ncol=4 if len(who3) > 5 else len(who3), loc="upper right")
        ax.set_ylim(0, 115)
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "e3_generalization.png", dpi=150)
        plt.close(fig)

        who5 = list(main_algos) + baselines
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
        rows = []
        for ax, (prefix, levels, xlabel) in zip(axes, [("obs_noise_", (0.02, 0.05, 0.1, 0.2), "observation noise std"),
                                                       ("speed_jitter_", (0.1, 0.2, 0.3, 0.4), "sheep speed variation (±)")]):
            for i, w in enumerate(who5):
                series = [by(w, "main", "return")] + [by(w, f"{prefix}{l}", "return") for l in levels]
                penned = [by(w, "main", "frac_penned")] + [by(w, f"{prefix}{l}", "frac_penned") for l in levels]
                if not all(series):
                    continue
                xs = [0.0, *levels]
                stats = [bootstrap_ci(v) for v in series]
                ax.plot(xs, [s_[0] for s_ in stats], marker="o", ms=5, color=ALGO_COLOR.get(w, PALETTE[i]),
                        label=LABEL[w], lw=1.8)
                if len(series[0]) > 1:
                    ax.fill_between(xs, [s_[1] for s_ in stats], [s_[2] for s_ in stats],
                                    color=ALGO_COLOR.get(w, PALETTE[i]), alpha=0.15, lw=0)
                rows.append([LABEL[w], prefix.rstrip("_")] + [f"{s_[0]:.0f} ({100 * np.mean(p_):.0f}%)"
                                                             for s_, p_ in zip(stats, penned)])
            ax.set_xlabel(xlabel)
        axes[0].set_ylabel("episode return")
        axes[0].set_title("E5: return under observation noise")
        axes[1].set_title("E5: return under sheep speed variation")
        axes[1].legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(fig_dir / "e5_robustness.png", dpi=150)
        plt.close(fig)
        report.append("## E5: robustness (return, with sheep penned % in brackets, at increasing perturbation)\n\n"
                      + md_table(["method", "perturbation", "none", "level 1", "level 2", "level 3", "level 4"], rows))

    # ---------------- E7 diagnostics (family comparisons on the same seeds as E2)
    diag = {**runs, **e2runs}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, (title, names, key) in zip(axes, [("DQN: Q(s0,a0) - discounted return", ["dqn_vanilla", "dqn_double", "dqn_dueling", "dqn_per", "dqn"], "q_bias"),
                                              ("TD3: Q1(s0,mu(s0)) - discounted return", ["td3", "td3_no_twin"], "q_bias"),
                                              ("SAC: soft Q - soft return", ["sac", "sac_fixed_alpha"], "soft_q_bias")]):
        for i, n in enumerate([n for n in names if n in diag]):
            x, m = curve(diag[n], key)
            band(ax, x / 1000, m, PALETTE[i], LABEL[n])
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("environment steps (thousands)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("estimation bias (positive = overestimation)")
    fig.tight_layout()
    fig.savefig(fig_dir / "e7_q_bias.png", dpi=150)
    plt.close(fig)
    rows = []
    for n in ["dqn_vanilla", "dqn_double", "dqn_dueling", "dqn_per", "dqn", "td3", "td3_no_twin", "td3_no_delay",
              "td3_no_smoothing", "sac", "sac_fixed_alpha"]:
        if n in diag:
            key = "soft_q_bias" if n.startswith("sac") else "q_bias"
            x, m = curve(diag[n], key)
            rows.append([LABEL[n], fmt_ci(np.nanmean(m, axis=1)), fmt_ci(np.nanmean(np.abs(m), axis=1))])
    if rows:
        report.append("## E7: estimation bias of the critic at the start state, averaged over training "
                      "(mean over seeds [95% CI])\n\n" + md_table(["variant", "mean bias", "mean absolute bias"], rows))
    sac_like = [n for n in ("sac", "sac_fixed_alpha") if n in runs]
    if sac_like:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
        for i, n in enumerate(sac_like):
            for ax, key in zip(axes, ("entropy", "alpha")):
                x, m = curve(runs[n], key)
                band(ax, x / 1000, m, PALETTE[i], LABEL[n])
        axes[0].axhline(-3.0, color=INK_2, ls="--", lw=1, label="target entropy = -3")
        axes[0].set_title("SAC policy entropy (batch estimate of -log pi)")
        axes[1].set_title("SAC temperature alpha")
        for ax in axes:
            ax.set_xlabel("environment steps (thousands)")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "e7_sac_entropy.png", dpi=150)
        plt.close(fig)
    # failure cases of the final policies
    rows = []
    for a in main_algos:
        eps = [e for r in runs[a] for e in r["final"]["episodes"]]
        fails = [e for e in eps if not e["success"]]
        none = sum(e["frac_penned"] == 0 for e in fails)
        partial = sum(0 < e["frac_penned"] < 1 for e in fails)
        rows.append([LABEL[a], len(eps), len(fails), none, partial,
                     f"{100 * np.mean([e['frac_penned'] for e in fails]):.0f}" if fails else "-"])
    report.append("## E7: failure cases of the final policies (all seeds pooled)\n\n" + md_table(
        ["method", "episodes", "failures", "no sheep penned", "some penned", "mean penned % in failures"], rows))

    (tab_dir / "summary.md").write_text("# Results summary (generated by sheepdog.analysis)\n\n" + "\n".join(report))
    print((tab_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()

"""Aggregate all runs and evaluations into tables, statistics and figures.

    python -m anygrasp.analysis

Statistics:
* every success rate: mean over seeds with a 95 % hierarchical bootstrap interval (resample seeds, then the test-grid
  episodes within each seed); all runs are tested on the same 100 grid episodes;
* comparisons, Holm-corrected: full RL vs the scripted controller, residual RL vs the scripted controller, residual
  vs full RL (all episodes), and the scripted controller with vs without wrist yaw (elongated objects at object yaw
  45 and 90 degrees); plus centre-only training if that run exists. Because
  every policy is tested on the same grid episodes, the test is a paired sign-flip permutation test over episodes
  (per-episode success averaged over seeds). With one seed the intervals describe these episodes, not seed-to-seed
  variation;
* everything else (optional ablations, zones, families, E7, E9): effect sizes with hierarchical bootstrap intervals.
Works with whatever runs have finished (missing configurations are skipped).
"""
from __future__ import annotations

import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS, RES, FIG = ROOT / "runs", ROOT / "results", ROOT / "figures"
LABEL = {"main": "full RL (SAC, asym. critic + demos + curriculum)", "residual": "residual RL on the controller",
         "residual_force": "residual RL + force-sensor grasp confirmation",
         "scripted": "scripted controller (CV contact + force-confirmed grasp)",
         "scripted_noyaw": "scripted controller, no wrist yaw",
         "center_only": "trained on centred objects only",
         "no_yaw": "no wrist yaw (3-DoF)", "no_curr": "no curriculum", "no_demo": "no demonstrations",
         "no_asym": "no asymmetric critic", "M0": "privileged contact (M0)"}
SHORT = {"main": "full RL", "residual": "residual RL (±0.5)", "residual_force": "final: residual RL + force (±0.2)",
         "scripted": "scripted controller", "scripted_noyaw": "scripted, no wrist yaw", "center_only": "centre-only",
         "no_yaw": "no yaw", "no_curr": "no curriculum", "no_demo": "no demos", "no_asym": "no asym. critic",
         "M0": "M0"}
ORDER = ["residual_force", "main", "residual", "scripted", "scripted_noyaw", "center_only", "no_yaw", "no_curr", "no_demo", "no_asym",
         "M0"]
ABLATIONS = ["center_only", "no_yaw", "no_curr", "no_demo", "no_asym", "M0"]
ZONES = ("inner", "edge", "corner")
ELONGATED = ("box", "capsule", "ellipsoid")
CATS = ["success", "never_reached", "pushed", "off_table", "no_grasp", "not_lifted", "dropped"]
COLORS = {"main": "tab:blue", "residual": "tab:orange", "residual_force": "tab:green", "scripted": "tab:gray", "scripted_noyaw": "silver",
          "center_only": "tab:red",
          "no_yaw": "tab:purple", "no_curr": "tab:green", "no_demo": "tab:brown", "no_asym": "tab:pink",
          "M0": "tab:olive"}
PART2 = {"level_B_M1": 0.32, "level_A_syn2": 0.49, "scripted": 0.55}   # reference/part2_summary.md


# ----------------------------------------------------------------------------------------------- statistics
def hier_boot(seed_eps, n=4000, rng_seed=0):
    """Mean and 95 % interval of a success rate: resample seeds, then episodes within each seed."""
    arrs = [np.asarray(e, float) for e in seed_eps if len(e)]
    if not arrs:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(rng_seed)
    mean = float(np.mean([a.mean() for a in arrs]))
    boots = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(arrs), len(arrs))
        boots[b] = np.mean([arrs[i][rng.integers(0, len(arrs[i]), len(arrs[i]))].mean() for i in pick])
    return mean, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def hier_boot_diff(a_eps, b_eps, n=4000, rng_seed=1):
    a, b = [np.asarray(e, float) for e in a_eps if len(e)], [np.asarray(e, float) for e in b_eps if len(e)]
    if not a or not b:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(rng_seed)

    def draw(arrs):
        pick = rng.integers(0, len(arrs), len(arrs))
        return np.mean([arrs[i][rng.integers(0, len(arrs[i]), len(arrs[i]))].mean() for i in pick])

    d = np.array([draw(a) - draw(b) for _ in range(n)])
    return (float(np.mean([x.mean() for x in a]) - np.mean([x.mean() for x in b])), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)))


def permutation_test(a, b):
    """Exact two-sided permutation test of mean(a) - mean(b) over all splits of the pooled seeds."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    pooled, obs = np.concatenate([a, b]), abs(a.mean() - b.mean())
    count = total = 0
    for idx in itertools.combinations(range(len(pooled)), len(a)):
        m = np.zeros(len(pooled), bool)
        m[list(idx)] = True
        count += abs(pooled[m].mean() - pooled[~m].mean()) >= obs - 1e-12
        total += 1
    return count / total


def paired_sign_flip(rows_a, rows_b, want, n=20_000, rng_seed=0):
    """Paired test over the shared grid episodes: per episode, success averaged over seeds; random sign flips of the
    per-episode differences (exact when there are at most 16 episodes). Returns (mean difference, p, n episodes)."""
    def per_episode(runs_rows):
        acc = defaultdict(list)
        for rows in runs_rows:
            for r in rows:
                if want(r):
                    acc[r["seed"]].append(float(r["success"]))
        return {k: np.mean(v) for k, v in acc.items()}
    a, b = per_episode(rows_a), per_episode(rows_b)
    keys = sorted(set(a) & set(b))
    if not keys:
        return np.nan, np.nan, 0
    d = np.array([a[k] - b[k] for k in keys])
    obs = abs(d.mean())
    if len(d) <= 16:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    else:
        signs = np.random.default_rng(rng_seed).choice([-1.0, 1.0], size=(n, len(d)))
    p = float(np.mean(np.abs((signs * d).mean(axis=1)) >= obs - 1e-12))
    return float(d.mean()), p, len(d)


def holm(p):
    p = np.asarray(p, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def pct(m, lo=None, hi=None):
    if m != m:
        return "-"
    return f"{100 * m:.0f}" + (f" [{100 * lo:.0f}, {100 * hi:.0f}]" if lo is not None and lo == lo else "")


# ----------------------------------------------------------------------------------------------- loading
def load_runs():
    runs = {}
    for f in sorted(RUNS.glob("*/seed*/final.json")):
        name, seed = f.parent.parent.name, int(f.parent.name[4:])
        d = json.loads(f.read_text())
        ev = list(csv.DictReader(open(f.parent / "eval.csv"))) if (f.parent / "eval.csv").exists() else []
        ep = list(csv.DictReader(open(f.parent / "episodes.csv"))) if (f.parent / "episodes.csv").exists() else []
        runs.setdefault(name, {})[seed] = {"final": d, "eval": ev, "episodes": ep}
    bench = RES / "perception_bench.json"
    if bench.exists():                                      # the scripted controller on the same test grid
        b = json.loads(bench.read_text())
        for key, name in (("wrist", "scripted"), ("wrist_noyaw", "scripted_noyaw")):
            if key in b:
                runs[name] = {0: {"final": {"episodes": b[key]["episodes"]}, "eval": [], "episodes": []}}
    return runs


def grid_rows(runs, name, want=lambda r: True):
    """Per seed: list of 0/1 successes of the test-grid episodes satisfying ``want``."""
    return [[float(r["success"]) for r in s["final"]["episodes"] if want(r)] for s in runs.get(name, {}).values()]


def seed_means(seed_eps):
    return [float(np.mean(e)) for e in seed_eps if len(e)]


def load_eval_runs():
    p = RES / "eval_runs.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


# ----------------------------------------------------------------------------------------------- figures
def fig_heatmaps(runs, path):
    from .placement import GRID
    names = [n for n in ("scripted", "main", "residual", "residual_force", "center_only") if n in runs]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.6), squeeze=False)
    for ax, name in zip(axes[0], names):
        grid = np.zeros((5, 5))
        cnt = np.zeros((5, 5))
        for s in runs[name].values():
            for r in s["final"]["episodes"]:
                i = GRID.index(min(GRID, key=lambda g: abs(g - r["obj_xy"][0])))
                j = GRID.index(min(GRID, key=lambda g: abs(g - r["obj_xy"][1])))
                grid[j, i] += r["success"]
                cnt[j, i] += 1
        rate = grid / np.maximum(cnt, 1)
        im = ax.imshow(rate, origin="lower", cmap="viridis", vmin=0, vmax=1,
                       extent=[-0.45, 0.45, -0.45, 0.45])
        for j in range(5):
            for i in range(5):
                ax.text(GRID[i], GRID[j], f"{100 * rate[j, i]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if rate[j, i] < 0.6 else "black")
        ax.set_title(f"{SHORT[name]}\n{100 * np.nanmean(rate):.0f}% overall", fontsize=8)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_xticks(GRID)
        ax.set_yticks(GRID)
        ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.02, label="ground-truth success")
    fig.suptitle("Success by object position on the table (test grid, 4 object yaws per cell, hand starts at the "
                 "centre, all seeds)", fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_curves(runs, names, path, window=200):
    names = [n for n in names if n in runs and any(s["episodes"] for s in runs[n].values())]
    if not names:
        return
    grid = np.linspace(0, max(int(r["episodes"][-1]["step"]) for n in names for r in runs[n].values()
                              if r["episodes"]), 120)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for name in names:
        rows = []
        for r in runs[name].values():
            st = np.array([int(e["step"]) for e in r["episodes"]])
            su = np.array([int(e["success"]) for e in r["episodes"]], float)
            if len(st) < 2:
                continue
            ma = np.convolve(su, np.ones(window) / window, mode="full")[:len(su)] / np.minimum(
                np.arange(1, len(su) + 1), window) * window
            rows.append(np.interp(grid, st, ma, left=np.nan, right=np.nan))
        if rows:
            m = np.nanmean(rows, axis=0)
            axes[0].plot(grid, m, color=COLORS.get(name), label=SHORT.get(name, name))
        ev = defaultdict(list)
        for r in runs[name].values():
            for e in r["eval"]:
                ev[int(e["step"])].append(float(e["success"]))
        if ev:
            xs = sorted(ev)
            axes[1].plot(xs, [np.mean(ev[x]) for x in xs], "o-", color=COLORS.get(name), ms=4,
                         label=SHORT.get(name, name))
    axes[0].set_ylabel(f"training success ({window}-episode mean)")
    axes[1].set_ylabel("validation success (36 episodes, HOME start)")
    for ax in axes:
        ax.set_xlabel("environment steps")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)
    axes[0].set_title("training episodes (curriculum starts included)", fontsize=9)
    axes[1].set_title("deterministic validation, mean over seeds", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_forest(effects, path):
    if not effects:
        return
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(effects) + 1.2))
    for k, (name, (m, lo, hi)) in enumerate(effects.items()):
        ax.errorbar(100 * m, k, xerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt="o", color=COLORS.get(name, "k"),
                    capsize=3)
    ax.axvline(0, color="0.5", lw=1, ls=":")
    ax.set_yticks(range(len(effects)))
    ax.set_yticklabels([SHORT.get(n, n) for n in effects], fontsize=8)
    ax.set_xlabel("difference to full RL (percentage points, test grid, 95 % hierarchical bootstrap)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_bars(groups, series, path, ylabel, title):
    """groups: x labels; series: {name: [(m, lo, hi) per group]}"""
    if not series:
        return
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(groups) * len(series) / 2 + 2), 3.6))
    w = 0.8 / len(series)
    x = np.arange(len(groups))
    for k, (name, vals) in enumerate(series.items()):
        m = np.array([v[0] for v in vals])
        lo = np.array([v[1] for v in vals])
        hi = np.array([v[2] for v in vals])
        ax.bar(x + k * w - 0.4 + w / 2, 100 * m, w, color=COLORS.get(name), label=SHORT.get(name, name),
               yerr=[100 * np.nan_to_num(m - lo), 100 * np.nan_to_num(hi - m)], capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_reach(runs, path):
    names = [n for n in ("scripted", "main", "residual", "residual_force", "center_only") if n in runs]
    if not names:
        return
    bins = np.array([0.0, 0.15, 0.25, 0.35, 0.45, 0.6])
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for name in names:
        rows = [r for s in runs[name].values() for r in s["final"]["episodes"]]
        d = np.array([r["reach_dist"] for r in rows])
        y = np.array([r["success"] for r in rows], float)
        idx = np.digitize(d, bins) - 1
        xs = [(bins[k] + bins[k + 1]) / 2 for k in range(len(bins) - 1) if (idx == k).any()]
        ys = [y[idx == k].mean() for k in range(len(bins) - 1) if (idx == k).any()]
        ax.plot(xs, 100 * np.array(ys), "o-", color=COLORS.get(name), label=SHORT.get(name, name))
    ax.set_xlabel("distance from the hand's start to the object (m)")
    ax.set_ylabel("success (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_failures(runs, path):
    names = [n for n in ("scripted", "main", "residual", "residual_force", "center_only") if n in runs]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.2), sharey=True, squeeze=False)
    cmap = plt.get_cmap("tab10")
    for ax, name in zip(axes[0], names):
        rows = [r for s in runs[name].values() for r in s["final"]["episodes"]]
        bottom = np.zeros(len(ZONES))
        for k, c in enumerate(CATS):
            v = np.array([np.mean([r["category"] == c for r in rows if r["zone"] == z]) if any(
                r["zone"] == z for r in rows) else 0 for z in ZONES])
            ax.bar(ZONES, 100 * v, bottom=100 * bottom, color=cmap(k), label=c.replace("_", " "))
            bottom += v
        ax.set_title(SHORT[name], fontsize=8)
    axes[0][0].set_ylabel("share of test episodes (%)")
    axes[0][-1].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    import argparse

    global RUNS, FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args(argv)
    RUNS, FIG = ROOT / args.runs, ROOT / args.figures
    FIG.mkdir(exist_ok=True, parents=True)
    RES.mkdir(exist_ok=True)
    runs = load_runs()
    names = [n for n in ORDER if n in runs]
    out, md = {"table": {}, "primary": [], "effects": {}}, ["# AnyGrasp: results", ""]
    # main table
    md += ["## Test grid (100 episodes per seed: 5 x 5 positions x 4 object yaws, hand starts at the centre)", "",
           "| configuration | seeds | success % [95 % CI] | inner | edge | corner | elongated 45/90° | CV success | "
           "force-confirmed success | false-confirmed episodes |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        allr = grid_rows(runs, n)
        row = {"seeds": len(allr), "success": hier_boot(allr)}
        for z in ZONES:
            row[z] = hier_boot(grid_rows(runs, n, lambda r, z=z: r["zone"] == z))
        row["elongated_rot"] = hier_boot(grid_rows(runs, n, lambda r: r["family"] in ELONGATED and r.get("yaw_bin")
                                                   in (45, 90)))
        cv = [np.mean([r["cv_success"] for r in s["final"]["episodes"]]) for s in runs[n].values()]
        fc = [np.mean([r.get("false_confirmed_episode", False) for r in s["final"]["episodes"]])
              for s in runs[n].values()]
        row["cv_success"], row["false_confirmed"] = float(np.mean(cv)), float(np.mean(fc))
        eps_all = [r for s in runs[n].values() for r in s["final"]["episodes"]]
        row["force_success"] = (float(np.mean([r["force_success"] for r in eps_all]))
                                if eps_all and all("force_success" in r for r in eps_all) else float("nan"))
        out["table"][n] = row
        md.append(f"| {LABEL[n]} | {row['seeds']} | {pct(*row['success'])} | {pct(row['inner'][0])} | "
                  f"{pct(row['edge'][0])} | {pct(row['corner'][0])} | {pct(row['elongated_rot'][0])} | "
                  f"{pct(row['cv_success'])} | {pct(row['force_success'])} | {pct(row['false_confirmed'])} |")
    # primary comparisons (paired over the shared test-grid episodes)
    elong = lambda r: r["family"] in ELONGATED and r.get("yaw_bin") in (45, 90)
    prim = [("residual_force", "scripted", "all test episodes", lambda r: True),
            ("residual_force", "main", "all test episodes", lambda r: True),
            ("main", "scripted", "all test episodes", lambda r: True),
            ("residual", "scripted", "all test episodes", lambda r: True),
            ("residual", "main", "all test episodes", lambda r: True),
            ("scripted", "scripted_noyaw", "elongated objects at 45/90°", elong),
            ("main", "center_only", "corner zone", lambda r: r["zone"] == "corner")]
    rows_p = []
    for a, b, what, want in prim:
        if a in runs and b in runs:
            ea, eb = grid_rows(runs, a, want), grid_rows(runs, b, want)
            ra = [s["final"]["episodes"] for s in runs[a].values()]
            rb = [s["final"]["episodes"] for s in runs[b].values()]
            m, p, n_ep = paired_sign_flip(ra, rb, want)
            rows_p.append((a, b, what, hier_boot_diff(ea, eb), p, n_ep))
    if rows_p:
        adj = holm([r[4] for r in rows_p])
        md += ["", "## Primary comparisons (pre-declared; paired sign-flip test over the shared grid episodes, "
                   "Holm-corrected)", "",
               "| comparison | subset (episodes) | difference (points) [95 % CI] | p | p (Holm) |",
               "|---|---|---|---|---|"]
        for (a, b, what, (m, lo, hi), p, n_ep), pa in zip(rows_p, adj):
            md.append(f"| {LABEL[a]} vs {LABEL[b]} | {what} ({n_ep}) | {100 * m:+.0f} [{100 * lo:+.0f}, "
                      f"{100 * hi:+.0f}] | {p:.4f} | {pa:.4f} |")
            out["primary"].append({"a": a, "b": b, "subset": what, "diff": [m, lo, hi], "p": p, "p_holm": float(pa),
                                   "episodes": n_ep})
    # ablation effects
    if "main" in runs:
        eff = {}
        md += ["", "## Differences to full RL (effect sizes, 95 % hierarchical bootstrap; paired p unadjusted)", "",
               "| configuration | overall (points) [95 % CI] | corner | paired p |", "|---|---|---|---|"]
        for n in ["residual", "scripted"] + ABLATIONS:
            if n not in runs:
                continue
            d = hier_boot_diff(grid_rows(runs, n), grid_rows(runs, "main"))
            dc = hier_boot_diff(grid_rows(runs, n, lambda r: r["zone"] == "corner"),
                                grid_rows(runs, "main", lambda r: r["zone"] == "corner"))
            _, p, _ = paired_sign_flip([s["final"]["episodes"] for s in runs[n].values()],
                                       [s["final"]["episodes"] for s in runs["main"].values()], lambda r: True)
            eff[n] = d
            out["effects"][n] = {"overall": d, "corner": dc, "p": p}
            md.append(f"| {LABEL[n]} | {100 * d[0]:+.0f} [{100 * d[1]:+.0f}, {100 * d[2]:+.0f}] | "
                      f"{100 * dc[0]:+.0f} [{100 * dc[1]:+.0f}, {100 * dc[2]:+.0f}] | {p:.4f} |")
        fig_forest(eff, FIG / "ablations.png")
        md += ["", f"Part 2 reference (centre placement, hand started above the object): level B (wrist control) "
                   f"{pct(PART2['level_B_M1'])}%, best level A {pct(PART2['level_A_syn2'])}%, scripted claw "
                   f"{pct(PART2['scripted'])}%. Here (hand starts at the centre, must reach), inner zone / whole "
                   f"table: " + "; ".join(f"{LABEL[n]} {pct(out['table'][n]['inner'][0])} / "
                                          f"{pct(out['table'][n]['success'][0])}%" for n in names
                                          if n in out["table"]) + "."]
    # per family and yaw
    fams = sorted({r["family"] for n in names for s in runs[n].values() for r in s["final"]["episodes"]})
    md += ["", "## Success per object family (test grid)", "", "| configuration | " + " | ".join(fams) + " |",
           "|---|" + "---|" * len(fams)]
    for n in names:
        md.append(f"| {LABEL[n]} | " + " | ".join(pct(hier_boot(grid_rows(runs, n, lambda r, f=f: r["family"] == f))[0])
                                                for f in fams) + " |")
    yaw_series = {n: [hier_boot(grid_rows(runs, n, lambda r, y=y: r["family"] in ELONGATED and r.get("yaw_bin") == y))
                      for y in (0, 45, 90, 135)] for n in ("main", "residual", "residual_force", "scripted",
                                                           "scripted_noyaw", "no_yaw")
                  if n in runs}
    fig_bars(["0°", "45°", "90°", "135°"], yaw_series, FIG / "yaw_bins.png", "success (%)",
             "Elongated objects (box, capsule, ellipsoid) by object yaw")
    zone_series = {n: [out["table"][n][z] for z in ZONES] for n in names}
    fig_bars(list(ZONES), zone_series, FIG / "zones.png", "success (%)", "Success per table zone (test grid)")
    # failure categories
    md += ["", "## Outcome categories (share of test episodes, %)", "", "| configuration | " +
           " | ".join(c.replace("_", " ") for c in CATS) + " |", "|---|" + "---|" * len(CATS)]
    for n in names:
        rows = [r for s in runs[n].values() for r in s["final"]["episodes"]]
        cnt = Counter(r["category"] for r in rows)
        md.append(f"| {LABEL[n]} | " + " | ".join(f"{100 * cnt[c] / max(len(rows), 1):.0f}" for c in CATS) + " |")
    # force-sensor grasp confirmation (runs and scripted episodes that recorded it)
    fnames = [n for n in names if all("pinch" in r for s in runs[n].values() for r in s["final"]["episodes"])]
    if fnames:
        md += ["", "## Grasp confirmation: CV and force sensors (every decision of the test episodes, against ground "
                   "truth: thumb and a finger holding the object)", "",
               "| policy | CV: precision / recall / F1 | force sensors: precision / recall / F1 | CV and force: "
               "precision / recall / F1 | force-confirmed vs true success (both / true only / force only) |",
               "|---|---|---|---|---|"]
        out["force"] = {}
        for n in fnames:
            rows = [r for s in runs[n].values() for r in s["final"]["episodes"]]
            cells = []
            for k in ("cv", "force", "cv+force"):
                tp, fp, fn, tn = np.sum([r["pinch"][k] for r in rows], axis=0)
                pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                cells.append(f"{pr:.2f} / {rc:.2f} / {f1:.2f}")
                out["force"].setdefault(n, {})[k] = [float(pr), float(rc), float(f1)]
            fs = np.array([r["force_success"] for r in rows])
            gs = np.array([r["success"] for r in rows])
            agree = f"{int((fs & gs).sum())} / {int((gs & ~fs).sum())} / {int((fs & ~gs).sum())}"
            out["force"][n]["agreement"] = [int((fs & gs).sum()), int((gs & ~fs).sum()), int((fs & ~gs).sum())]
            md.append(f"| {LABEL[n]} | " + " | ".join(cells) + f" | {agree} |")
    # E7 / E9 / E4
    ev = load_eval_runs()
    if ev:
        from .evaluate_runs import CONDITIONS, E7, E9
        by = defaultdict(lambda: defaultdict(list))
        for r in ev:
            by[r["policy"]][r["condition"]].append([float(e["success"]) for e in r["episodes"]])
        conds = [c for c in CONDITIONS if any(c in by[p] for p in by)]
        pols = [p for p in ORDER if p in by]
        n_ep = len(ev[0]["episodes"])
        md += ["", f"## E7 generalisation and E9 robustness (ground-truth success %, {n_ep} episodes per condition, "
                   "uniform placements)", "", "| policy | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        out["eval"] = {}
        for p in pols:
            vals = {c: hier_boot(by[p][c]) for c in conds if c in by[p]}
            out["eval"][p] = vals
            md.append(f"| {LABEL[p]} | " + " | ".join(pct(*vals[c]) if c in vals else "-" for c in conds) + " |")
        fig_bars([c.replace("_", "\n") for c in conds], {p: [out["eval"][p].get(c, (np.nan,) * 3) for c in conds]
                                                         for p in pols}, FIG / "e7_e9.png", "success (%)",
                 "E7 (unseen objects) and E9 (test-time shifts)")
        fe = {p: np.mean([e["false_confirmed_episode"] for r in ev if r["policy"] == p for e in r["episodes"]])
              for p in pols}
        ff = {p: np.mean([e["false_confirmed_frames"] for r in ev if r["policy"] == p for e in r["episodes"]])
              for p in pols}
        md += ["", "## E4 exploitation (over all E7/E9 episodes)", "",
               "| policy | false-confirmed episodes (CV success without real success) | false-confirmed frames |",
               "|---|---|---|"] + [f"| {LABEL[p]} | {100 * fe[p]:.1f}% | {100 * ff[p]:.1f}% |" for p in pols]
    # perception and speed
    for name in ("perception_bench.md",):
        p = RES / name
        if p.exists():
            md += ["", p.read_text().replace("## G0", "## Perception benchmark (G0)")]
    sp = RES / "speed.json"
    if sp.exists():
        s = json.loads(sp.read_text())["training_steps_per_s"]
        md += ["", "Training speed (steps/s per run): " + ", ".join(f"{k} in parallel: {v}" for k, v in s.items())]
    dec = ROOT / "decision.json"
    if dec.exists():
        d = json.loads(dec.read_text())
        md += ["", "Pilot decision: " + "; ".join(d.get("notes", []))]
    fig_heatmaps(runs, FIG / "heatmaps.png")
    fig_curves(runs, ["main", "residual", "residual_force", "center_only", "no_yaw", "no_curr", "no_demo", "no_asym", "M0"],
               FIG / "learning_curves.png")
    fig_reach(runs, FIG / "reach_distance.png")
    fig_failures(runs, FIG / "failures.png")
    suffix = "" if args.runs == "runs" else "_" + Path(args.runs).name
    (RES / f"summary{suffix}.md").write_text("\n".join(md) + "\n")
    (RES / f"summary{suffix}.json").write_text(json.dumps(out, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()

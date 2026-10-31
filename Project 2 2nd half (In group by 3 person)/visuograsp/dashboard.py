"""Run experiment stages from ``run_local.ipynb`` with a live progress dashboard (same design as Part 1).

Each stage starts ``visuograsp.run_experiments`` in the background (resumable: finished runs are skipped) and
refreshes a text dashboard: overall progress, every run's progress, speed, time left and latest evaluation success.
Stopping the notebook cell stops the training processes; running the cell again resumes (unfinished runs restart).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .experiments import STAGES, config

ROOT = Path(__file__).resolve().parent.parent
MODES = {
    "gentle": {"workers": 1, "nice": 10, "note": "1 core, quiet"},
    "medium": {"workers": 3, "nice": 10, "note": "3 cores, warm"},
    "fast": {"workers": 5, "nice": 10, "note": "5 cores, hot"},
    "max": {"workers": 8, "nice": 10, "note": "all 8 performance cores, hot, fans audible"},
}
SPEED = {1: 60.0, 3: 55.0, 5: 47.0, 8: 40.0}   # steps/s of one SAC run when this many run in parallel (measured
                                                # with 1 and 3; 5 and 8 extrapolated pessimistically)


def _bar(frac, width=28):
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return "█" * n + "░" * (width - n)


def _hms(seconds):
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "estimating..."
    h, m = divmod(int(seconds) // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def job_state(runs, cfg, seed):
    d = Path(runs) / cfg / f"seed{seed}"
    final, prog = d / "final.json", d / "progress.json"
    if final.exists():
        s = json.loads(final.read_text())
        return {"state": "done", "frac": 1.0, "success": s["summary"]["success"], "cv": s["summary"]["cv_success"],
                "minutes": s["wall"] / 60}
    if prog.exists():
        p = json.loads(prog.read_text())
        fresh = time.time() - prog.stat().st_mtime < 300
        return {"state": "running" if fresh else "stopped", "frac": min(1.0, p["step"] / p["total"]), "step": p["step"],
                "total": p["total"], "success": p.get("eval_success"), "recent": p.get("recent_success"),
                "minutes": p["wall"] / 60}
    return {"state": "waiting", "frac": 0.0}


def run_minutes(name, workers):
    c = config(name)
    if c["algo"] == "ppo":                     # four environment processes, cheap updates, evaluations dominate
        return 12.0
    return c["steps"] / SPEED[workers] / 60 * 1.2       # + periodic and final evaluations


def estimate_hours(stage, mode):
    """Greedy schedule of the stage's runs on the mode's workers (runs start in waves; PPO takes four slots)."""
    st, w = STAGES[stage], MODES[mode]["workers"]
    free = [0.0] * w
    for c in [c for s in st["seeds"] for c in st["configs"]]:
        k = min(4, w) if config(c)["algo"] == "ppo" else 1
        free.sort()
        start = free[k - 1]
        for i in range(k):
            free[i] = start + run_minutes(c, w)
    return max(free) / 60


def render(stage, jobs, runs, mode, t_start, frac_start):
    from IPython.display import clear_output

    states = [(c, s, job_state(runs, c, s)) for c, s in jobs]
    weights = [config(c)["steps"] for c, _ in jobs]
    frac = sum(w * st["frac"] for w, (_, _, st) in zip(weights, states)) / sum(weights)
    done = sum(st["state"] == "done" for _, _, st in states)
    elapsed = time.time() - t_start
    rate = (frac - frac_start) / elapsed if elapsed > 120 and frac > frac_start else None
    eta = (1.0 - frac) / rate if rate else (1.0 - frac) * estimate_hours(stage, mode) * 3600
    st = STAGES[stage]
    lines = [f"Stage {stage}: {st['title']} | {len(jobs)} runs | mode '{mode}' ({MODES[mode]['note']})",
             f"Overall  {_bar(frac)} {100 * frac:5.1f}%   {done}/{len(jobs)} runs done",
             f"Elapsed  {_hms(elapsed)}   |   time left ≈ {_hms(eta)}   |   updated {time.strftime('%H:%M:%S')}", ""]
    for state in ("running", "stopped", "done", "waiting"):
        rows = [(c, s, x) for c, s, x in states if x["state"] == state]
        if not rows:
            continue
        lines.append({"running": "Running now", "stopped": "Interrupted (restarts from 0 when resumed)",
                      "done": "Finished (ground-truth success on 60 final test episodes)",
                      "waiting": "Waiting"}[state] + ":")
        if state == "waiting":
            lines[-1] += f" {len(rows)} runs: " + ", ".join(f"{c} s{s}" for c, s, _ in rows[:6]) + \
                         (" ..." if len(rows) > 6 else "")
            continue
        for c, s, x in rows:
            if state == "done":
                lines.append(f"  {c:16} seed{s}  GT success {100 * x['success']:3.0f}%  CV success {100 * x['cv']:3.0f}%"
                             f"  ({x['minutes']:.0f} min)")
                continue
            speed = x["step"] / max(1.0, 60 * x["minutes"])
            left = (x["total"] - x["step"]) / max(speed, 1e-6) / 60
            ev = f"eval success {100 * x['success']:3.0f}%" if x.get("success") is not None else "eval pending"
            lines.append(f"  {c:16} seed{s} {_bar(x['frac'], 18)} {100 * x['frac']:5.1f}%  step {x['step']:,}/"
                         f"{x['total']:,}  {ev}  ({speed:.0f} steps/s, ~{left:.0f} min left)")
    clear_output(wait=True)
    print("\n".join(lines), flush=True)
    return frac


def _launch(cmd, log_path):
    log = open(log_path, "a")
    # caffeinate -i keeps the Mac awake while the stage runs; own process group for clean stopping
    return subprocess.Popen(["caffeinate", "-i"] + cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)


def _stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def run_stage(stage, mode="medium", runs="runs", refresh=20):
    st = STAGES[stage]
    jobs = [(c, s) for s in st["seeds"] for c in st["configs"]]
    m = MODES[mode]
    Path(ROOT / runs).mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "visuograsp.run_experiments", "--stage", stage, "--workers", str(m["workers"]),
           "--nice", str(m["nice"]), "--runs", runs]
    proc = _launch(cmd, ROOT / runs / f"_runner_{stage}.log")
    t_start = time.time()
    frac_start = sum(job_state(ROOT / runs, c, s)["frac"] for c, s in jobs) / len(jobs)
    try:
        while proc.poll() is None:
            render(stage, jobs, ROOT / runs, mode, t_start, frac_start)
            time.sleep(refresh)
        render(stage, jobs, ROOT / runs, mode, t_start, frac_start)
        print(f"\nStage {stage} finished." if proc.returncode == 0 else
              f"\nRunner exited with code {proc.returncode}; see {runs}/_runner_{stage}.log")
    except KeyboardInterrupt:
        _stop(proc)
        print(f"\nStopped. Run this cell again to resume stage {stage} (finished runs are kept).")


def run_evaluation(mode="medium", refresh=20):
    """E4, E7, E9: evaluate the trained main policies on test sets and under shifts (resumable)."""
    from IPython.display import clear_output

    m = MODES[mode]
    cmd = (["nice", "-n", str(m["nice"])] if m["nice"] else []) + [sys.executable, "-m", "visuograsp.evaluate_runs",
                                                                   "--workers", str(m["workers"])]
    proc = _launch(cmd, ROOT / "results" / "_evaluate_runs.log")
    t0 = time.time()
    try:
        while proc.poll() is None:
            p = ROOT / "results" / "eval_progress.json"
            info = json.loads(p.read_text()) if p.exists() else {"done": 0, "total": 1}
            frac = info["done"] / max(info["total"], 1)
            el = time.time() - t0
            left = el / frac * (1 - frac) if frac > 0.02 else None
            clear_output(wait=True)
            print(f"Evaluation {_bar(frac)} {100 * frac:5.1f}%  ({info['done']}/{info['total']} policy x condition)\n"
                  f"Elapsed {_hms(el)} | time left ≈ {_hms(left)} | updated {time.strftime('%H:%M:%S')}", flush=True)
            time.sleep(refresh)
        print("\nEvaluation finished." if proc.returncode == 0 else
              f"\nEvaluation exited with code {proc.returncode}; see results/_evaluate_runs.log")
    except KeyboardInterrupt:
        _stop(proc)
        print("\nStopped. Run the cell again to resume (finished evaluations are kept).")


def stop_all():
    subprocess.run(["pkill", "-f", "visuograsp.run_experiments"])
    subprocess.run(["pkill", "-f", "visuograsp.train"])
    subprocess.run(["pkill", "-f", "visuograsp.evaluate_runs"])
    print("Stopped all VisuoGrasp training and evaluation processes.")

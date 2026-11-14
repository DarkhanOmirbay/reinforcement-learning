"""Run the experiments from ``train_final.ipynb`` with a live progress dashboard (same design as Part 2).

* ``run_stage("S1", MODE)``: starts ``anygrasp.run_experiments`` in the background and refreshes a text dashboard
  (overall progress, every run's step, speed, time left, validation success and curriculum level). Stopping the cell
  stops the training processes; running the cell again resumes: finished runs are kept and interrupted runs continue
  from their last checkpoint (every 50k steps).
* ``run_task(cmd, title)``: any other long job (speed test, detector data, benchmarks, evaluation, videos) with the
  last lines of its log refreshed in the cell; stoppable the same way.
* ``stop_all()``: stops every AnyGrasp process.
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
DEFAULT_SPEED = {1: 70.0, 3: 55.0, 5: 45.0, 8: 35.0}   # steps/s of one run when this many run in parallel


def speed_table():
    """Measured by the speed-test cell (results/speed.json), else the defaults above."""
    p = ROOT / "results" / "speed.json"
    if p.exists():
        d = json.loads(p.read_text())
        return {int(k): float(v) for k, v in d["training_steps_per_s"].items()}
    return DEFAULT_SPEED


def _speed(workers):
    table = speed_table()
    ks = sorted(table)
    for k in ks:
        if workers <= k:
            return table[k]
    return table[ks[-1]]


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
                "zones": s["summary"].get("per_zone", {}), "minutes": s["wall"] / 60}
    if prog.exists():
        try:
            p = json.loads(prog.read_text())
        except json.JSONDecodeError:
            return {"state": "running", "frac": 0.0, "step": 0, "total": 1, "minutes": 0.0}
        fresh = time.time() - prog.stat().st_mtime < 300
        return {"state": "running" if fresh else "stopped", "frac": min(1.0, p["step"] / p["total"]),
                "step": p["step"], "total": p["total"], "success": p.get("eval_success"),
                "recent": p.get("recent_success"), "level": p.get("curriculum_level"), "minutes": p["wall"] / 60}
    return {"state": "waiting", "frac": 0.0}


def run_minutes(name, workers):
    return config(name)["steps"] / _speed(workers) / 60 * 1.18       # + demos, validation, final test grid


def estimate_hours(stage, mode):
    """Greedy schedule of the stage's runs on the mode's workers."""
    w = MODES[mode]["workers"]
    free = [0.0] * w
    for c, _ in STAGES[stage]["jobs"]:
        free.sort()
        free[0] += run_minutes(c, w)
    return max(free) / 60


def time_table():
    """Estimated hours per stage and mode (shown in the notebook)."""
    rows = ["| stage | runs | " + " | ".join(MODES) + " |", "|---|---|" + "---|" * len(MODES)]
    for st in STAGES:
        rows.append(f"| {st} | {len(STAGES[st]['jobs'])} | " +
                    " | ".join(f"{estimate_hours(st, m):.1f} h" for m in MODES) + " |")
    return "\n".join(rows)


def render(stage, jobs, runs, mode, t_start, frac_start):
    from IPython.display import clear_output

    states = [(c, s, job_state(runs, c, s)) for c, s in jobs]
    weights = [config(c)["steps"] for c, _ in jobs]
    frac = sum(w * st["frac"] for w, (_, _, st) in zip(weights, states)) / sum(weights)
    done = sum(st["state"] == "done" for _, _, st in states)
    elapsed = time.time() - t_start
    rate = (frac - frac_start) / elapsed if elapsed > 120 and frac > frac_start else None
    eta = (1.0 - frac) / rate if rate else (1.0 - frac) * estimate_hours(stage, mode) * 3600
    lines = [f"Stage {stage}: {STAGES[stage]['title']} | {len(jobs)} runs | mode '{mode}' ({MODES[mode]['note']})",
             f"Overall  {_bar(frac)} {100 * frac:5.1f}%   {done}/{len(jobs)} runs done",
             f"Elapsed  {_hms(elapsed)}   |   time left ≈ {_hms(eta)}   |   updated {time.strftime('%H:%M:%S')}", ""]
    for state in ("running", "stopped", "done", "waiting"):
        rows = [(c, s, x) for c, s, x in states if x["state"] == state]
        if not rows:
            continue
        lines.append({"running": "Running now", "stopped": "Interrupted (continues from its last checkpoint)",
                      "done": "Finished (ground-truth success on the 100-episode test grid)",
                      "waiting": "Waiting"}[state] + ":")
        if state == "waiting":
            lines[-1] += f" {len(rows)} runs: " + ", ".join(f"{c} s{s}" for c, s, _ in rows[:6]) + \
                         (" ..." if len(rows) > 6 else "")
            continue
        for c, s, x in rows:
            if state == "done":
                z = x.get("zones", {})
                lines.append(f"  {c:12} seed{s}  GT success {100 * x['success']:3.0f}%  (inner {100 * z.get('inner', 0):3.0f}"
                             f"%, edge {100 * z.get('edge', 0):3.0f}%, corner {100 * z.get('corner', 0):3.0f}%)  "
                             f"CV {100 * x['cv']:3.0f}%  ({x['minutes']:.0f} min)")
                continue
            speed = x["step"] / max(1.0, 60 * x["minutes"])
            left = (x["total"] - x["step"]) / max(speed, 1e-6) / 60
            ev = f"val {100 * x['success']:3.0f}%" if x.get("success") is not None else "val pending"
            lvl = f" curr L{x['level']}" if x.get("level") is not None else ""
            lines.append(f"  {c:12} seed{s} {_bar(x['frac'], 18)} {100 * x['frac']:5.1f}%  step {x['step']:,}/"
                         f"{x['total']:,}  {ev}{lvl}  ({speed:.0f} steps/s, ~{left:.0f} min left)")
    clear_output(wait=True)
    print("\n".join(lines), flush=True)
    return frac


def _launch(cmd, log_path):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a")
    # caffeinate -i keeps the Mac awake while the job runs; own process group for clean stopping
    return subprocess.Popen(["caffeinate", "-i"] + cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)


def _stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def run_stage(stage, mode="medium", runs="runs", refresh=20, overrides=None):
    jobs = STAGES[stage]["jobs"]
    m = MODES[mode]
    (ROOT / runs).mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "anygrasp.run_experiments", "--stages", stage, "--workers", str(m["workers"]),
           "--nice", str(m["nice"]), "--runs", runs] + (["--set", *overrides] if overrides else [])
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
        print(f"\nStopped. Run this cell again to resume stage {stage} (finished runs are kept, interrupted runs "
              f"continue from their last checkpoint).")


def run_task(cmd, title, log_name, refresh=10, tail=14):
    """Run a module (list of arguments after ``python -m``) in the background; show the last log lines."""
    from IPython.display import clear_output

    log_path = ROOT / "results" / "logs" / f"{log_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("")
    proc = _launch([sys.executable, "-u", "-m", *cmd], log_path)
    t0 = time.time()
    try:
        while True:
            running = proc.poll() is None
            lines = [ln for ln in log_path.read_text().splitlines() if "ARB_clip_control" not in ln and ln.strip()]
            clear_output(wait=True)
            print(f"{title} | elapsed {_hms(time.time() - t0)} | updated {time.strftime('%H:%M:%S')}\n" +
                  "\n".join(lines[-tail:]), flush=True)
            if not running:
                break
            time.sleep(refresh)
        print("\nFinished." if proc.returncode == 0 else f"\nExited with code {proc.returncode}; see {log_path}")
        return proc.returncode
    except KeyboardInterrupt:
        _stop(proc)
        print("\nStopped. Run the cell again to restart (finished parts are kept where the task supports it).")
        return None


def archive_pilots(runs="runs"):
    """Move the S0 pilot runs to runs/_s0_first/ so that S0 can run again (only when the decision says retry)."""
    import shutil

    from .experiments import PILOTS
    dst = ROOT / runs / "_s0_first"
    dst.mkdir(parents=True, exist_ok=True)
    for p in PILOTS:
        src = ROOT / runs / p
        if src.exists():
            shutil.move(str(src), str(dst / p))
    print(f"moved the pilot runs to {dst.relative_to(ROOT)}; run the S0 cell again")


def stop_all():
    for name in ("anygrasp.run_experiments", "anygrasp.train", "anygrasp.evaluate_runs", "anygrasp.dataset",
                 "anygrasp.train_detectors", "anygrasp.perception_bench", "anygrasp.speedtest", "anygrasp.media"):
        subprocess.run(["pkill", "-f", name])
    print("Stopped all AnyGrasp training, evaluation and benchmark processes.")

"""Run experiment stages from a notebook with a live progress dashboard.

Used by ``run_local.ipynb``. Each stage starts ``sheepdog.run_experiments`` in the background (resumable: finished runs
are skipped) and refreshes a text dashboard: overall progress, every run's progress and latest evaluation, and an ETA.
Stopping the notebook cell stops the training processes; running the cell again resumes.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .evaluate import CONDITIONS
from .run_experiments import EXPERIMENTS

MODES = {   # measured on an M1 Pro: about 13-20 min per run on one core
    "gentle": {"workers": 1, "nice": 10, "hours": "about 12 h"},
    "medium": {"workers": 2, "nice": 10, "hours": "about 6 h"},
    "fast": {"workers": 3, "nice": 0, "hours": "about 4 h"},
    "max": {"workers": 8, "nice": 10, "hours": "about 1.5-2 h (all 8 performance cores, hot, fans audible)"},
}
STAGES = {"E1": (EXPERIMENTS["E1"], [0, 1, 2, 3, 4]),
          "E2": (EXPERIMENTS["E2"], [0, 1, 2]),
          "E4": (EXPERIMENTS["E4"], [0, 1, 2]),
          "E3": (EXPERIMENTS["E3"], [0, 1, 2, 3, 4])}
E3_CONDITIONS = ["main", "unseen_layouts", "sheep_40", "sheep_40_unseen", "level3"]
STEPS_PER_RUN = 300_000


def _bar(frac, width=28):
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return "█" * n + "░" * (width - n)


def _hms(seconds):
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "estimating..."
    h, m = divmod(int(seconds) // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def job_state(runs, config, seed):
    d = Path(runs) / config / f"seed{seed}"
    final, prog = d / "final.json", d / "progress.json"
    if final.exists():
        s = json.loads(final.read_text())
        return {"state": "done", "frac": 1.0, "success": s["summary"]["success_rate"],
                "penned": s["summary"]["frac_penned"], "minutes": s["wall"] / 60}
    if prog.exists():
        p = json.loads(prog.read_text())
        fresh = time.time() - prog.stat().st_mtime < 180
        return {"state": "running" if fresh else "stopped", "frac": p["step"] / p["total"], "step": p["step"],
                "total": p["total"], "success": p.get("success_rate"), "penned": p.get("frac_penned"),
                "minutes": p["wall"] / 60}
    return {"state": "waiting", "frac": 0.0}


def render(stage, jobs, runs, mode, t_start, frac_start):
    """Print the dashboard; returns the overall fraction done."""
    from IPython.display import clear_output

    states = [(c, s, job_state(runs, c, s)) for c, s in jobs]
    frac = sum(st["frac"] for _, _, st in states) / len(jobs)
    done = sum(st["state"] == "done" for _, _, st in states)
    elapsed = time.time() - t_start
    rate = (frac - frac_start) / elapsed if elapsed > 60 and frac > frac_start else None
    eta = (1.0 - frac) / rate if rate else None
    if eta is None:   # first minutes: estimate from the measured ~16 min per run on one core
        eta = (1.0 - frac) * len(jobs) * 16 * 60 / MODES[mode]["workers"]
    lines = [f"Stage {stage}: {len(jobs)} runs | mode '{mode}' ({MODES[mode]['workers']} core(s), low priority)",
             f"Overall  {_bar(frac)} {100 * frac:5.1f}%   {done}/{len(jobs)} runs done",
             f"Elapsed  {_hms(elapsed)}   |   time left ≈ {_hms(eta)}   |   updated {time.strftime('%H:%M:%S')}", ""]
    for state in ("running", "stopped", "done", "waiting"):
        rows = [(c, s, st) for c, s, st in states if st["state"] == state]
        if not rows:
            continue
        title = {"running": "Running now", "stopped": "Interrupted (restarts from 0 when resumed)",
                 "done": "Finished (final policy on 30 test episodes)", "waiting": "Waiting"}[state]
        lines.append(title + ":")
        for c, s, st in rows:
            if state == "waiting":
                continue
            info = ""
            if st.get("success") is not None:
                info = f"success {100 * st['success']:3.0f}%  penned {100 * st['penned']:3.0f}%"
            if state in ("running", "stopped"):
                speed = st["step"] / max(1.0, 60 * st["minutes"])            # steps per second so far
                left = (st["total"] - st["step"]) / max(speed, 1e-6) / 60
                timing = f"{st['minutes']:.0f} min in, {speed:.0f} steps/s, ~{left:.0f} min left"
                lines.append(f"  {c:18} seed{s} {_bar(st['frac'], 20)} {100 * st['frac']:5.1f}%  "
                             f"step {st['step']:,}/{st['total']:,}  {info}  ({timing})")
            else:
                lines.append(f"  {c:18} seed{s} {info}  ({st['minutes']:.0f} min)")
        if state == "waiting":
            lines[-1] += f" {len(rows)} runs: " + ", ".join(f"{c} s{s}" for c, s, _ in rows[:8]) + \
                         (" ..." if len(rows) > 8 else "")
    clear_output(wait=True)
    print("\n".join(lines), flush=True)
    return frac


def _launch(cmd, log_path, cwd):
    log = open(log_path, "a")
    # caffeinate -i keeps the Mac awake (lid open) while the stage runs; own process group for clean stopping
    return subprocess.Popen(["caffeinate", "-i"] + cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)


def _stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def run_stage(stage, mode="gentle", runs="runs", refresh=20, total_steps=None, project_dir="."):
    configs, seeds = STAGES[stage]
    jobs = [(c, s) for s in seeds for c in configs]
    m = MODES[mode]
    Path(runs).mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "sheepdog.run_experiments", "--configs", *configs, "--seeds", *map(str, seeds),
           "--workers", str(m["workers"]), "--nice", str(m["nice"]), "--runs", str(runs)]
    if total_steps:
        cmd += ["--total-steps", str(total_steps)]
    proc = _launch(cmd, Path(runs) / f"_runner_{stage}.log", project_dir)
    t_start = time.time()
    frac_start = sum(job_state(runs, c, s)["frac"] for c, s in jobs) / len(jobs)
    try:
        while proc.poll() is None:
            render(stage, jobs, runs, mode, t_start, frac_start)
            time.sleep(refresh)
        render(stage, jobs, runs, mode, t_start, frac_start)
        print(f"\nStage {stage} finished." if proc.returncode == 0 else f"\nRunner exited with code {proc.returncode};"
              f" see {runs}/_runner_{stage}.log")
    except KeyboardInterrupt:
        _stop(proc)
        print(f"\nStopped. Run this cell again to resume stage {stage} (finished runs are kept).")


def run_evaluation(mode="gentle", runs="runs", results="results", refresh=20, episodes=30, project_dir=".",
                   select=("dqn", "td3", "sac"), conditions=None, baselines=True):
    """E3 and E5: evaluate the E1 policies and the baselines under all test conditions, with a progress bar.

    With more than one worker, DQN, TD3, SAC and the baselines are evaluated in parallel processes, each writing its
    own ``results/eval_<group>.jsonl`` (the analysis reads all of them). Re-running resumes."""
    from IPython.display import clear_output

    groups = [[a] for a in select] + ([["none"]] if baselines else [])   # "none" + --baselines = the 2 baselines
    n_policies = sum(len(list(Path(runs).glob(f"{a}/seed*/final.pt"))) for a in select) + (2 if baselines else 0)
    conds = list(conditions) if conditions else list(CONDITIONS)
    total = n_policies * len(conds)
    if total == 0:
        print("No trained policies found for " + ", ".join(select) + " yet: wait until their training stage has finished.")
        return
    Path(results).mkdir(parents=True, exist_ok=True)
    nice = ["nice", "-n", str(MODES[mode]["nice"])] if MODES[mode]["nice"] else []
    parallel = MODES[mode]["workers"] > 1
    batches = [[g] for g in groups] if parallel else [groups]
    procs = []
    for batch in batches:
        names = [n for g in batch for n in g]
        tag = names[0] if parallel else "+".join(names)
        cmd = nice + [sys.executable, "-m", "sheepdog.evaluate", "--runs", str(runs), "--select", *names,
                      "--conditions", *conds, "--out", str(Path(results) / f"eval_{tag}.jsonl"),
                      "--episodes", str(episodes)]
        if "none" in names:
            cmd.append("--baselines")
        procs.append(_launch(cmd, Path(results) / f"_evaluate_{tag}.log", project_dir))
    t_start = time.time()

    own = [Path(results) / f"eval_{n}.jsonl" for n in ([g[0] for g in groups] if parallel else
                                                        ["+".join(n for g in groups for n in g)])]

    def count():   # only this evaluation's own output files
        return sum(len(f.read_text().splitlines()) for f in own if f.exists())

    start = count()
    try:
        while any(p.poll() is None for p in procs):
            done = count()
            rate = (done - start) / (time.time() - t_start) if done > start else None
            left = (total - done) / rate if rate else None
            clear_output(wait=True)
            print(f"E3/E5 evaluation {_bar(done / total)} {100 * done / total:5.1f}%  ({done}/{total} policy x condition,"
                  f" {len(procs)} process(es))\nElapsed {_hms(time.time() - t_start)} | time left ≈ {_hms(left)}"
                  f" | updated {time.strftime('%H:%M:%S')}")
            time.sleep(refresh)
        failed = [p.returncode for p in procs if p.returncode]
        print("\nEvaluation finished." if not failed else f"\nSome evaluations failed (codes {failed}); see results/_evaluate_*.log")
    except KeyboardInterrupt:
        for p in procs:
            _stop(p)
        print("\nStopped. Run the cell again to resume (finished evaluations are kept).")


def stop_all():
    """Stop every background training/evaluation process started from the notebook."""
    subprocess.call(["pkill", "-f", "sheepdog.run_experiments"])
    subprocess.call(["pkill", "-f", "sheepdog.train"])
    subprocess.call(["pkill", "-f", "sheepdog.evaluate"])
    print("All SheepDog processes stopped.")

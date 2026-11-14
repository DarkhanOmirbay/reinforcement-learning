"""Run one or more stages of experiments in parallel processes, as one queue (a new run starts as soon as a worker is
free, also across stages). Resumable: runs with a final.json are skipped, interrupted runs continue from their last
resume.pt checkpoint.

    python -m anygrasp.run_experiments --stages S1 S2 --workers 8 --nice 10
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from .experiments import STAGES

ROOT = Path(__file__).resolve().parent.parent


def jobs_for(stages):
    return [j for s in stages for j in STAGES[s]["jobs"]]


def run_dir(runs, cfg, seed):
    return Path(runs) / cfg / f"seed{seed}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", required=True, choices=list(STAGES))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--set", nargs="*", default=[], help="overrides passed to every run (smoke tests)")
    a = ap.parse_args(argv)
    runs = ROOT / a.runs
    todo = [(c, s) for c, s in jobs_for(a.stages) if not (run_dir(runs, c, s) / "final.json").exists()]
    running = []                                                          # (process, name)
    print(f"stages {' '.join(a.stages)}: {len(todo)} runs to do", flush=True)
    while todo or running:
        still = []
        for p, n in running:
            if p.poll() is None:
                still.append((p, n))
            else:
                print(f"finished {n} (code {p.returncode})", flush=True)
        running = still
        while todo and len(running) < a.workers:
            c, s = todo.pop(0)
            out = run_dir(runs, c, s)
            out.mkdir(parents=True, exist_ok=True)
            cmd = (["nice", "-n", str(a.nice)] if a.nice else []) + [sys.executable, "-m", "anygrasp.train", "--config",
                                                                    c, "--seed", str(s), "--out", str(out)]
            if a.set:
                cmd += ["--set", *a.set]
            log = open(out / "train.log", "a")
            running.append((subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), f"{c} seed{s}"))
            print(f"started {c} seed{s}", flush=True)
        time.sleep(5)
    print("done", flush=True)


if __name__ == "__main__":
    main()

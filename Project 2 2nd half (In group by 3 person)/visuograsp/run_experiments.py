"""Run a stage of experiments in parallel processes (resumable: runs with a final.json are skipped).

    python -m visuograsp.run_experiments --stage S1 --workers 4 --nice 10

A PPO run uses four environment processes and counts as four workers.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from .experiments import STAGES, config

ROOT = Path(__file__).resolve().parent.parent


def jobs_for(stage, runs="runs"):
    st = STAGES[stage]
    return [(c, s) for s in st["seeds"] for c in st["configs"]]           # seed-major: every config gets seed 0 first


def run_dir(runs, cfg, seed):
    return Path(runs) / cfg / f"seed{seed}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args(argv)
    todo = [(c, s) for c, s in jobs_for(a.stage) if not (run_dir(a.runs, c, s) / "final.json").exists()]
    running = []                                                          # (process, slots, name)
    print(f"stage {a.stage}: {len(todo)} runs to do", flush=True)
    while todo or running:
        running = [(p, k, n) for p, k, n in running if p.poll() is None or print(f"finished {n} (code {p.returncode})",
                                                                                   flush=True)]
        used = sum(k for _, k, _ in running)
        while todo:
            c, s = todo[0]
            slots = min(4, a.workers) if config(c)["algo"] == "ppo" else 1
            if used + slots > a.workers and running:
                break
            todo.pop(0)
            out = run_dir(a.runs, c, s)
            out.mkdir(parents=True, exist_ok=True)
            cmd = (["nice", "-n", str(a.nice)] if a.nice else []) + [sys.executable, "-m", "visuograsp.train",
                                                                    "--config", c, "--seed", str(s), "--out", str(out)]
            log = open(out / "train.log", "w")
            running.append((subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), slots, f"{c} seed{s}"))
            used += slots
            print(f"started {c} seed{s}", flush=True)
        time.sleep(5)
    print(f"stage {a.stage} done", flush=True)


if __name__ == "__main__":
    main()

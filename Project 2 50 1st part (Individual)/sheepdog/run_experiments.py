"""Run the training experiments (E1, E2, E4) over seeds with a bounded number of parallel processes.

  python -m sheepdog.run_experiments --experiments E1 E2 E4 --seeds 0 1 2 3 4 --workers 3

Finished runs (``runs/<config>/seed<k>/final.json`` present) are skipped, so the command can be re-run to resume.
E3, E5 and E6 reuse the E1 policies and logs; E7 uses the diagnostics logged during E1/E2 training.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPERIMENTS = {
    "E1": ["dqn", "td3", "sac"],
    "E2": ["dqn_vanilla", "dqn_double", "dqn_dueling", "dqn_per",
           "td3_no_twin", "td3_no_delay", "td3_no_smoothing", "sac_fixed_alpha"],
    "E4": ["dqn_sparse", "td3_sparse", "sac_sparse"],
    "E3": ["dqn_varsize", "td3_varsize", "sac_varsize"],   # trained on 10-20 sheep; tested by sheepdog.evaluate
}


def run_job(config, seed, runs, total_steps, nice=0):
    out = Path(runs) / config / f"seed{seed}"
    if (out / "final.json").exists():
        return config, seed, "skipped", 0.0
    out.mkdir(parents=True, exist_ok=True)
    prefix = ["nice", "-n", str(nice)] if nice else []   # lower CPU priority: the user's apps come first
    cmd = prefix + [sys.executable, "-m", "sheepdog.train", "--config", f"configs/{config}.yaml",
                    "--seed", str(seed), "--out", str(out)]
    if total_steps:
        cmd += ["--total-steps", str(total_steps)]
    t0 = time.time()
    with open(out / "stdout.txt", "w") as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    return config, seed, "ok" if code == 0 else f"failed ({code})", time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="+", default=["E1", "E2", "E4"])
    parser.add_argument("--configs", nargs="*", default=None, help="explicit config names instead of experiments")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--nice", type=int, default=0, help="run training at lower CPU priority (e.g. 10)")
    args = parser.parse_args()

    configs = args.configs or [c for e in args.experiments for c in EXPERIMENTS[e]]
    jobs = [(c, s) for s in args.seeds for c in configs]   # seed-major: every config gets seed 0 first
    print(f"{len(jobs)} jobs on {args.workers} workers", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_job, c, s, args.runs, args.total_steps, args.nice) for c, s in jobs]
        for fut in futures:
            config, seed, status, dt = fut.result()
            print(f"{config:18} seed{seed}: {status} ({dt / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()

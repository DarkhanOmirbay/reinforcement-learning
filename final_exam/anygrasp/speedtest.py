"""Speed test (G0): training steps per second of one run (environment with all cameras + SAC update every step) when
1, 3, 5 or 8 runs share the laptop. Writes results/speed.json, which the dashboard uses for its time estimates.

    python -m anygrasp.speedtest --seconds 45
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _worker(args):
    seconds, seed = args
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from .agents import make_agent
    from .env import AnyGraspEnv, EnvConfig
    from .experiments import BASE

    env = AnyGraspEnv(EnvConfig(**BASE["env"]))
    obs = env.reset(seed=seed)
    agent = make_agent(len(obs), env.n_act, len(env.priv), BASE["agent"], seed, buffer_size=50_000)
    n, measured, t0 = 0, 0, None
    while True:
        warm = n < 300
        act = agent.random_action() if warm else agent.act(obs, explore=True)
        priv = env.priv.copy()
        nobs, r, term, trunc, _ = env.step(act)
        agent.store(obs, act, r, nobs, float(term), priv, env.priv.copy())
        obs = env.reset(seed=seed + n) if (term or trunc) else nobs
        if not warm:
            agent.update()
            if t0 is None:
                t0 = time.time()
            measured += 1
            if time.time() - t0 > seconds:
                break
        n += 1
    env.cams.close()
    return measured / (time.time() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 3, 5, 8])
    a = ap.parse_args(argv)
    out = {"training_steps_per_s": {}, "per_process": {}}
    for k in a.levels:
        with mp.get_context("spawn").Pool(k) as pool:
            speeds = pool.map(_worker, [(a.seconds, 1000 * k + i) for i in range(k)])
        mean = sum(speeds) / len(speeds)
        out["training_steps_per_s"][k] = round(mean, 1)
        out["per_process"][k] = [round(s, 1) for s in speeds]
        print(f"{k} run(s) in parallel: {mean:5.1f} steps/s per run  (total {sum(speeds):6.1f} steps/s)", flush=True)
    sp = out["training_steps_per_s"]
    one, eight = sp.get(1), sp.get(8)
    ok = (one is None or one >= 45) and (eight is None or eight >= 30)
    out["verdict"] = "PASS" if ok else "FAIL"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "speed.json").write_text(json.dumps(out, indent=1))
    hours = 500_000 / (eight or one) / 3600 * 1.18 if (eight or one) else float("nan")
    print(f"\nG0 speed check: {out['verdict']} (need >= 45 steps/s alone and >= 30 with 8 in parallel)")
    print(f"one 500k-step run with 8 in parallel takes about {hours:.1f} h")


if __name__ == "__main__":
    main()

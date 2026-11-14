"""Evaluation of the trained policies beyond the in-run test grid (deterministic policy, ground-truth success):

* E7 generalisation: test-1 (3 and 9 cm, extreme aspect ratios), test-2 (unseen families) and YCB scans, each with
  uniform placements over the table and the hand at HOME;
* E9 robustness: one shared list of uniform placements, nominal and under test-time shifts (sensor noise x2, dim and
  bright light, hand-camera and overhead-camera calibration error, mass x2, friction x0.5, random hand start);
* E4 exploitation statistics come with every episode (false-confirmed episodes and frames).
The scripted reach-and-grasp controller is evaluated under the same conditions as a reference.

    python -m anygrasp.evaluate_runs --workers 8

Resumable: results/eval_runs.jsonl gets one line per (policy, seed, condition); finished lines are skipped.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N_EP = 60
CONDITIONS = {   # name: (env overrides, episode list)
    "test1": ({}, "test1"),
    "test2": ({}, "test2"),
    "test3_ycb": ({}, "test3"),
    "nominal": ({}, "e9"),
    "noise_x2": ({"depth_noise": 0.004, "rgb_noise": 8.0, "dropout": 0.02, "joint_noise": 0.01}, "e9"),
    "light_dim": ({"light_scale": 0.4}, "e9"),
    "light_bright": ({"light_scale": 1.8}, "e9"),
    "hand_cam_error": ({"cam_jitter_mm": 3.0, "cam_jitter_deg": 2.0}, "e9"),
    "top_cam_error": ({"top_jitter_mm": 3.0, "top_jitter_deg": 1.0}, "e9"),
    "top_cam_error_large": ({"top_jitter_mm": 30.0, "top_jitter_deg": 2.0}, "e9"),
    "mass_x2": ({"mass_scale": 2.0}, "e9"),
    "friction_half": ({"friction_scale": 0.5}, "e9"),
    "random_start": ({}, "e9_random"),
}
E7 = ("test1", "test2", "test3_ycb")
E9 = tuple(k for k in CONDITIONS if k not in E7)
SELECT = {"main": list(CONDITIONS), "residual": list(CONDITIONS), "scripted": list(CONDITIONS),
          "center_only": ["nominal", "random_start"], "M0": list(E7)}


def episodes(kind, n=N_EP):
    from .objects import TEST2_FAMILIES, TRAIN_FAMILIES
    from .placement import SEED_EVAL, random_episodes
    from .ycb import TEST3_FAMILIES

    if kind == "test1":
        return random_episodes(n, TRAIN_FAMILIES, SEED_EVAL + 100_000, "test1")
    if kind == "test2":
        return random_episodes(n, TEST2_FAMILIES, SEED_EVAL + 200_000, "test2")
    if kind == "test3":
        return random_episodes(n, TEST3_FAMILIES, SEED_EVAL + 300_000, "test3")
    if kind == "e9_random":
        return random_episodes(n, TRAIN_FAMILIES, SEED_EVAL, "train", start="random")
    return random_episodes(n, TRAIN_FAMILIES, SEED_EVAL, "train")


def run_job(job):
    import torch

    torch.set_num_threads(1)
    from .agents import make_agent
    from .env import AnyGraspEnv, EnvConfig
    from .experiments import BASE
    from .train import N_PHASES, Policy, evaluate, summarize

    name, seed, cond, n, runs = job
    over, kind = CONDITIONS[cond]
    if name == "scripted":
        env = AnyGraspEnv(EnvConfig(**{**BASE["env"], **over}))
        pol = Policy("scripted")
    else:
        ck = torch.load(ROOT / runs / name / f"seed{seed}" / "model.pt", map_location="cpu", weights_only=False)
        env = AnyGraspEnv(EnvConfig(**{**ck["config"]["env"], **over}))
        obs_dim, act_dim, priv_dim = ck["state"]["dims"]
        agent = make_agent(obs_dim, act_dim, priv_dim, ck["config"]["agent"], buffer_size=10)
        agent.load_state(ck["state"])
        residual = ck["algo"] == "sac_residual"
        pol = Policy("residual" if residual else "sac", agent, ck["config"].get("residual_beta", 0.5))
    rows = evaluate(env, pol, episodes(kind, n))
    env.cams.close()
    return {"policy": name, "seed": seed, "condition": cond, "summary": summarize(rows), "episodes": rows}


def jobs(runs="runs", n=N_EP):
    from .ycb import available

    out = []
    for name, conds in SELECT.items():
        if not available():
            conds = [c for c in conds if c != "test3_ycb"]
        seeds = [0] if name == "scripted" else sorted(int(p.parent.name[4:]) for p in
                                                       (ROOT / runs / name).glob("seed*/final.json"))
        out += [(name, s, c, n, runs) for s in seeds for c in conds]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=N_EP)
    ap.add_argument("--out", default="results/eval_runs.jsonl")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--only", nargs="*", help="conditions to run (default: all)")
    a = ap.parse_args(argv)
    out = ROOT / a.out
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["policy"], r["seed"], r["condition"]))
    todo = [j for j in jobs(a.runs, n=a.episodes) if j[:3] not in done and (not a.only or j[2] in a.only)]
    total = len(todo) + len(done)
    prog = out.parent / "eval_progress.json"
    prog.write_text(json.dumps({"done": len(done), "total": total}))
    print(f"{len(todo)} evaluations to do ({len(done)} done)", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool, open(out, "a") as f:
        for k, res in enumerate(pool.imap_unordered(run_job, todo)):
            f.write(json.dumps(res) + "\n")
            f.flush()
            prog.write_text(json.dumps({"done": len(done) + k + 1, "total": total}))
            s = res["summary"]
            print(f"{k + 1}/{len(todo)}  {res['policy']:11s} seed{res['seed']} {res['condition']:20s} GT "
                  f"{s['success']:.2f}  CV {s['cv_success']:.2f}  ({time.time() - t0:.0f} s)", flush=True)
    print("evaluation finished", flush=True)


if __name__ == "__main__":
    main()

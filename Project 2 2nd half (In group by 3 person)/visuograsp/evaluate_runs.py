"""Evaluation of trained policies (deterministic, ground-truth success) on held-out object sets and under test-time
shifts: E7 generalization (test-1, test-2, YCB test-3) and E9 robustness (sensor noise, lighting, camera calibration
error, mass and friction). The scripted claw grasp is evaluated under the same conditions as a reference.

    python -m visuograsp.evaluate_runs --workers 3

Resumable: results/eval_runs.jsonl gets one line per (policy, seed, condition); finished lines are skipped.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONDITIONS = {   # name: (env overrides, episodes per family)
    "test1": ({"object_set": "test1"}, 4),
    "test2": ({"object_set": "test2"}, 5),
    "test3_ycb": ({"object_set": "test3"}, 2),
    "nominal": ({}, 5),                       # E9 reference: the same episodes as every E9 shift, without the shift
    "noise_x2": ({"depth_noise": 0.004, "rgb_noise": 8.0, "dropout": 0.02, "joint_noise": 0.01}, 5),
    "light_dim": ({"light_scale": 0.4}, 5),
    "light_bright": ({"light_scale": 1.8}, 5),
    "camera_error": ({"cam_jitter_mm": 3.0, "cam_jitter_deg": 2.0}, 5),
    "mass_x2": ({"mass_scale": 2.0}, 5),
    "friction_half": ({"friction_scale": 0.5}, 5),
}
E7 = ("test1", "test2", "test3_ycb")
E9 = ("nominal", "noise_x2", "light_dim", "light_bright", "camera_error", "mass_x2", "friction_half")
SELECT = {"A_M1": list(CONDITIONS), "A_M0": list(E7), "scripted": list(CONDITIONS),
          "A_M1_syn2": list(CONDITIONS), "B_M1": list(E7)}


def families(over):
    from .objects import TEST2_FAMILIES, TRAIN_FAMILIES
    from .ycb import TEST3_FAMILIES
    return {"test2": TEST2_FAMILIES, "test3": TEST3_FAMILIES}.get(over.get("object_set"), TRAIN_FAMILIES)


def run_job(job):
    import torch

    torch.set_num_threads(1)
    from .agents import make_agent
    from .env import EnvConfig, VisuoGraspEnv
    from .objects import sample_object
    from .train import run_episode, summarize

    name, seed, cond = job
    over, per_family = CONDITIONS[cond]
    if name == "scripted":
        env_kw, agent = {"level": "A", "mode": "M1", "action": "joint", "detector": "D2"}, None
    else:
        ck = torch.load(ROOT / "runs" / name / f"seed{seed}" / "model.pt", map_location="cpu", weights_only=False)
        env_kw = dict(ck["config"]["env"])
    env = VisuoGraspEnv(EnvConfig(**{**env_kw, **over}))
    if name != "scripted":
        obs = env.reset(seed=0)
        agent = make_agent(ck["algo"], obs.shape[0], env.n_act, ck["config"]["agent"])
        agent.load_state(ck["state"])
    rows = []
    k0 = list(CONDITIONS).index("nominal" if cond in E9 else cond)   # E9: one shared episode list
    for k, fam in enumerate(families(over)):
        for j in range(per_family):
            s = 30_000_000 + 100_000 * k0 + 1000 * k + j
            obj = sample_object(np.random.default_rng(s), fam)
            if over.get("object_set") == "test1":
                rng = np.random.default_rng(s)
                obj = sample_object(rng, fam, size=float(rng.choice([0.03, 0.09])), aspect_extreme=bool(j % 2))
            policy = "scripted" if agent is None else (lambda o: agent.act(o, explore=False))
            rows.append(run_episode(env, policy, s, obj))
    env.cams.close()
    return {"policy": name, "seed": seed, "condition": cond, "summary": summarize(rows), "episodes": rows}


def jobs(runs="runs"):
    out = []
    for name, conds in SELECT.items():
        seeds = [0] if name == "scripted" else sorted(int(p.parent.name[4:]) for p in (ROOT / runs / name).glob("seed*/final.json"))
        out += [(name, s, c) for s in seeds for c in conds]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    out = ROOT / "results" / "eval_runs.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["policy"], r["seed"], r["condition"]))
    todo = [j for j in jobs() if j not in done]
    total = len(todo) + len(done)
    prog = ROOT / "results" / "eval_progress.json"
    prog.write_text(json.dumps({"done": len(done), "total": total}))
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool, open(out, "a") as f:
        for k, res in enumerate(pool.imap_unordered(run_job, todo)):
            f.write(json.dumps(res) + "\n")
            f.flush()
            prog.write_text(json.dumps({"done": len(done) + k + 1, "total": total}))
            s = res["summary"]
            print(f"{res['policy']:10s} seed{res['seed']} {res['condition']:14s} GT {s['success']:.2f}  CV {s['cv_success']:.2f}"
                  f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

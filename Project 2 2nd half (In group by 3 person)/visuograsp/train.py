"""Training loop (brief 6.3): SAC or TD3 on the state-based observation S1, with the contact signal chosen by the mode
(M0 privileged, M1 CV-confirmed, M2 + confidence, M3 + uncertainty penalty).

    python -m visuograsp.train --algo sac --level A --mode M1 --action synergy --steps 20000 --out runs/pilot

Writes to ``--out``: progress.json (step, ETA, recent success; rewritten every 500 steps), episodes.csv (one row per
training episode), eval.csv (deterministic evaluation on fixed seeds with ground-truth success), model.pt.
Time-limit truncation is not treated as terminal (bootstrapping continues through the horizon).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .agents import make_agent
from .env import EnvConfig, VisuoGraspEnv
from .scripted import ScriptedGrasp


def run_episode(env, policy, seed, obj=None):
    """One full episode; ``policy(obs, t)`` returns an action. Returns summary statistics."""
    obs = env.reset(seed=seed, obj=obj)
    ret, false_conf, steps, info = 0.0, 0, 0, {}
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs, steps))
        ret += r
        false_conf += int(np.sum(info["cv_confirmed"] & ~info["gt_contact"]))
        steps += 1
        done = term or trunc
    return {"return": ret, "success": float(info["success"]), "cv_success": float(info["cv_success"]),
            "false_confirmed_per_step": false_conf / steps, "family": info["family"]}


def evaluate(env, agent, seeds):
    rows = [run_episode(env, lambda o, t: agent.act(o, explore=False), s) for s in seeds]
    return {k: float(np.mean([r[k] for r in rows])) for k in ("return", "success", "cv_success",
                                                                "false_confirmed_per_step")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="sac", choices=["sac", "td3"])
    ap.add_argument("--level", default="A")
    ap.add_argument("--mode", default="M1")
    ap.add_argument("--action", default="joint", choices=["joint", "synergy"])
    ap.add_argument("--families", default=None, help="comma-separated train families (curriculum)")
    ap.add_argument("--size-range", default=None, help="e.g. 0.06,0.08 (curriculum: large objects first)")
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--warmup", type=int, default=2_000)
    ap.add_argument("--demo-episodes", type=int, default=0, help="prefill the buffer with scripted grasps")
    ap.add_argument("--eval-every", type=int, default=5_000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="runs/pilot")
    a = ap.parse_args(argv)

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig(level=a.level, mode=a.mode, action=a.action,
                    families=tuple(a.families.split(",")) if a.families else None,
                    size_range=tuple(map(float, a.size_range.split(","))) if a.size_range else None)
    env = VisuoGraspEnv(cfg)
    obs = env.reset(seed=a.seed * 1_000_003)
    agent = make_agent(a.algo, obs.shape[0], env.n_act, seed=a.seed)
    (out / "config.json").write_text(json.dumps({**vars(a), "obs_dim": int(obs.shape[0]), "act_dim": env.n_act}, indent=2))
    eval_seeds = [10_000_000 + i for i in range(a.eval_episodes)]

    # optional demonstrations: scripted claw grasps stored as ordinary transitions
    for d in range(a.demo_episodes):
        o = env.reset(seed=a.seed * 1_000_003 + 500_000 + d)
        pol = ScriptedGrasp(env)
        for t in range(cfg.horizon):
            act = pol(t).astype(np.float32)
            o2, r, term, trunc, _ = env.step(act)
            agent.store(o, act, r, o2, float(term))
            o = o2
    obs = env.reset(seed=a.seed * 1_000_003 + 1)

    ep_f = open(out / "episodes.csv", "w", newline="")
    ep_w = csv.writer(ep_f)
    ep_w.writerow(["step", "episode", "return", "success", "cv_success", "false_confirmed_per_step", "family"])
    ev_f = open(out / "eval.csv", "w", newline="")
    ev_w = csv.writer(ev_f)
    ev_w.writerow(["step", "return", "success", "cv_success", "false_confirmed_per_step"])

    t0, ep, ep_ret, ep_fc, ep_len = time.time(), 0, 0.0, 0, 0
    recent, diag = [], {}
    for step in range(1, a.steps + 1):
        act = agent.random_action() if step <= a.warmup else agent.act(obs, explore=True)
        nobs, r, term, trunc, info = env.step(act)
        agent.store(obs, act, r, nobs, float(term))
        obs = nobs
        ep_ret += r
        ep_fc += int(np.sum(info["cv_confirmed"] & ~info["gt_contact"]))
        ep_len += 1
        if step > a.warmup:
            diag = agent.update()
        if term or trunc:
            ep += 1
            row = [step, ep, round(ep_ret, 3), int(info["success"]), int(info["cv_success"]), round(ep_fc / ep_len, 4),
                   info["family"]]
            ep_w.writerow(row)
            ep_f.flush()
            recent = (recent + [row])[-20:]
            ep_ret, ep_fc, ep_len = 0.0, 0, 0
            if step % a.eval_every < cfg.horizon or step == a.steps:
                res = evaluate(env, agent, eval_seeds)
                ev_w.writerow([step] + [round(res[k], 4) for k in ("return", "success", "cv_success",
                                                                    "false_confirmed_per_step")])
                ev_f.flush()
                print(f"  eval @ {step}: return {res['return']:.1f}  GT success {res['success']:.2f}  "
                      f"CV success {res['cv_success']:.2f}", flush=True)
            obs = env.reset(seed=a.seed * 1_000_003 + 1 + ep)
        if step % 500 == 0 or step == a.steps:
            el = time.time() - t0
            eta = el / step * (a.steps - step)
            prog = {"step": step, "steps": a.steps, "episodes": ep, "elapsed_s": round(el), "eta_s": round(eta),
                    "recent_return": float(np.mean([r[2] for r in recent])) if recent else None,
                    "recent_success": float(np.mean([r[3] for r in recent])) if recent else None,
                    "recent_cv_success": float(np.mean([r[4] for r in recent])) if recent else None,
                    **{k: round(v, 4) for k, v in diag.items()}}
            (out / "progress.json").write_text(json.dumps(prog, indent=2))
            if step % 2000 == 0 or step == a.steps:
                print(f"step {step}/{a.steps}  {100 * step / a.steps:5.1f}%  elapsed {el / 60:5.1f} min  "
                      f"ETA {eta / 60:5.1f} min  recent return {prog['recent_return']}  "
                      f"success {prog['recent_success']}", flush=True)
    torch.save({"algo": a.algo, "obs_dim": int(obs.shape[0]), "act_dim": env.n_act, "state": agent.state(),
                "config": vars(a)}, out / "model.pt")
    ep_f.close()
    ev_f.close()


if __name__ == "__main__":
    main()

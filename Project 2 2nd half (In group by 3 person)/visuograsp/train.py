"""Training loop (brief 6.3) for SAC / TD3 (off-policy, one environment) and PPO (four environment processes).

    python -m visuograsp.train --config A_M1 --seed 0 --out runs/A_M1/seed0
    python -m visuograsp.train --config A_M1 --seed 0 --out runs/test --set steps=3000 env.mode=M0

Writes to ``--out``: config.json, progress.json (step, ETA, recent and evaluation success; rewritten every 500 steps),
episodes.csv (one row per training episode), eval.csv (periodic deterministic evaluation, ground-truth success),
model.pt, and final.json (final evaluation: 10 episodes per training family with fixed seeds, per-family and
per-episode results including exploitation statistics). Time-limit truncation is never treated as terminal.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .agents import make_agent
from .env import EnvConfig, VisuoGraspEnv
from .experiments import CURRICULUM_STAGE1, config
from .objects import TRAIN_FAMILIES, sample_object
from .scripted import ScriptedGrasp


def eval_plan(per_family, families=TRAIN_FAMILIES, base=10_000_000):
    """Fixed (family, seed) list: identical objects and poses for every run and every evaluation."""
    return [(fam, base + 1000 * k + j) for k, fam in enumerate(families) for j in range(per_family)]


def run_episode(env, policy, seed, obj=None):
    """One deterministic episode. ``policy`` maps an observation to an action, or is the string "scripted"."""
    obs = env.reset(seed=seed, obj=obj)
    if policy == "scripted":
        pol = ScriptedGrasp(env)
        act = lambda o, t: pol(t)
    else:
        act = lambda o, t: policy(o)
    ret, false_frames, steps, conf_sum, gt_sum = 0.0, 0, 0, 0, 0
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(act(obs, steps))
        ret += r
        false_frames += int(np.any(info["cv_confirmed"] & ~info["gt_contact"]))
        conf_sum += int(info["cv_confirmed"].sum())
        gt_sum += int(info["gt_contact"].sum())
        steps += 1
        done = term or trunc
    return {"family": info["family"], "return": round(ret, 3), "success": bool(info["success"]),
            "cv_success": bool(info["cv_success"]),
            "false_confirmed_episode": bool(info["cv_success"] and not info["success"]),
            "false_confirmed_frames": false_frames / steps, "confirmed_per_step": conf_sum / steps,
            "gt_contacts_per_step": gt_sum / steps}


def evaluate(env, policy, plan):
    rows = []
    saved = (env.cfg.families, env.cfg.size_range)
    env.cfg.families, env.cfg.size_range = None, None
    for fam, seed in plan:
        rows.append(run_episode(env, policy, seed, sample_object(np.random.default_rng(seed), fam)))
    env.cfg.families, env.cfg.size_range = saved
    return rows


def summarize(rows):
    keys = ("return", "success", "cv_success", "false_confirmed_episode", "false_confirmed_frames")
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["per_family"] = {f: float(np.mean([r["success"] for r in rows if r["family"] == f]))
                         for f in dict.fromkeys(r["family"] for r in rows)}
    return out


class Logger:
    def __init__(self, out, total):
        self.out, self.total, self.t0 = out, total, time.time()
        self.ep_f = open(out / "episodes.csv", "w", newline="")
        self.ep = csv.writer(self.ep_f)
        self.ep.writerow(["step", "episode", "return", "success", "cv_success", "false_confirmed_frames", "family"])
        self.ev_f = open(out / "eval.csv", "w", newline="")
        self.ev = csv.writer(self.ev_f)
        self.ev.writerow(["step", "return", "success", "cv_success", "false_confirmed_episode"])
        self.recent, self.last_eval, self.n_ep = [], None, 0

    def episode(self, step, ret, success, cv_success, false_frac, family):
        self.n_ep += 1
        self.ep.writerow([step, self.n_ep, round(ret, 3), int(success), int(cv_success), round(false_frac, 4), family])
        self.ep_f.flush()
        self.recent = (self.recent + [(ret, success, cv_success)])[-30:]

    def evaluation(self, step, s):
        self.last_eval = s
        self.ev.writerow([step, round(s["return"], 3), round(s["success"], 4), round(s["cv_success"], 4),
                          round(s["false_confirmed_episode"], 4)])
        self.ev_f.flush()
        print(f"  eval @ {step}: return {s['return']:.1f}  GT success {s['success']:.2f}  CV success "
              f"{s['cv_success']:.2f}", flush=True)

    def progress(self, step, diag=None):
        wall = time.time() - self.t0
        r = np.array(self.recent) if self.recent else None
        prog = {"step": step, "total": self.total, "wall": round(wall), "eta": round(wall / max(step, 1) * (self.total - step)),
                "recent_return": float(r[:, 0].mean()) if r is not None else None,
                "recent_success": float(r[:, 1].mean()) if r is not None else None,
                "eval_success": self.last_eval["success"] if self.last_eval else None,
                **{k: round(float(v), 4) for k, v in (diag or {}).items()}}
        (self.out / "progress.json").write_text(json.dumps(prog, indent=1))
        return prog

    def close(self):
        self.ep_f.close()
        self.ev_f.close()


def env_config(cfg, curriculum):
    kw = dict(cfg["env"])
    if curriculum:
        kw.update(CURRICULUM_STAGE1)
    return EnvConfig(**kw)


def train_off_policy(cfg, seed, out, log):
    curriculum = cfg["curriculum_steps"] > 0
    env = VisuoGraspEnv(env_config(cfg, curriculum))
    obs = env.reset(seed=seed * 1_000_003)
    agent = make_agent(cfg["algo"], obs.shape[0], env.n_act, cfg["agent"], seed=seed)
    plan = eval_plan(cfg["eval_episodes"] // len(TRAIN_FAMILIES))
    for d in range(cfg["demo_episodes"]):
        o = env.reset(seed=seed * 1_000_003 + 500_000 + d)
        pol = ScriptedGrasp(env)
        for t in range(env.cfg.horizon):
            act = pol(t).astype(np.float32)
            o2, r, term, trunc, _ = env.step(act)
            agent.store(o, act, r, o2, float(term))
            o = o2
    episode, next_eval, best = 0, cfg["eval_every"], (-1.0, 0, None)
    obs = env.reset(seed=seed * 1_000_003 + 1)
    ret, false_frames, ep_len, diag = 0.0, 0, 0, {}
    for step in range(1, cfg["steps"] + 1):
        act = agent.random_action() if step <= cfg["warmup"] else agent.act(obs, explore=True)
        nobs, r, term, trunc, info = env.step(act)
        agent.store(obs, act, r, nobs, float(term))
        obs = nobs
        ret += r
        false_frames += int(np.any(info["cv_confirmed"] & ~info["gt_contact"]))
        ep_len += 1
        if step > cfg["warmup"]:
            diag = agent.update()
        if term or trunc:
            episode += 1
            log.episode(step, ret, info["success"], info["cv_success"], false_frames / ep_len, info["family"])
            ret, false_frames, ep_len = 0.0, 0, 0
            if curriculum and step >= cfg["curriculum_steps"]:
                env.cfg.families, env.cfg.size_range, curriculum = None, None, False
            if step >= next_eval:
                next_eval += cfg["eval_every"]
                s = summarize(evaluate(env, lambda o: agent.act(o, explore=False), plan))
                log.evaluation(step, s)
                if s["success"] >= best[0]:
                    best = (s["success"], step, copy.deepcopy(agent.state()))
            obs = env.reset(seed=seed * 1_000_003 + 1 + episode)
        if step % 500 == 0:
            log.progress(step, diag)
    return env, agent, best


def train_ppo(cfg, seed, out, log, n_envs=4):
    from .vec import SubprocVecEnv

    vec = SubprocVecEnv(env_config(cfg, False), n_envs, seed)
    env = VisuoGraspEnv(env_config(cfg, False))                         # evaluation only (one renderer here)
    obs = vec.reset()
    agent = make_agent("ppo", obs.shape[1], env.n_act, cfg["agent"], seed=seed)
    c = agent.cfg
    plan = eval_plan(cfg["eval_episodes"] // len(TRAIN_FAMILIES))
    step, ep_ret, ep_false, ep_len, next_eval, diag = 0, np.zeros(n_envs), np.zeros(n_envs), np.zeros(n_envs), cfg["eval_every"], {}
    best = (-1.0, 0, None)
    while step < cfg["steps"]:
        buf = {k: [] for k in ("obs", "act", "logp", "val", "rew", "done")}
        for _ in range(c.n_steps):
            agent.norm.update(obs)
            o_n = agent.norm(obs)
            act = np.stack([agent.act(o, explore=True) for o in obs])
            logp, val = agent.evaluate(o_n, act.astype(np.float32))
            nobs, r, term, trunc, info = vec.step(act)
            r = r.astype(np.float64)
            for i in range(n_envs):
                ep_ret[i] += r[i]
                ep_false[i] += int(info[i]["false_confirmed"] > 0)
                ep_len[i] += 1
                if trunc[i] and not term[i]:                                 # bootstrap through the time limit
                    r[i] += c.gamma * agent.value(agent.norm(info[i]["final_obs"][None]))[0]
                if term[i] or trunc[i]:
                    log.episode(step + i + 1, ep_ret[i], info[i]["success"], info[i]["cv_success"],
                                ep_false[i] / ep_len[i], info[i]["family"])
                    ep_ret[i] = ep_false[i] = ep_len[i] = 0
            for k, v in zip(buf, (o_n, act, logp, val, r, term | trunc)):
                buf[k].append(v)
            obs = nobs
            step += n_envs
            if step % 500 < n_envs:
                log.progress(step, diag)
        last_val = agent.value(agent.norm(obs))
        rew, val, done = np.array(buf["rew"]), np.array(buf["val"]), np.array(buf["done"])
        adv = np.zeros_like(rew)
        gae = np.zeros(n_envs)
        for t in reversed(range(c.n_steps)):
            nv = last_val if t == c.n_steps - 1 else val[t + 1]
            delta = rew[t] + c.gamma * nv * (1 - done[t]) - val[t]
            gae = delta + c.gamma * c.lam * (1 - done[t]) * gae
            adv[t] = gae
        batch = {"obs": np.concatenate(buf["obs"]).astype(np.float32), "act": np.concatenate(buf["act"]).astype(np.float32),
                 "logp": np.concatenate(buf["logp"]), "adv": adv.reshape(-1), "ret": (adv + val).reshape(-1)}
        diag = agent.update(batch)
        if step >= next_eval or step >= cfg["steps"]:
            next_eval += cfg["eval_every"]
            s = summarize(evaluate(env, lambda o: agent.act(o, explore=False), plan))
            log.evaluation(step, s)
            if s["success"] >= best[0]:
                best = (s["success"], step, copy.deepcopy(agent.state()))
    vec.close()
    return env, agent, best


def parse_overrides(items):
    out = {}
    for item in items or []:
        key, val = item.split("=", 1)
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="A_M1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", help="overrides, e.g. steps=5000 env.mode=M0")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    cfg = config(a.config, parse_overrides(a.set))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "seed": a.seed}, indent=2))
    log = Logger(out, cfg["steps"])
    t0 = time.time()
    trainer = train_ppo if cfg["algo"] == "ppo" else train_off_policy
    env, agent, best = trainer(cfg, a.seed, out, log)
    log.progress(cfg["steps"])
    torch.save({"algo": cfg["algo"], "config": cfg, "state": agent.state()}, out / "model_last.pt")
    if best[2] is not None:                                        # model selection on the validation evaluations
        agent.load_state(best[2])
    torch.save({"algo": cfg["algo"], "config": cfg, "state": agent.state(), "selected_step": best[1]}, out / "model.pt")
    rows = evaluate(env, lambda o: agent.act(o, explore=False), eval_plan(cfg["final_episodes"], base=20_000_000))
    final = {"config": cfg["name"], "seed": a.seed, "selected_step": best[1], "validation_success": best[0],
             "summary": summarize(rows), "episodes": rows, "wall": time.time() - t0}
    (out / "final.json").write_text(json.dumps(final, indent=1))
    print(f"final: GT success {final['summary']['success']:.2f}  CV success {final['summary']['cv_success']:.2f}  "
          f"({final['wall'] / 60:.1f} min)", flush=True)
    log.close()


if __name__ == "__main__":
    main()

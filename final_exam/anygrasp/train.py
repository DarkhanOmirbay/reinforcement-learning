"""Training loop (one environment, off-policy SAC; full RL or residual RL), resumable.

    python -m anygrasp.train --config main --seed 0 --out runs/main/seed0
    python -m anygrasp.train --config main --seed 0 --out runs_smoke/main --set steps=1500 eval_every=1000

Writes to ``--out``:
* config.json; progress.json (step, ETA, recent and validation success, curriculum level, Q and alpha; every 500
  steps); episodes.csv (one row per training episode); eval.csv (validation: 36 fixed episodes, ground truth);
* model.pt (best validation checkpoint, written as soon as it is found), model_last.pt;
* resume.pt every ``checkpoint_every`` steps (agent with optimisers and buffers, RNG states, curriculum, counters):
  an interrupted run continues from there; deleted once final.json exists;
* final.json: the 100-episode test grid with the selected policy, one row per episode.
Time-limit truncation is never treated as terminal; leaving the table is.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from .agents import make_agent
from .controller import ReachGraspController, ResidualPolicy
from .env import AnyGraspEnv, EnvConfig
from .experiments import config
from .placement import (HOME_START, SEED_DEMO, ReachCurriculum, episode_object, grid_episodes, random_start,
                        validation_episodes)

N_PHASES = 8


# ----------------------------------------------------------------------------------------------- policies
class Policy:
    """Uniform interface for evaluation: begin(env) at episode start, __call__(obs) -> action."""

    def __init__(self, kind, agent=None, beta=0.5):
        self.kind, self.agent, self.beta = kind, agent, beta

    def begin(self, env):
        self.env = env
        if self.kind == "scripted":
            self.ctl = ReachGraspController(env)
        elif self.kind == "residual":
            self.res = ResidualPolicy(env, self.agent, self.beta)
            self.res.begin()

    def __call__(self, obs):
        if self.kind == "scripted":
            return self.ctl(obs)
        if self.kind == "residual":
            x = self.res.augment(obs)
            return self.res.combine(self.agent.act(x, explore=False))
        return self.agent.act(obs, explore=False)


def run_episode(env, policy, ep):
    """One deterministic episode of an episode spec (seed, family, xy, yaw, start); ground-truth success."""
    obs = env.reset(seed=ep["seed"], obj=episode_object(ep), xy=ep["xy"], yaw=ep["yaw"], start=ep["start"])
    policy.begin(env)
    ret, false_frames, conf_sum = 0.0, 0, 0
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        ret += r
        false_frames += int(np.any(info["cv_confirmed"] & ~info["gt_contact"]))
        conf_sum += int(info["cv_confirmed"].sum())
        done = term or trunc
    out = env.episode_summary()
    out.update(seed=ep["seed"], yaw_bin=ep.get("yaw_bin"), object_set=ep.get("object_set", "train"),
               **{"return": round(ret, 3), "false_confirmed_frames": round(false_frames / env.t, 4),
                  "false_confirmed_episode": bool(out["cv_success"] and not out["success"]),
                  "confirmed_per_step": round(conf_sum / env.t, 4)})
    return out


def evaluate(env, policy, episodes):
    saved = env.cfg.stop_on_success
    env.cfg.stop_on_success = True                     # evaluation episodes end at success (saves ~30 % time)
    rows = [run_episode(env, policy, ep) for ep in episodes]
    env.cfg.stop_on_success = saved
    return rows


def summarize(rows):
    keys = ("return", "success", "cv_success", "false_confirmed_episode", "false_confirmed_frames")
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    for group in ("zone", "family"):
        out[f"per_{group}"] = {g: float(np.mean([r["success"] for r in rows if r[group] == g]))
                               for g in dict.fromkeys(r[group] for r in rows)}
    return out


# ----------------------------------------------------------------------------------------------- logging
class Logger:
    EP_FIELDS = ["step", "episode", "return", "success", "cv_success", "false_confirmed_frames", "family", "zone",
                 "category", "reach_dist", "start_kind", "curriculum_level"]
    EV_FIELDS = ["step", "return", "success", "cv_success", "false_confirmed_episode", "inner", "edge", "corner"]

    def __init__(self, out, total, resume=False, resume_step=None):
        self.out, self.total, self.t0 = out, total, time.time()
        if resume and resume_step is not None:          # drop rows logged after the checkpoint (they are replayed)
            for name in ("episodes.csv", "eval.csv"):
                p = out / name
                if p.exists():
                    rows = list(csv.reader(open(p)))
                    keep = rows[:1] + [r for r in rows[1:] if r and int(r[0]) <= resume_step]
                    with open(p, "w", newline="") as f:
                        csv.writer(f).writerows(keep)
        mode = "a" if resume else "w"
        self.ep_f = open(out / "episodes.csv", mode, newline="")
        self.ev_f = open(out / "eval.csv", mode, newline="")
        self.ep, self.ev = csv.writer(self.ep_f), csv.writer(self.ev_f)
        if not resume:
            self.ep.writerow(self.EP_FIELDS)
            self.ev.writerow(self.EV_FIELDS)
        self.recent, self.last_eval, self.n_ep, self.wall0 = [], None, 0, 0.0
        self.last_diag, self.last_level = {}, None

    def episode(self, step, ret, s, start_kind, level):
        self.n_ep += 1
        self.ep.writerow([step, self.n_ep, round(ret, 3), int(s["success"]), int(s["cv_success"]),
                          s.get("false_frac", 0.0), s["family"], s["zone"], s["category"], s["reach_dist"], start_kind,
                          level])
        self.ep_f.flush()
        self.recent = (self.recent + [(ret, s["success"])])[-40:]

    def evaluation(self, step, s):
        self.last_eval = s
        z = s["per_zone"]
        self.ev.writerow([step, round(s["return"], 3), round(s["success"], 4), round(s["cv_success"], 4),
                          round(s["false_confirmed_episode"], 4)] + [round(z.get(k, float("nan")), 4)
                                                                      for k in ("inner", "edge", "corner")])
        self.ev_f.flush()
        print(f"  eval @ {step}: GT success {s['success']:.2f} (inner {z.get('inner', 0):.2f}, edge "
              f"{z.get('edge', 0):.2f}, corner {z.get('corner', 0):.2f})  CV success {s['cv_success']:.2f}", flush=True)

    def wall(self):
        return self.wall0 + time.time() - self.t0

    def progress(self, step, diag=None, level=None):
        if diag:
            self.last_diag, self.last_level = diag, level
        diag, level = diag or self.last_diag, level if level is not None else self.last_level
        wall = self.wall()
        r = np.array(self.recent, float) if self.recent else None
        prog = {"step": step, "total": self.total, "wall": round(wall),
                "eta": round(wall / max(step, 1) * (self.total - step)),
                "recent_return": float(r[:, 0].mean()) if r is not None else None,
                "recent_success": float(r[:, 1].mean()) if r is not None else None,
                "eval_success": self.last_eval["success"] if self.last_eval else None, "curriculum_level": level,
                **{k: round(float(v), 4) for k, v in (diag or {}).items()}}
        tmp = self.out / "progress.json.tmp"
        tmp.write_text(json.dumps(prog, indent=1))
        os.replace(tmp, self.out / "progress.json")
        return prog

    def close(self):
        self.ep_f.close()
        self.ev_f.close()


# ----------------------------------------------------------------------------------------------- training
def demo_episodes(env, agent, cfg, seed, aug):
    """``demo_episodes`` controller episodes (half with action noise) into the demo buffer, privileged state
    included; successful episodes are flagged for Q-filtered behaviour cloning."""
    n, k_noise = cfg["demo_episodes"], int(cfg["demo_episodes"] * cfg["demo_noise_frac"])
    rng = np.random.default_rng(seed + 77)
    succ = 0
    for d in range(n):
        s = SEED_DEMO + 1000 * seed + d
        obs = env.reset(seed=s, start=HOME_START if d % 2 == 0 else random_start(rng))
        ctl = ReachGraspController(env, noise=cfg["demo_noise"] if d < k_noise else 0.0, rng=rng)
        traj, done = [], False
        while not done:
            priv = env.priv.copy()
            act = ctl(obs)
            nobs, r, term, trunc, _ = env.step(act)
            traj.append((aug(obs), act, r, aug(nobs), float(term), priv, env.priv.copy()))
            obs, done = nobs, term or trunc
        good = env.ever_success
        succ += good
        for t in traj:
            agent.store_demo(*t, good)
    return succ / max(n, 1)


def save_resume(path, agent, step, episode, env, curriculum, rng, best, log, extra):
    state = {"agent": agent.full_state(), "step": step, "episode": episode, "env_rng": env.rng.bit_generator.state,
             "curriculum": curriculum.state_dict() if curriculum else None, "rng": rng.bit_generator.state,
             "best": best, "n_ep": log.n_ep, "recent": log.recent, "wall": log.wall(),
             "last_eval": log.last_eval, **extra}
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def train(cfg, seed, out, resume=True):
    torch.manual_seed(seed)
    env = AnyGraspEnv(EnvConfig(**cfg["env"]))
    residual = cfg["algo"] == "sac_residual"
    obs = env.reset(seed=seed * 1_000_003)
    obs_dim = len(obs) + (env.n_act + N_PHASES if residual else 0)
    priv_dim = len(env.priv) if cfg["asym"] else 0
    agent = make_agent(obs_dim, env.n_act, priv_dim, cfg["agent"], seed, buffer_size=cfg["steps"] + 1000,
                       demo_size=cfg["demo_episodes"] * env.cfg.horizon + 1)
    if residual:
        agent.init_residual()
    rpol = ResidualPolicy(env, agent, cfg["residual_beta"]) if residual else None
    aug = (lambda o: np.concatenate([o, np.zeros(env.n_act + N_PHASES, np.float32)])) if residual else (lambda o: o)
    curriculum = ReachCurriculum(**cfg["curriculum_cfg"]) if cfg["curriculum"] else None
    val_eps = validation_episodes()[: cfg.get("val_episodes", 36)]
    rng = np.random.default_rng(seed + 991)
    resume_path = out / "resume.pt"
    start_step, episode, best = 0, 0, (-1.0, 0)
    st = None
    if resume and resume_path.exists():
        with open(resume_path, "rb") as f:
            st = pickle.load(f)
    log = Logger(out, cfg["steps"], resume=st is not None, resume_step=st["step"] if st else None)
    if st is not None:
        agent.load_full_state(st["agent"])
        start_step, episode, best = st["step"], st["episode"], tuple(st["best"])
        env.rng.bit_generator.state = st["env_rng"]
        rng.bit_generator.state = st["rng"]
        if curriculum and st["curriculum"]:
            curriculum.load_state_dict(st["curriculum"])
        log.n_ep, log.recent, log.wall0, log.last_eval = st["n_ep"], st["recent"], st["wall"], st["last_eval"]
        print(f"resumed at step {start_step:,} (episode {episode})", flush=True)
    elif cfg["demo_episodes"] > 0:
        t0 = time.time()
        rate = demo_episodes(env, agent, cfg, seed, aug)
        print(f"{cfg['demo_episodes']} demonstrations, {rate:.0%} successful ({time.time() - t0:.0f} s)", flush=True)

    def start_fn(r, obj_xy, obj_top, ideal_yaw):
        return curriculum.sample_start(r, obj_xy, obj_top, ideal_yaw) if curriculum else (
            (0.0, 0.0, 0.35, 0.0) if r.random() < 0.5 else random_start(r))

    def new_episode(ep_idx):
        o = env.reset(seed=seed * 1_000_003 + 1 + ep_idx, start=start_fn)
        if residual:
            rpol.begin()
            return rpol.augment(o)
        return o

    obs = new_episode(episode)
    ret, false_frames, diag = 0.0, 0, {}
    next_eval = (start_step // cfg["eval_every"] + 1) * cfg["eval_every"]
    next_ckpt = (start_step // cfg["checkpoint_every"] + 1) * cfg["checkpoint_every"]
    warm = cfg["warmup"]
    for step in range(start_step + 1, cfg["steps"] + 1):
        priv = env.priv.copy()
        if residual:
            a_res = (np.clip(0.1 * rng.normal(size=env.n_act), -1, 1).astype(np.float32) if step <= warm
                     else agent.act(obs, explore=True))
            act_env, act_store = rpol.combine(a_res), a_res
        else:
            act_env = act_store = agent.random_action() if step <= warm else agent.act(obs, explore=True)
        nobs, r, term, trunc, info = env.step(act_env)
        nobs_a = rpol.augment(nobs) if residual else nobs
        agent.store(obs, act_store, r, nobs_a, float(term), priv, env.priv.copy())
        obs = nobs_a
        ret += r
        false_frames += int(np.any(info["cv_confirmed"] & ~info["gt_contact"]))
        if step > warm:
            frac = cfg["demo_frac"] * (1.0 if step < cfg["demo_frac_until"] else 0.0)
            bc = cfg["bc_weight"] * max(0.0, 1.0 - step / cfg["bc_until"]) if cfg["bc_weight"] > 0 else 0.0
            diag = agent.update(frac, bc, train_actor=agent.updates >= cfg["critic_warmup_updates"])
        if term or trunc:
            episode += 1
            s = env.episode_summary()
            s["false_frac"] = round(false_frames / env.t, 4)
            kind = curriculum.last_kind if curriculum else "final"
            level = curriculum.level if curriculum else None
            log.episode(step, ret, s, kind, level)
            if curriculum:
                curriculum.update(step, s["success"])
            ret, false_frames = 0.0, 0
            if step >= next_eval:
                next_eval += cfg["eval_every"]
                pol = Policy("residual", agent, cfg["residual_beta"]) if residual else Policy("sac", agent)
                sm = summarize(evaluate(env, pol, val_eps))
                log.evaluation(step, sm)
                if sm["success"] >= best[0]:
                    best = (sm["success"], step)
                    torch.save({"algo": cfg["algo"], "config": cfg, "state": agent.state(), "selected_step": step,
                                "validation_success": sm["success"]}, out / "model.pt")
            if step >= next_ckpt:
                next_ckpt += cfg["checkpoint_every"]
                save_resume(resume_path, agent, step, episode, env, curriculum, rng, best, log, {})
            obs = new_episode(episode)
        if step % 500 == 0:
            log.progress(step, diag, curriculum.level if curriculum else None)
    return env, agent, best, log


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
    ap.add_argument("--config", default="main")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", help="overrides, e.g. steps=5000 env.mode=M0")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    cfg = config(a.config, parse_overrides(a.set))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "seed": a.seed}, indent=2))
    env, agent, best, log = train(cfg, a.seed, out, resume=not a.no_resume)
    log.progress(cfg["steps"])
    residual = cfg["algo"] == "sac_residual"
    torch.save({"algo": cfg["algo"], "config": cfg, "state": agent.state()}, out / "model_last.pt")
    if (out / "model.pt").exists():                                    # model selection on validation
        agent.load_state(torch.load(out / "model.pt", map_location="cpu", weights_only=False)["state"])
    else:
        torch.save({"algo": cfg["algo"], "config": cfg, "state": agent.state(), "selected_step": cfg["steps"],
                    "validation_success": None}, out / "model.pt")
    pol = Policy("residual", agent, cfg["residual_beta"]) if residual else Policy("sac", agent)
    t0 = time.time()
    rows = evaluate(env, pol, grid_episodes()[: cfg.get("final_episodes", 100)])
    final = {"config": cfg["name"], "seed": a.seed, "selected_step": best[1], "validation_success": best[0],
             "summary": summarize(rows), "episodes": rows, "wall": log.wall(), "test_wall": time.time() - t0}
    (out / "final.json").write_text(json.dumps(final, indent=1))
    (out / "resume.pt").unlink(missing_ok=True)
    print(f"final (test grid, {len(rows)} episodes): GT success {final['summary']['success']:.2f}  CV success "
          f"{final['summary']['cv_success']:.2f}  per zone {final['summary']['per_zone']}  "
          f"({final['wall'] / 60:.1f} min)", flush=True)
    log.close()


if __name__ == "__main__":
    main()

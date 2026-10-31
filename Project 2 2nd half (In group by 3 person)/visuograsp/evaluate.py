"""Evaluate a policy (the scripted claw grasp or a trained checkpoint) per object family on the train, test-1 and
test-2 sets with ground-truth success (brief 4.4) and CV success, at level A.

    python -m visuograsp.evaluate --policy scripted --episodes 10 --out results/scripted_baseline
    python -m visuograsp.evaluate --policy runs/x/model.pt --episodes 10 --out results/x
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .agents import make_agent
from .env import EnvConfig, VisuoGraspEnv
from .objects import TEST2_FAMILIES, TRAIN_FAMILIES, sample_object
from .scripted import ScriptedGrasp

ROOT = Path(__file__).resolve().parent.parent
SETS = {"train": TRAIN_FAMILIES, "test1": TRAIN_FAMILIES, "test2": TEST2_FAMILIES}


def make_object(rng, split, fam):
    if split == "test1":
        return sample_object(rng, fam, size=float(rng.choice([0.03, 0.09])), aspect_extreme=bool(rng.random() < 0.5))
    return sample_object(rng, fam)


def load_policy(spec, env):
    if spec == "scripted":
        return None
    ck = torch.load(spec, map_location="cpu", weights_only=False)
    agent = make_agent(ck["algo"], ck["obs_dim"], ck["act_dim"])
    agent.load_state(ck["state"])
    return agent


def run(env, agent, obj, seed):
    obs = env.reset(seed=seed, obj=obj)
    pol = ScriptedGrasp(env) if agent is None else None
    false_conf = 0
    for t in range(env.cfg.horizon):
        a = pol(t) if agent is None else agent.act(obs, explore=False)
        obs, r, _, _, info = env.step(a)
        false_conf += int(np.sum(info["cv_confirmed"] & ~info["gt_contact"]))
    return {"success": bool(info["success"]), "cv_success": bool(info["cv_success"]),
            "false_confirmed_per_step": false_conf / env.cfg.horizon, "size": obj["size"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="scripted")
    ap.add_argument("--mode", default="M1")
    ap.add_argument("--action", default="joint")
    ap.add_argument("--episodes", type=int, default=10, help="per family and set")
    ap.add_argument("--sets", default="train,test1,test2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/scripted_baseline")
    a = ap.parse_args(argv)
    env = VisuoGraspEnv(EnvConfig(level="A", mode=a.mode, action=a.action))
    env.reset(seed=0)
    agent = load_policy(a.policy, env)
    res = {"policy": a.policy, "mode": a.mode, "episodes_per_family": a.episodes, "sets": {}}
    for split in a.sets.split(","):
        res["sets"][split] = {}
        for k, fam in enumerate(SETS[split]):
            rng = np.random.default_rng([a.seed, k, len(split)])
            rows = [run(env, agent, make_object(rng, split, fam), 20_000_000 + 1000 * k + e) for e in range(a.episodes)]
            res["sets"][split][fam] = {"success": float(np.mean([r["success"] for r in rows])),
                                       "cv_success": float(np.mean([r["cv_success"] for r in rows])),
                                       "false_confirmed_per_step": float(np.mean([r["false_confirmed_per_step"]
                                                                                  for r in rows])),
                                       "episodes": rows}
            print(f"{split:6s} {fam:10s} GT success {res['sets'][split][fam]['success']:.2f}   "
                  f"CV success {res['sets'][split][fam]['cv_success']:.2f}", flush=True)
        vals = res["sets"][split].values()
        res["sets"][split]["_mean"] = {"success": float(np.mean([v["success"] for v in vals])),
                                       "cv_success": float(np.mean([v["cv_success"] for v in vals]))}
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(12, 4))
    labels, gt, cv, colors = [], [], [], []
    palette = {"train": "tab:blue", "test1": "tab:green", "test2": "tab:orange"}
    for split, fams in res["sets"].items():
        for fam, v in fams.items():
            if fam.startswith("_"):
                continue
            labels.append(f"{fam}\n{split}")
            gt.append(v["success"])
            cv.append(v["cv_success"])
            colors.append(palette[split])
    x = np.arange(len(labels))
    ax.bar(x - 0.2, gt, 0.4, color=colors, label="ground-truth success")
    ax.bar(x + 0.2, cv, 0.4, color=colors, alpha=0.45, hatch="//", label="CV success")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("success rate")
    means = ", ".join(f"{s}: GT {v['_mean']['success']:.2f} / CV {v['_mean']['cv_success']:.2f}"
                      for s, v in res["sets"].items())
    ax.set_title(f"{'Scripted claw grasp' if a.policy == 'scripted' else a.policy}, level A, {a.episodes} episodes "
                 f"per family ({means})", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / (Path(a.out).name + ".png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()

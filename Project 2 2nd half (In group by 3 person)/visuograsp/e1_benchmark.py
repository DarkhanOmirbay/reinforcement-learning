"""E1: detector benchmark (brief 7, RQ1). D0, D1, D2 and their ensemble are scored on every frame of complete
perturbed scripted rollouts (no subsampling) under four conditions: training families (new seeds, randomized
lighting), unseen test-2 shapes, held-out lighting (0.4x and 1.8x), and doubled sensor noise. Raw and confirmed
(K = 3 with hysteresis) metrics, detection delay, and a breakdown by occlusion.

    python -m visuograsp.e1_benchmark --episodes 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .detector_eval import auroc, confirm_offline, delays, ece, prf
from .env import EnvConfig, VisuoGraspEnv
from .objects import TEST2_FAMILIES, TRAIN_FAMILIES, sample_object
from .perception import true_gaps
from .scripted import ScriptedGrasp

ROOT = Path(__file__).resolve().parent.parent
DETECTORS = ("D0", "D1", "D2", "ensemble")
CONDITIONS = {"train families": ({}, TRAIN_FAMILIES), "unseen shapes (test-2)": ({}, TEST2_FAMILIES),
              "unseen lighting": ({"light_scale": "holdout"}, TRAIN_FAMILIES),
              "2x sensor noise": ({"depth_noise": 0.004, "rgb_noise": 8.0, "dropout": 0.02}, TRAIN_FAMILIES)}


def rollout(env, obj, seed, rng, horizon=120):
    env.reset(seed=seed, obj=obj)
    pol = ScriptedGrasp(env, close_start=int(rng.integers(10, 20)), close_steps=int(rng.integers(12, 30)),
                        closure=np.repeat(rng.uniform(0.55, 1.1, 4), 4))
    noise = rng.uniform(0.0, 0.3)
    rec = {k: [] for k in ("gt", "D0", "D1", "D2", "ensemble", "vis_w", "vis_s", "true_gap")}
    for t in range(horizon):
        a = pol(t)
        a[:16] += noise * rng.normal(size=16)
        _, _, _, _, info = env.step(a)
        p = env.det_probs
        rec["gt"].append(info["gt_contact"])
        for k in ("D0", "D1", "D2"):
            rec[k].append(p[k])
        rec["ensemble"].append((p["D0"] + p["D1"] + p["D2"]) / 3)
        cg = env.detector.cam_gaps
        rec["vis_w"].append(np.isfinite(cg["wrist_cam"]) & (cg["wrist_cam"] < 0.01))
        rec["vis_s"].append(np.isfinite(cg["side_cam"]) & (cg["side_cam"] < 0.01))
        rec["true_gap"].append(true_gaps(env.model, env.data))
    return {k: np.array(v) for k, v in rec.items()}


def score(recs):
    """recs: list of per-episode dicts of (T, 4) arrays."""
    gt = np.stack([r["gt"] for r in recs])
    out = {}
    for det in DETECTORS:
        prob = np.stack([r[det] for r in recs])
        raw = prf((prob > 0.5).ravel(), gt.ravel())
        conf = confirm_offline(prob, 3, 3, True)
        cm = prf(conf.ravel(), gt.ravel())
        dl, miss = delays(conf, gt)
        out[det] = {"raw": raw, "confirmed": cm, "auroc": auroc(gt.ravel(), prob.ravel()),
                    "ece": ece(prob.ravel(), gt.ravel()), "delay_frames": dl, "missed_onsets": miss}
    vw = np.stack([r["vis_w"] for r in recs]).ravel()
    vs = np.stack([r["vis_s"] for r in recs]).ravel()
    occl = {}
    for name, m in (("palm camera sees the pad", vw), ("side camera only", ~vw & vs), ("occluded in both", ~vw & ~vs)):
        occl[name] = {det: prf((np.stack([r[det] for r in recs]).ravel() > 0.5)[m], gt.ravel()[m])["f1"]
                      for det in DETECTORS}
        occl[name]["share_of_contacts"] = float((gt.ravel() & m).sum() / max(gt.sum(), 1))
    return out, occl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3, help="per family and condition")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    res, t0, ep = {}, time.time(), 0
    for cond, (over, fams) in CONDITIONS.items():
        recs = []
        for fam in fams:
            for k in range(a.episodes):
                kw = dict(over)
                if kw.get("light_scale") == "holdout":
                    kw["light_scale"] = float(rng.choice([0.4, 1.8]))
                env = VisuoGraspEnv(EnvConfig(level="A", mode="M1", detector="ensemble", **kw))
                recs.append(rollout(env, sample_object(rng, fam), 9_000_000 + ep, rng))
                env.cams.close()
                ep += 1
        res[cond] = dict(zip(("metrics", "occlusion"), score(recs)))
        res[cond]["episodes"] = len(recs)
        m = res[cond]["metrics"]
        print(f"{cond:24s} " + "  ".join(f"{d} F1 {m[d]['raw']['f1']:.3f}/{m[d]['confirmed']['f1']:.3f}"
                                         for d in DETECTORS) + f"   ({time.time() - t0:.0f} s)", flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "e1_detectors.json").write_text(json.dumps(res, indent=2, default=float))

    lines = ["| condition | detector | precision | recall | F1 raw | F1 confirmed | false-contact rate | AUROC | ECE | delay (frames) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for cond, r in res.items():
        for det in DETECTORS:
            q = r["metrics"][det]
            lines.append(f"| {cond} | {det} | {q['raw']['precision']:.3f} | {q['raw']['recall']:.3f} | "
                         f"{q['raw']['f1']:.3f} | {q['confirmed']['f1']:.3f} | {q['raw']['false_contact_rate']:.3f} | "
                         f"{q['auroc']:.3f} | {q['ece']:.3f} | {q['delay_frames']:.2f} |")
    (ROOT / "results" / "e1_detectors.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    conds = list(res)
    x = np.arange(len(conds))
    colors = {"D0": "0.6", "D1": "tab:blue", "D2": "tab:orange", "ensemble": "tab:green"}
    for k, det in enumerate(DETECTORS):
        axes[0].bar(x + (k - 1.5) * 0.2, [res[c]["metrics"][det]["raw"]["f1"] for c in conds], 0.2, color=colors[det],
                    label=det)
    axes[0].axhline(0.95, color="k", ls=":", lw=1)
    axes[0].axhline(0.90, color="k", ls="--", lw=1)
    axes[0].set_xticks(x, conds, fontsize=8)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("F1 per fingertip-frame (raw, p > 0.5)")
    axes[0].set_title("E1: detectors by condition (dotted 0.95 / dashed 0.90 = brief targets)", fontsize=10)
    axes[0].legend(fontsize=8, ncol=4, loc="lower left")
    occ = res["train families"]["occlusion"]
    names = list(occ)
    x = np.arange(len(names))
    for k, det in enumerate(DETECTORS):
        axes[1].bar(x + (k - 1.5) * 0.2, [occ[n][det] for n in names], 0.2, color=colors[det], label=det)
    axes[1].set_xticks(x, [f"{n}\n({100 * occ[n]['share_of_contacts']:.0f}% of contacts)" for n in names], fontsize=8)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("by occlusion (training families)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "e1_detectors.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()

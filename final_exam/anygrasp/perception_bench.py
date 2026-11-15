"""Perception benchmark and scripted baseline (G0 checks), on the 100-episode test grid from HOME:

* scripted reach-and-grasp controller: ground-truth success per zone, object yaw and family (the reference baseline);
* localisation: tracker error at t = 0 and while hovering; narrow-axis (yaw) error for elongated objects (e > 0.2);
* contact detectors per zone (confirmed contact vs ground truth, every decision of every episode): D0, the Part-2
  D2 (``d2_old.pt``) and the retrained D2 (``d2.pt``), evaluated side by side on the same frames;
* side camera: wrist-mounted (ours) vs a world-fixed camera that sees the whole table (``fixed_wide``, with its own
  retrained detector ``d2_fixed.pt`` when available).
Writes results/perception_bench.json and .md and prints the G0 verdict.

    python -m anygrasp.perception_bench --workers 8
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ZONES = ("inner", "edge", "corner")


def _episode(args):
    import torch

    torch.set_num_threads(1)
    from .controller import ReachGraspController
    from .detectors import LearnedDetector
    from .env import AnyGraspEnv, EnvConfig
    from .localize import wrap_half_pi
    from .perception import Confirmation
    from .placement import episode_object

    ep, side_cam, main_det, extra, use_yaw = args
    env = AnyGraspEnv(EnvConfig(detector="D2", detector_path=main_det, features=True, side_cam_mode=side_cam,
                                stop_on_success=True, confirm="cv+force"))
    others = {name: (LearnedDetector(ROOT / p), Confirmation()) for name, p in extra}
    d0_conf = Confirmation()
    obs = env.reset(seed=ep["seed"], obj=episode_object(ep), xy=ep["xy"], yaw=ep["yaw"], start=ep["start"])
    for det, _ in others.values():
        det.reset()
    ctl = ReachGraspController(env, use_yaw=use_yaw)
    counts = defaultdict(lambda: np.zeros(4))                       # detector -> tp, fp, fn, tn
    hover_err, yaw_err = [], []
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(ctl(obs))
        done = term or trunc
        gt = info["gt_contact"]
        confs = {"D0": d0_conf.update(env.det_probs["D0"]), "D2 (run)": info["cv_confirmed"]}
        for name, (det, conf) in others.items():
            confs[name] = conf.update(det(*env.features))
        for name, c in confs.items():
            counts[name] += [np.sum(c & gt), np.sum(c & ~gt), np.sum(~c & gt), np.sum(~c & ~gt)]
        if ctl.phase == "hover" and env.tracker.pos is not None:
            hover_err.append(float(np.linalg.norm(env.tracker.pos[:2] - env.obj_pos()[:2])))
            if env.geo["e"] > 0.2:
                yaw_err.append(abs(float(np.degrees(wrap_half_pi(env.tracker.theta - env.geo["theta"])))))
    s = env.episode_summary()
    s.update(seed=ep["seed"], loc_xy_t0=env.loc_xy_t0, yaw_bin=ep["yaw_bin"], hover_err=float(np.median(hover_err)) if hover_err else None,
             yaw_err=float(np.median(yaw_err)) if yaw_err else None, e_true=round(env.geo["e"], 3),
             counts={k: v.tolist() for k, v in counts.items()}, side_cam=side_cam)
    env.cams.close()
    return s


def _f1(c):
    tp, fp, fn, tn = c
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "false_contact_rate": fp / max(fp + tn, 1)}


def _rate(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[r[key]].append(r["success"])
    return {k: float(np.mean(v)) for k, v in sorted(out.items(), key=lambda kv: str(kv[0]))}


def summarize(rows):
    det = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
    for r in rows:
        for name, c in r["counts"].items():
            det[name][r["zone"]] += c
            det[name]["all"] += c
    loc0 = [r["loc_xy_t0"] for r in rows if r["loc_xy_t0"] is not None]
    hov = [r["hover_err"] for r in rows if r["hover_err"] is not None]
    yaw = [r["yaw_err"] for r in rows if r["yaw_err"] is not None]
    pinch = {k: np.sum([r["pinch"][k] for r in rows], axis=0) for k in ("cv", "force", "cv+force")}
    fs = np.array([r["force_success"] for r in rows])
    gs = np.array([r["success"] for r in rows])
    return {"n": len(rows), "success": float(np.mean([r["success"] for r in rows])), "per_zone": _rate(rows, "zone"),
            "force_success": float(fs.mean()), "force_vs_gt": {"both": int((fs & gs).sum()), "gt_only": int((gs & ~fs).sum()),
                                                               "force_only": int((fs & ~gs).sum())},
            "pinch": {k: _f1(v) for k, v in pinch.items()},
            "per_yaw": _rate(rows, "yaw_bin"), "per_family": _rate(rows, "family"),
            "categories": {c: sum(r["category"] == c for r in rows) for c in sorted({r["category"] for r in rows})},
            "loc_err_t0_median": float(np.median(loc0)) if loc0 else None,
            "loc_err_hover_median": float(np.median(hov)) if hov else None,
            "yaw_err_median_deg": float(np.median(yaw)) if yaw else None,
            "detectors": {name: {z: _f1(c) for z, c in zs.items()} for name, zs in det.items()}}


def main(argv=None):
    from .placement import grid_episodes

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=100)
    a = ap.parse_args(argv)
    models = ROOT / "models"
    main_det = "models/d2.pt" if (models / "d2.pt").exists() else "models/d2_old.pt"
    extra = [(n, p) for n, p in (("D2 Part 2 (old)", "models/d2_old.pt"), ("D2 retrained", "models/d2.pt"))
             if (ROOT / p).exists()]
    eps = grid_episodes()[: a.episodes]
    configs = [("wrist", main_det, extra, True), ("wrist_noyaw", main_det, [], False)]
    if (models / "d2_fixed.pt").exists():
        configs.append(("fixed_wide", "models/d2_fixed.pt", [("D2 Part 2 (old)", "models/d2_old.pt")], True))
    results, t0 = {}, time.time()
    for name, det, ex, use_yaw in configs:
        side_cam = "wrist" if name.startswith("wrist") else name
        jobs = [(ep, side_cam, det, ex, use_yaw) for ep in eps]
        rows = []
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for k, row in enumerate(pool.imap_unordered(_episode, jobs)):
                rows.append(row)
                if (k + 1) % 10 == 0:
                    print(f"{name}: {k + 1}/{len(jobs)} episodes ({time.time() - t0:.0f} s)", flush=True)
        results[name] = {"summary": summarize(rows), "episodes": rows, "detector_run": det}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "perception_bench.json").write_text(json.dumps(results, indent=1))
    md = report(results)
    (ROOT / "results" / "perception_bench.md").write_text(md)
    print("\n" + md)


def report(results):
    s = results["wrist"]["summary"]
    z = s["per_zone"]
    det = s["detectors"]
    run = det.get("D2 (run)", {})
    lines = ["## G0: scripted controller and perception (100-episode test grid, HOME start)", "",
             f"Scripted reach-and-grasp: **{100 * s['success']:.0f}%** ground-truth success "
             f"(inner {100 * z.get('inner', 0):.0f}%, edge {100 * z.get('edge', 0):.0f}%, corner "
             f"{100 * z.get('corner', 0):.0f}%); per object yaw " +
             ", ".join(f"{k}°: {100 * v:.0f}%" for k, v in s["per_yaw"].items()) + ".",
             "Per family: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in s["per_family"].items()) + ".",
             "Outcomes: " + ", ".join(f"{k} {v}" for k, v in s["categories"].items()) + ".", "",
             "Grasp confirmation (thumb + at least one finger holding the object, every decision; against ground truth):",
             "", "| confirmed by | precision | recall | F1 |", "|---|---|---|---|"] + [
             f"| {name} | {s['pinch'][k]['precision']:.3f} | {s['pinch'][k]['recall']:.3f} | {s['pinch'][k]['f1']:.3f} |"
             for k, name in (("cv", "CV (D2 + confirmation)"), ("force", "fingertip force sensors"),
                             ("cv+force", "CV and force sensors"))] + [
             "", f"Force-confirmed success (force sensors feel the grasp and the wrist feels the weight for 3 s): "
                 f"{100 * s['force_success']:.0f}% against {100 * s['success']:.0f}% ground truth (both "
                 f"{s['force_vs_gt']['both']}, ground truth only {s['force_vs_gt']['gt_only']}, force only "
                 f"{s['force_vs_gt']['force_only']} episodes).", "",
             f"Localisation (x, y): median error {1000 * (s['loc_err_t0_median'] or 0):.1f} mm at t = 0, "
             f"{1000 * (s['loc_err_hover_median'] or 0):.1f} mm while hovering; narrow-axis error "
             f"{s['yaw_err_median_deg'] or float('nan'):.1f}° (elongated objects).", "",
             "| detector (confirmed contact) | inner F1 | edge F1 | corner F1 | all: precision | recall | F1 |",
             "|---|---|---|---|---|---|---|"]
    for name, zs in det.items():
        lines.append(f"| {name} | " + " | ".join(f"{zs[k]['f1']:.3f}" if k in zs else "-" for k in ZONES) +
                     f" | {zs['all']['precision']:.3f} | {zs['all']['recall']:.3f} | {zs['all']['f1']:.3f} |")
    if "wrist_noyaw" in results:
        el = lambda rows: [r for r in rows if r["family"] in ("box", "capsule", "ellipsoid") and r["yaw_bin"] in (45, 90)]
        a, b = el(results["wrist"]["episodes"]), el(results["wrist_noyaw"]["episodes"])
        nb = results["wrist_noyaw"]["summary"]
        lines += ["", f"Rotation (scripted controller without turning the wrist): {100 * nb['success']:.0f}% overall; "
                      f"elongated objects at 45 and 90 degrees {100 * np.mean([r['success'] for r in b]):.0f}% without "
                      f"yaw vs {100 * np.mean([r['success'] for r in a]):.0f}% with yaw ({len(a)} episodes)."]
    if "fixed_wide" in results:
        f = results["fixed_wide"]["summary"]
        fr = f["detectors"].get("D2 (run)", {})
        lines += ["", f"Fixed wide side camera (own retrained D2): scripted success {100 * f['success']:.0f}% "
                      f"(corner {100 * f['per_zone'].get('corner', 0):.0f}%), D2 F1 " +
                  ", ".join(f"{k} {fr[k]['f1']:.3f}" for k in ZONES if k in fr) + "."]
    checks = [("scripted success >= 40 %", s["success"] >= 0.40),
              ("corner within 15 points of inner", z.get("corner", 0) >= z.get("inner", 0) - 0.15),
              ("localisation (x, y) < 1 cm at t = 0", (s["loc_err_t0_median"] or 1) < 0.01),
              ("localisation (x, y) < 1 cm while hovering", (s["loc_err_hover_median"] or 1) < 0.01),
              ("narrow axis < 15 degrees", (s["yaw_err_median_deg"] or 90) < 15),
              ("detector F1 >= 0.85 in every zone", all(run.get(k, {"f1": 0})["f1"] >= 0.85 for k in ZONES)),
              ("force-sensor grasp confirmation F1 >= 0.85", s["pinch"]["force"]["f1"] >= 0.85),
              ("force-confirmed success agrees with ground truth in >= 90 % of episodes",
               (s["force_vs_gt"]["gt_only"] + s["force_vs_gt"]["force_only"]) <= 0.1 * s["n"])]
    lines += ["", "G0 checks:"] + [f"- {'PASS' if ok else 'FAIL'}: {name}" for name, ok in checks]
    lines.append(f"\nG0 verdict: {'PASS' if all(ok for _, ok in checks) else 'FAIL (send this output to Claude)'}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()

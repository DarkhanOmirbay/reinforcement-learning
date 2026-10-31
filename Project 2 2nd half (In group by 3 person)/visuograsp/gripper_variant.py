"""Variant: the brief's simplified tier, a Robotiq 2F-85 parallel-jaw gripper on the same 3-DoF wrist, with a camera
on the gripper, the same side camera, the same objects and the same D0 detector (two box pads instead of four
capsules). Scripted: close in 0.75 s, lift 15 cm from t = 2 s, hold. Success: >= 10 cm for 3 s with both pads in
contact (ground truth) and the same rule on CV-confirmed contact.

    python -m visuograsp.gripper_variant --episodes 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from .media import overlay, replay, text_bar, write_mp4
from .objects import TEST2_FAMILIES, TRAIN_FAMILIES, object_parts, sample_object
from .perception import (Cameras, Confirmation, DepthGapDetector, camera_intrinsics, ground_truth_contacts,
                         pad_geom_groups)
from .scene import GRIPPER_PADS, GRIPPER_PINCH_Z, compile_scene

ROOT = Path(__file__).resolve().parent.parent
MIN_MOUNT_Z = 0.175                 # the closed fingertips stay above the table


def project(model, data, cam, res, geoms_per_pad):
    f, cx, cy = camera_intrinsics(model, cam, res, res)
    c = data.cam(cam)
    out = []
    for geoms in geoms_per_pad:
        p = c.xmat.reshape(3, 3).T @ (data.geom_xpos[geoms].mean(axis=0) - c.xpos)
        out.append((cx + f * p[0] / -p[2], cy - f * p[1] / -p[2], -p[2]))
    return out


def episode(obj, rng, steps=160, record=False, res=128):
    _, _, hh = object_parts(obj)
    xy = rng.uniform(-0.02, 0.02, 2)
    scene_kw = dict(obj_xy=tuple(xy), obj_yaw=float(rng.uniform(0, np.pi)), cam_res=res, hand="robotiq",
                    wrist_start=(float(xy[0]), float(xy[1]), max(hh + GRIPPER_PINCH_Z, MIN_MOUNT_Z)))
    model = compile_scene(obj, **scene_kw)
    data = mujoco.MjData(model)
    cams, det, conf = Cameras(model, res), DepthGapDetector(), Confirmation(2, 3, 3)
    grip, awz = model.actuator("g_fingers_actuator").id, model.actuator("awz").id
    groups = pad_geom_groups(model, GRIPPER_PADS)
    for _ in range(150):
        mujoco.mj_step(model, data)
    rest_z = data.body("object").xpos[2]
    rec = {"obj": obj, "scene_kw": scene_kw, "qpos": [], "frames": [], "pads_px": [], "confirmed": [], "gt": [],
           "height": []}
    gt_run = cv_run = 0
    success = cv_success = False
    tp = fp = fn = 0
    for t in range(steps):
        data.ctrl[grip] = 255.0 * np.clip((t - 4) / 15, 0.0, 1.0)
        if t >= 40:
            data.ctrl[awz] = min(1.0, (t - 39) / 20) * 0.15
        for _ in range(25):
            mujoco.mj_step(model, data)
        frames = cams.capture(data, rng)
        gaps, _ = det.gaps(model, data, frames, pad_bodies=GRIPPER_PADS)
        c = conf.update(det.probabilities(gaps))
        gt = ground_truth_contacts(model, data, pad_bodies=GRIPPER_PADS)
        h = float(data.body("object").xpos[2] - rest_z)
        gt_run = gt_run + 1 if (h > 0.10 and gt.all()) else 0
        cv_run = cv_run + 1 if (h > 0.10 and c.all()) else 0
        success, cv_success = success or gt_run >= 60, cv_success or cv_run >= 60
        tp, fp, fn = tp + int((c & gt).sum()), fp + int((c & ~gt).sum()), fn + int((~c & gt).sum())
        if record:
            rec["qpos"].append(data.qpos.copy())
            rec["frames"].append({k: v[0].copy() for k, v in frames.items()})
            rec["pads_px"].append({cam: project(model, data, cam, res, groups) for cam in frames})
            rec["confirmed"].append(c.copy())
            rec["gt"].append(gt.copy())
            rec["height"].append(h)
    cams.close()
    rec.update(success=success, cv_success=cv_success, tp=tp, fp=fp, fn=fn)
    return rec


def video(rec, path, title):
    show = replay(rec, "show_cam", 640, 480)
    frames = []
    for t, big in enumerate(show):
        w = overlay(rec["frames"][t]["wrist_cam"], rec["pads_px"][t]["wrist_cam"], rec["confirmed"][t], rec["gt"][t])
        s = overlay(rec["frames"][t]["side_cam"], rec["pads_px"][t]["side_cam"], rec["confirmed"][t], rec["gt"][t])
        body = np.concatenate([big, np.concatenate([w[:240, :240], s[:240, :240]], axis=0)], axis=1)
        cv = "".join("X" if c else "." for c in rec["confirmed"][t])
        gt = "".join("X" if g else "." for g in rec["gt"][t])
        bar = text_bar(body.shape[1], [f"{title}   t = {t / 20:4.1f} s   object height {100 * rec['height'][t]:5.1f} cm",
                                       f"pads right/left   CV-confirmed [{cv}]   ground truth [{gt}]   right: gripper "
                                       f"camera (top), side camera (bottom)"])
        frames.append(np.concatenate([bar, body], axis=0))
    write_mp4(frames, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5, help="per family")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(77)
    res = {"episodes_per_family": a.episodes, "families": {}}
    tot = np.zeros(3)
    for fam in TRAIN_FAMILIES + TEST2_FAMILIES:
        rows = [episode(sample_object(rng, fam), rng) for _ in range(a.episodes)]
        res["families"][fam] = {"success": float(np.mean([r["success"] for r in rows])),
                                "cv_success": float(np.mean([r["cv_success"] for r in rows]))}
        tot += [sum(r["tp"] for r in rows), sum(r["fp"] for r in rows), sum(r["fn"] for r in rows)]
        print(f"{fam:10s} GT success {res['families'][fam]['success']:.2f}  CV {res['families'][fam]['cv_success']:.2f}",
              flush=True)
    tp, fp, fn = tot
    res["detector_confirmed"] = {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn)}
    for split, fams in (("train", TRAIN_FAMILIES), ("test2", TEST2_FAMILIES)):
        res[f"mean_{split}"] = {k: float(np.mean([res["families"][f][k] for f in fams])) for k in ("success", "cv_success")}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "gripper_variant.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "families"}, indent=1))

    # figure and videos
    show = ["sphere", "box", "cylinder", "torus", "mug", "bottle"]
    recs = [(f, episode(sample_object(np.random.default_rng(500 + k), f), np.random.default_rng(600 + k), record=True))
            for k, f in enumerate(show)]
    fig, axes = plt.subplots(2, len(show), figsize=(2.6 * len(show), 4.6))
    for k, (f, rec) in enumerate(recs):
        axes[0, k].imshow(replay({**rec, "qpos": [rec["qpos"][90]]}, "show_cam", 400, 300)[0])
        axes[0, k].set_title(f"{f}{' (test-2)' if f in TEST2_FAMILIES else ''}: "
                             f"{'lifted' if rec['success'] else 'failed'}", fontsize=8)
        axes[1, k].imshow(overlay(rec["frames"][90]["wrist_cam"], rec["pads_px"][90]["wrist_cam"], rec["confirmed"][90],
                                  rec["gt"][90]))
        axes[1, k].set_title("gripper camera + D0", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Variant: Robotiq 2F-85 parallel-jaw gripper with the same cameras, objects and D0 detector "
                 "(t = 4.5 s, object lifted)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "gripper_variant.png", dpi=130)
    plt.close(fig)
    (ROOT / "videos").mkdir(exist_ok=True)
    for f, rec in recs[:1] + recs[4:5]:
        video(rec, ROOT / "videos" / f"gripper_{f}.mp4", f"Robotiq 2F-85 variant, {f}")
        print("video", f, flush=True)


if __name__ == "__main__":
    main()

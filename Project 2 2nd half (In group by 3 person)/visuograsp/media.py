"""Figures and videos for the draft.

    python -m visuograsp.media --all

Episodes are recorded once (perception frames, contact signals, reward terms, qpos) and replayed in a fresh model
with an anti-aliased renderer for the showcase views (one renderer alive at a time: two renderers in one process
corrupt frames on macOS).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .env import EnvConfig, VisuoGraspEnv
from .objects import TEST2_FAMILIES, TRAIN_FAMILIES, sample_object
from .perception import camera_intrinsics, object_mask
from .scene import FINGERS, compile_scene
from .scripted import ScriptedGrasp

ROOT = Path(__file__).resolve().parent.parent
FIG, VID = ROOT / "figures", ROOT / "videos"
FINGER_COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728"]          # ff, mf, rf, th


# ----------------------------------------------------------------------------------------------- recording
def record(env, seed, obj, steps=200, policy=None):
    obs = env.reset(seed=seed, obj=obj)
    pol = policy or ScriptedGrasp(env)
    rec = {"obj": env.obj, "scene_kw": dict(env.scene_kw), "qpos": [], "frames": [], "pads_px": [], "gt": [],
           "prob": [], "confirmed": [], "height": [], "terms": [], "reward": []}
    for t in range(steps):
        obs, r, _, _, info = env.step(pol(t) if policy is None else pol(obs, t))
        rec["qpos"].append(env.data.qpos.copy())
        rec["frames"].append({k: (v[0].copy(), v[1].copy()) for k, v in env.frames.items()})
        rec["pads_px"].append({cam: project_pads(env, cam) for cam in env.frames})
        rec["gt"].append(info["gt_contact"].copy())
        rec["prob"].append(info["cv_prob"].copy())
        rec["confirmed"].append(info["cv_confirmed"].copy())
        rec["height"].append(info["height"])
        rec["terms"].append(dict(info["reward_terms"]))
        rec["reward"].append(r)
    rec["success"], rec["cv_success"] = bool(info["success"]), bool(info["cv_success"])
    return rec


def project_pads(env, cam):
    """Pixel coordinates (u, v) and depth of each fingertip pad centre in a camera image."""
    m, d = env.model, env.data
    res = env.cfg.cam_res
    f, cx, cy = camera_intrinsics(m, cam, res, res)
    c = d.cam(cam)
    out = []
    for body in ("h_ff_tip", "h_mf_tip", "h_rf_tip", "h_th_tip"):
        b = m.body(body).id
        g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g])
        p = c.xmat.reshape(3, 3).T @ (d.geom_xpos[g] - c.xpos)
        z = -p[2]
        out.append((cx + f * p[0] / z, cy - f * p[1] / z, z))
    return out


def replay(rec, cam="show_cam", width=640, height=480, every=1):
    """High-quality frames of a recorded episode from any scene camera (anti-aliased)."""
    model = compile_scene(rec["obj"], **rec["scene_kw"])
    model.vis.quality.offsamples = 8
    data = mujoco.MjData(model)
    r = mujoco.Renderer(model, height, width)
    frames = []
    for q in rec["qpos"][::every]:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        r.update_scene(data, camera=cam)
        frames.append(r.render().copy())
    r.close()
    return frames


def close_env_cams(env):
    if env.cams is not None:
        env.cams.close()
        env.cams = None


# ----------------------------------------------------------------------------------------------- drawing helpers
def overlay(rgb, pads, confirmed, gt, scale=2):
    """Upscaled camera image with each pad marked: filled = CV-confirmed, ring colour = finger, white dot = GT contact."""
    img = Image.fromarray(np.kron(rgb, np.ones((scale, scale, 1), np.uint8)))
    dr = ImageDraw.Draw(img)
    for i, (u, v, z) in enumerate(pads):
        if z <= 0:
            continue
        u, v = u * scale, v * scale
        rad = 7
        dr.ellipse([u - rad, v - rad, u + rad, v + rad], outline=FINGER_COLORS[i], width=3,
                   fill=FINGER_COLORS[i] if confirmed[i] else None)
        if gt[i]:
            dr.ellipse([u - 2, v - 2, u + 2, v + 2], fill="white")
    return np.asarray(img)


def write_mp4(frames, path, fps=20):
    h, w, _ = frames[0].shape
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def text_bar(width, lines, height=44):
    img = Image.new("RGB", (width, height), (24, 24, 28))
    dr = ImageDraw.Draw(img)
    for k, line in enumerate(lines):
        dr.text((8, 4 + 18 * k), line, fill=(235, 235, 235))
    return np.asarray(img)


# ----------------------------------------------------------------------------------------------- videos
def episode_video(rec, path, title):
    show = replay(rec, "show_cam", 640, 480)
    frames = []
    for t, big in enumerate(show):
        w = overlay(rec["frames"][t]["wrist_cam"][0], rec["pads_px"][t]["wrist_cam"], rec["confirmed"][t], rec["gt"][t])
        s = overlay(rec["frames"][t]["side_cam"][0], rec["pads_px"][t]["side_cam"], rec["confirmed"][t], rec["gt"][t],
                    scale=2)
        right = np.concatenate([w[:240, :240], s[:240, :240]], axis=0)
        body = np.concatenate([big, right], axis=1)
        cv = "".join("X" if c else "." for c in rec["confirmed"][t])
        gt = "".join("X" if g else "." for g in rec["gt"][t])
        bar = text_bar(body.shape[1], [f"{title}   t = {t / 20:4.1f} s   object height {100 * rec['height'][t]:5.1f} cm",
                                       f"contact ff mf rf th   CV-confirmed [{cv}]   ground truth [{gt}]   "
                                       f"right: palm camera (top), side camera (bottom); filled = CV-confirmed"])
        frames.append(np.concatenate([bar, body], axis=0))
    write_mp4(frames, path)


# ----------------------------------------------------------------------------------------------- figures
def variants_figure(recs, path, t_show=120):
    n = len(recs)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, rec) in zip(axes.ravel(), recs):
        img = replay({**rec, "qpos": [rec["qpos"][t_show]]}, "show_cam", 480, 360)[0]
        ax.imshow(img)
        tag = "lifted" if rec["success"] else "failed"
        ax.set_title(f"{name}  ({tag}, {100 * rec['height'][t_show]:.0f} cm)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pipeline_figure(rec, t, path):
    fr = rec["frames"][t]
    rgb_w, depth_w = fr["wrist_cam"]
    rgb_s, depth_s = fr["side_cam"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    panels = [(rgb_w, "palm camera RGB"), (np.where(depth_w > 0, depth_w, np.nan), "palm camera depth (m)"),
              (object_mask(rgb_w), "object mask (colour threshold)"),
              (overlay(rgb_w, rec["pads_px"][t]["wrist_cam"], rec["confirmed"][t], rec["gt"][t]), "D0 contact, palm view"),
              (rgb_s, "side camera RGB"), (np.where(depth_s > 0, depth_s, np.nan), "side camera depth (m)"),
              (object_mask(rgb_s), "object mask (colour threshold)"),
              (overlay(rgb_s, rec["pads_px"][t]["side_cam"], rec["confirmed"][t], rec["gt"][t]), "D0 contact, side view")]
    for ax, (img, title) in zip(axes.ravel(), panels):
        im = ax.imshow(img, cmap="viridis" if img.ndim == 2 and img.dtype != bool else "gray")
        if "depth" in title:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    cv = ", ".join(f for f, c in zip(FINGERS, rec["confirmed"][t]) if c) or "none"
    gt = ", ".join(f for f, g in zip(FINGERS, rec["gt"][t]) if g) or "none"
    fig.suptitle(f"{rec['obj']['family']} at t = {t / 20:.1f} s: CV-confirmed {cv}; ground truth {gt}  "
                 f"(ring = finger: ff blue, mf green, rf purple, th red; filled = confirmed; white dot = GT contact)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def timeline_figure(rec, path):
    t = np.arange(len(rec["height"])) / 20
    prob, conf, gt = np.array(rec["prob"]), np.array(rec["confirmed"]), np.array(rec["gt"])
    fig, axes = plt.subplots(6, 1, figsize=(10, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1, 1.2, 1.6]})
    for i in range(4):
        ax = axes[i]
        ax.fill_between(t, 0, 1, where=gt[:, i], color="0.85", step="post", label="ground-truth contact (> 0.2 N)")
        ax.plot(t, prob[:, i], color=FINGER_COLORS[i], lw=1.2, label="D0 probability")
        ax.plot(t, 0.5 * conf[:, i] + 0.02, color="k", lw=1.0, ls="--", drawstyle="steps-post",
                label="confirmed (K = 3, hysteresis)")
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel(FINGERS[i], rotation=0, labelpad=14)
        if i == 0:
            ax.legend(loc="upper left", fontsize=7, ncol=3)
    axes[4].plot(t, 100 * np.array(rec["height"]), color="k")
    axes[4].axhline(10, color="0.5", ls=":", lw=1)
    axes[4].set_ylabel("height\n(cm)")
    terms = {k: np.array([d.get(k, 0.0) for d in rec["terms"]]) for k in rec["terms"][0]}
    for k, v in terms.items():
        if np.abs(v).max() > 1e-6:
            axes[5].plot(t, v, lw=1.2, label=k)
    axes[5].set_ylabel("reward\nterms")
    axes[5].legend(fontsize=7, ncol=4, loc="upper left")
    axes[5].set_xlabel("time (s); lift starts at 4 s")
    fig.suptitle(f"Scripted claw grasp on a {rec['obj']['family']}: detector, confirmation, height and reward "
                 f"(GT success {rec['success']}, CV success {rec['cv_success']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def learning_curves_figure(run_dirs, path, window=10):
    import csv
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for (label, run), color in zip(run_dirs, ["tab:gray", "tab:blue", "tab:orange", "tab:green"]):
        rows = list(csv.DictReader(open(run / "episodes.csv")))
        if not rows:
            continue
        step = np.array([float(r["step"]) for r in rows])
        for ax, key in zip(axes, ("return", "success")):
            y = np.array([float(r[key]) for r in rows])
            ma = np.array([y[max(0, i - window + 1): i + 1].mean() for i in range(len(y))])   # trailing mean
            ax.plot(step, ma, color=color, label=f"{label}, training episodes ({window}-episode mean)")
        ev = list(csv.DictReader(open(run / "eval.csv")))
        if ev:
            axes[1].plot([float(r["step"]) for r in ev], [float(r["success"]) for r in ev], "o--", color=color, ms=6,
                         label=f"{label}, deterministic evaluation (10 episodes)")
    axes[0].set_ylabel("episode return")
    axes[1].set_ylabel("ground-truth success")
    axes[1].set_ylim(-0.02, 1.02)
    for ax in axes:
        ax.set_xlabel("environment steps")
        ax.legend(fontsize=7)
    fig.suptitle("Pilot: SAC, level A, 2-D synergy actions, curriculum stage 1 (sphere, box, cylinder, ellipsoid, "
                 "5-8 cm), 1 seed", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def policy_videos(run_dir, cases, seed=0):
    """Videos of a trained policy (best checkpoint) on chosen objects: [(name, family, object_set), ...]."""
    import torch

    from .agents import make_agent
    ck = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False)
    made = []
    for k, (name, fam) in enumerate(cases):
        env = VisuoGraspEnv(EnvConfig(**ck["config"]["env"]))
        obs = env.reset(seed=0)
        agent = make_agent(ck["algo"], obs.shape[0], env.n_act, ck["config"]["agent"])
        agent.load_state(ck["state"])
        obj = sample_object(np.random.default_rng(4000 + k), fam)
        rec = record(env, 4100 + k, obj, steps=200, policy=lambda o, t: agent.act(o, explore=False))
        close_env_cams(env)
        title = f"SAC policy ({ck['config']['name']}, seed {Path(run_dir).name[4:]}), {name}"
        path = VID / f"policy_{ck['config']['name']}_{name}.mp4"
        episode_video(rec, path, title + f" | GT success {rec['success']}, CV success {rec['cv_success']}")
        made.append((path.name, rec["success"], rec["cv_success"]))
        print("video", path.name, "GT success", rec["success"], "CV success", rec["cv_success"], flush=True)
    return made


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None, help="run directory: make videos of this trained policy only")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--videos", type=int, default=6)
    ap.add_argument("--pilot", action="store_true", help="only the pilot learning-curve figure")
    a = ap.parse_args(argv)
    FIG.mkdir(exist_ok=True)
    VID.mkdir(exist_ok=True)
    runs = [(f"{m} ({'privileged' if m == 'M0' else 'CV-confirmed'} contact)", ROOT / "pilots" / f"draft_sac_synergy2_A_{m}")
            for m in ("M0", "M1")]
    learning_curves_figure([r for r in runs if (r[1] / "episodes.csv").exists()], FIG / "pilot_learning_curves.png")
    if a.policy:
        policy_videos(a.policy, [("sphere", "sphere"), ("box", "box"), ("cylinder", "cylinder"),
                                 ("mug_test2", "mug"), ("tennis_ball_ycb", "ycb:056_tennis_ball"),
                                 ("ring", "torus")])
        return
    if a.pilot:
        return
    env = VisuoGraspEnv(EnvConfig(level="A", mode="M1"))
    rng = np.random.default_rng(2026)
    recs = []
    for k, fam in enumerate(TRAIN_FAMILIES + TEST2_FAMILIES):
        obj = sample_object(rng, fam)
        rec = record(env, 3000 + k, obj, steps=200)
        recs.append((fam + (" (test-2)" if fam in TEST2_FAMILIES else ""), rec))
        print(f"recorded {fam:10s} GT success {rec['success']}  CV success {rec['cv_success']}", flush=True)
    close_env_cams(env)
    variants_figure(recs, FIG / "variants_grasp_mosaic.png")
    by = dict(recs)
    pipeline_figure(by["sphere"], 34, FIG / "perception_pipeline.png")
    timeline_figure(by["sphere"], FIG / "episode_timeline_sphere.png")
    timeline_figure(by["cylinder"], FIG / "episode_timeline_cylinder.png")
    made = []
    for name, rec in recs[: a.videos] + [r for r in recs if "test-2" in r[0]][:3]:
        fname = VID / f"scripted_{name.split()[0]}.mp4"
        episode_video(rec, fname, f"Scripted claw grasp, {name}, level A, mode M1")
        made.append(fname.name)
        print("video", fname.name, flush=True)
    (FIG / "media_manifest.json").write_text(json.dumps(
        {"episodes": {n: {"success": r["success"], "cv_success": r["cv_success"],
                          "max_height_cm": round(100 * max(r["height"]), 1)} for n, r in recs},
         "videos": made}, indent=2))


if __name__ == "__main__":
    main()

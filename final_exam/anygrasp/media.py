"""Videos and figures.

    python -m anygrasp.media --figures            # system figure (scene + overhead / palm / side camera, tracker)
    python -m anygrasp.media --videos             # policy videos from the trained run

Videos (videos/): the main policy in each zone (corners and edges first), rotated elongated objects, Part-2-style
centre-only training vs ours on the same corner episode (side by side), unseen test-2 and YCB objects, and the
residual policy. Episodes are recorded once (qpos, perception frames, contacts) and replayed in a fresh model with an
anti-aliased renderer for the showcase views (one renderer alive at a time: two corrupt frames on macOS).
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

from .env import AnyGraspEnv, EnvConfig
from .perception import camera_intrinsics, object_mask
from .placement import HOME_START, episode_object, grid_episodes
from .scene import TIP_BODIES, TOP_CAM_POS, compile_scene

ROOT = Path(__file__).resolve().parent.parent
FIG, VID = ROOT / "figures", ROOT / "videos"
FINGER_COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728"]          # ff, mf, rf, th


# ----------------------------------------------------------------------------------------------- recording
def project_pads(env, cam):
    m, d = env.model, env.data
    res = env.cfg.cam_res
    f, cx, cy = camera_intrinsics(m, cam, res, res)
    c = d.cam(cam)
    out = []
    for body in TIP_BODIES:
        b = m.body(body).id
        g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g])
        p = c.xmat.reshape(3, 3).T @ (d.geom_xpos[g] - c.xpos)
        z = -p[2]
        out.append((cx + f * p[0] / z, cy - f * p[1] / z, z))
    return out


def record(env, ep, policy, max_steps=None):
    """Run one episode spec with a train.Policy and keep everything needed for videos and figures."""
    obs = env.reset(seed=ep["seed"], obj=episode_object(ep), xy=ep["xy"], yaw=ep["yaw"], start=ep["start"])
    policy.begin(env)
    rec = {"obj": env.obj, "scene_kw": dict(env.scene_kw), "qpos": [], "frames": [], "pads_px": [], "gt": [],
           "confirmed": [], "height": [], "phase": [], "est": [], "top": None, "touch": [], "load": [], "held": [],
           "grasp": []}
    rec["top"] = env.frames.get("top_cam")
    done, t = False, 0
    while not done and (max_steps is None or t < max_steps):
        obs, r, term, trunc, info = env.step(policy(obs))
        done = term or trunc
        t += 1
        rec["qpos"].append(env.data.qpos.copy())
        rec["frames"].append({k: env.frames[k][0].copy() for k in ("wrist_cam", "side_cam")})
        rec["pads_px"].append({cam: project_pads(env, cam) for cam in ("wrist_cam", "side_cam")})
        rec["gt"].append(info["gt_contact"].copy())
        rec["confirmed"].append(info["cv_confirmed"].copy())
        rec["height"].append(info["height"])
        ctl = getattr(policy, "ctl", None) or getattr(getattr(policy, "res", None), "base", None)
        rec["phase"].append(ctl.phase if ctl is not None else "")
        rec["est"].append(None if env.tracker.pos is None else env.tracker.pos.copy())
        rec["touch"].append(info["touch"].copy())
        rec["load"].append(info["load_gain"])
        rec["held"].append(info["held_confirmed"])
        rec["grasp"].append(info["force_grasp"])
    rec.update(success=bool(env.ever_success), cv_success=bool(env.ever_cv_success), zone=env.zone,
               category=env.failure_category(), family=env.obj["family"])
    return rec


def replay(rec, cam="show_wide", width=640, height=480, every=1):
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


# ----------------------------------------------------------------------------------------------- drawing
def overlay(rgb, pads, confirmed, gt, scale=2):
    img = Image.fromarray(np.kron(rgb, np.ones((scale, scale, 1), np.uint8)))
    dr = ImageDraw.Draw(img)
    for i, (u, v, z) in enumerate(pads):
        if z <= 0:
            continue
        u, v, rad = u * scale, v * scale, 3 * scale
        dr.ellipse([u - rad, v - rad, u + rad, v + rad], outline=FINGER_COLORS[i], width=2,
                   fill=FINGER_COLORS[i] if confirmed[i] else None)
        if gt[i]:
            dr.ellipse([u - 2, v - 2, u + 2, v + 2], fill="white")
    return np.asarray(img)


def text_bar(width, lines, height=44):
    img = Image.new("RGB", (width, height), (24, 24, 28))
    dr = ImageDraw.Draw(img)
    for k, line in enumerate(lines):
        dr.text((8, 4 + 18 * k), line, fill=(235, 235, 235))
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


def _fit(img, w, h):
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


def episode_frames(rec, title):
    wide = replay(rec, "show_wide", 640, 480)
    follow = replay(rec, "follow_cam", 320, 240)
    out = []
    for t, big in enumerate(wide):
        palm = _fit(overlay(rec["frames"][t]["wrist_cam"], rec["pads_px"][t]["wrist_cam"], rec["confirmed"][t],
                            rec["gt"][t]), 160, 160)
        side = _fit(overlay(rec["frames"][t]["side_cam"], rec["pads_px"][t]["side_cam"], rec["confirmed"][t],
                            rec["gt"][t]), 160, 160)
        info = text_bar(320, [f"phase: {rec['phase'][t]}" if rec["phase"][t] else "learned policy",
                              "palm camera | wrist side camera"], 80)
        right = np.concatenate([follow[t], np.concatenate([palm, side], axis=1), info], axis=0)
        body = np.concatenate([big, right], axis=1)
        cv = "".join("X" if c else "." for c in rec["confirmed"][t])
        gt = "".join("X" if g else "." for g in rec["gt"][t])
        f = rec["touch"][t]
        force = (f"force sensors: fingertips ff {f[0]:4.1f} mf {f[1]:4.1f} rf {f[2]:4.1f} th {f[3]:4.1f} N | wrist load "
                 f"{rec['load'][t]:+5.2f} N | grasp {'CONFIRMED' if rec['grasp'][t] else '-'} | held (weight felt) "
                 f"{'CONFIRMED' if rec['held'][t] else '-'}")
        bar = text_bar(body.shape[1], [f"{title}   t = {t / 20:4.1f} s   object height {100 * rec['height'][t]:5.1f} cm",
                                       f"contact ff mf rf th: CV-confirmed [{cv}]  ground truth [{gt}]   "
                                       f"(filled circle = CV-confirmed, white dot = ground truth)", force], height=62)
        out.append(np.concatenate([bar, body], axis=0))
    return out


def episode_video(rec, path, title):
    write_mp4(episode_frames(rec, title), path)


def side_by_side_video(rec_a, rec_b, path, title_a, title_b, title):
    a, b = replay(rec_a, "show_wide", 480, 360), replay(rec_b, "show_wide", 480, 360)
    n = max(len(a), len(b))
    a += [a[-1]] * (n - len(a))
    b += [b[-1]] * (n - len(b))
    frames = []
    for t in range(n):
        ta = text_bar(480, [title_a, f"t = {t / 20:4.1f} s"], 40)
        tb = text_bar(480, [title_b, f"t = {t / 20:4.1f} s"], 40)
        body = np.concatenate([np.concatenate([ta, a[t]], 0), np.concatenate([tb, b[t]], 0)], axis=1)
        frames.append(np.concatenate([text_bar(960, [title], 24), body], axis=0))
    write_mp4(frames, path)


# ----------------------------------------------------------------------------------------------- figures
def system_figure(path, seed=7):
    """The new system: whole-table view with the hand at HOME and an object in a corner, plus what the three
    perception cameras see and the tracker's estimate (position and narrow axis) on the overhead image."""
    from .objects import sample_object
    from .train import Policy

    env = AnyGraspEnv(EnvConfig(detector="D0", sensor_noise=False, randomize=False))
    obj = sample_object(np.random.default_rng(seed), "box")
    obj["aspect"], obj["size"] = [0.55, 0.9], 0.07                       # clearly elongated: the axis is drawn
    ep = {"seed": seed, "family": "box", "xy": (0.33, 0.30), "yaw": 0.6, "start": HOME_START}
    obs = env.reset(seed=seed, obj=obj, xy=ep["xy"], yaw=ep["yaw"], start=HOME_START)
    top_rgb = env.frames["top_cam"][0].copy()
    est, theta, e = env.tracker.pos.copy(), env.tracker.theta, env.tracker.e
    pol = Policy("scripted")
    pol.begin(env)
    snaps = {}
    for t in range(120):
        obs, r, term, trunc, info = env.step(pol(obs))
        if pol.ctl.phase == "close" and "close" not in snaps:
            snaps["close"] = ({k: env.frames[k][0].copy() for k in ("wrist_cam", "side_cam")},
                              {c: project_pads(env, c) for c in ("wrist_cam", "side_cam")}, info["cv_confirmed"].copy(),
                              info["gt_contact"].copy(), env.data.qpos.copy())
    env.cams.close()
    rec0 = {"obj": env.obj, "scene_kw": dict(env.scene_kw), "qpos": [snaps["close"][4]]}
    wide = replay(rec0, "show_wide", 800, 600)[0]
    model = compile_scene(env.obj, **env.scene_kw)
    f, cx, cy = camera_intrinsics(model, "top_cam", 128, 128)
    h = TOP_CAM_POS[2]
    to_px = lambda p: (cx + f * p[0] / (h - p[2]), cy - f * p[1] / (h - p[2]))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.4), gridspec_kw={"width_ratios": [1.45, 1, 1, 1]})
    ax[0].imshow(wide)
    ax[0].set_title("table (90 x 90 cm), hand on the 4-DoF wrist, box near a corner", fontsize=9)
    ax[1].imshow(top_rgb)
    m = object_mask(top_rgb)
    ax[1].contour(m, levels=[0.5], colors="white", linewidths=0.8)
    u, v = to_px(est)
    ax[1].plot(u, v, "w+", ms=10, mew=2)
    if e > 0:
        d = 12 * np.array([np.cos(theta), -np.sin(theta)])
        ax[1].plot([u - d[0], u + d[0]], [v - d[1], v + d[1]], "c-", lw=2)
    ax[1].set_title("overhead camera (t = 0): mask, estimate,\nnarrow axis (cyan) = closing direction", fontsize=9)
    frames, pads, conf, gt, _ = snaps["close"]
    ax[2].imshow(overlay(frames["wrist_cam"], pads["wrist_cam"], conf, gt))
    ax[2].set_title("palm camera at the grasp", fontsize=9)
    ax[3].imshow(overlay(frames["side_cam"], pads["side_cam"], conf, gt))
    ax[3].set_title("wrist-mounted side camera at the grasp\n(ring = fingertip pad, filled = CV-confirmed)", fontsize=9)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- policy videos
def load_policy(run_dir):
    import torch

    from .agents import make_agent
    from .train import Policy

    ck = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False)
    obs_dim, act_dim, priv_dim = ck["state"]["dims"]
    agent = make_agent(obs_dim, act_dim, priv_dim, ck["config"]["agent"], buffer_size=10)
    agent.load_state(ck["state"])
    kind = "residual" if ck["algo"] == "sac_residual" else "sac"
    return ck["config"], Policy(kind, agent, ck["config"].get("residual_beta", 0.5))


def best_seed(name, runs="runs"):
    best, out = -1.0, None
    for f in sorted((ROOT / runs / name).glob("seed*/final.json")):
        s = json.loads(f.read_text())["summary"]["success"]
        if s > best:
            best, out = s, f.parent
    return out


def pick(rows, eps, want, n=1, success=True):
    """Grid episodes satisfying ``want`` (by the run's own test results), successes first."""
    by_seed = {r["seed"]: r for r in rows}
    cand = [ep for ep in eps if want(ep) and ep["seed"] in by_seed]
    cand.sort(key=lambda ep: (by_seed[ep["seed"]]["success"] != success, ep["seed"]))
    return cand[:n]


def policy_videos(runs="runs", smoke=False):
    from .objects import TEST2_FAMILIES
    from .placement import SEED_EVAL, random_episodes
    from .ycb import TEST3_FAMILIES, available

    VID.mkdir(exist_ok=True)
    made, eps = [], grid_episodes()
    main_dir = best_seed("main", runs)
    if main_dir is None:
        print("no finished 'main' run yet: run the training cell first")
        return made
    cfg, pol = load_policy(main_dir)
    rows = json.loads((main_dir / "final.json").read_text())["episodes"]
    env = AnyGraspEnv(EnvConfig(**cfg["env"]))
    plan = [("corner", lambda ep: ep["zone"] == "corner", 2), ("edge", lambda ep: ep["zone"] == "edge", 1),
            ("inner", lambda ep: ep["zone"] == "inner", 1),
            ("rotated", lambda ep: ep["family"] in ("box", "capsule", "ellipsoid") and ep["yaw_bin"] in (45, 135), 2)]
    if smoke:
        plan = plan[:1]
    for tag, want, n in plan:
        for k, ep in enumerate(pick(rows, eps, want, 1 if smoke else n)):
            rec = record(env, ep, pol, max_steps=40 if smoke else None)
            path = VID / f"main_{tag}_{k}_{ep['family']}.mp4"
            episode_video(rec, path, f"AnyGrasp SAC (full RL, {main_dir.parent.name} {main_dir.name}): {ep['family']} "
                                     f"at ({ep['xy'][0]:+.2f}, {ep['xy'][1]:+.2f}) m, yaw {ep['yaw_bin']}°, "
                                     f"{'success' if rec['success'] else rec['category']}")
            made.append(path.name)
            print("video", path.name, flush=True)
    if smoke:
        env.cams.close()
        return made
    ood = random_episodes(4, TEST2_FAMILIES[:4], SEED_EVAL + 200_000, "test2")
    if available():
        ood += random_episodes(3, TEST3_FAMILIES[::4], SEED_EVAL + 300_000, "test3")
    for ep in ood:
        rec = record(env, ep, pol)
        path = VID / f"main_unseen_{ep['family'].replace('ycb:', 'ycb_')}.mp4"
        episode_video(rec, path, f"AnyGrasp SAC on an unseen object: {ep['family']} ({ep['zone']}), "
                                 f"{'success' if rec['success'] else rec['category']}")
        made.append(path.name)
        print("video", path.name, flush=True)
    env.cams.close()
    corner = pick(rows, eps, lambda ep: ep["zone"] == "corner", 1)
    centre_dir = best_seed("center_only", runs)
    if centre_dir is not None and corner:
        ep = corner[0]
        cfg_c, pol_c = load_policy(centre_dir)
        env_c = AnyGraspEnv(EnvConfig(**cfg_c["env"]))
        rec_c = record(env_c, ep, pol_c)
        env_c.cams.close()
        env = AnyGraspEnv(EnvConfig(**cfg["env"]))
        rec_m = record(env, ep, pol)
        env.cams.close()
        path = VID / "old_vs_new_corner.mp4"
        side_by_side_video(rec_c, rec_m, path, f"trained on centred objects (Part 2 setting): "
                                               f"{'success' if rec_c['success'] else rec_c['category']}",
                           f"trained anywhere (ours): {'success' if rec_m['success'] else rec_m['category']}",
                           f"Same corner episode: {ep['family']} at ({ep['xy'][0]:+.2f}, {ep['xy'][1]:+.2f}) m")
        made.append(path.name)
        print("video", path.name, flush=True)
    fin_dir = best_seed("residual_force", runs)
    if fin_dir is not None:                    # the final DRL agent: grasp confirmed by the force sensors
        cfg_f, pol_f = load_policy(fin_dir)
        rows_f = json.loads((fin_dir / "final.json").read_text())["episodes"]
        env = AnyGraspEnv(EnvConfig(**cfg_f["env"]))
        for tag, n in (("corner", 2), ("edge", 1), ("inner", 1)):
            for k, ep in enumerate(pick(rows_f, eps, lambda ep, z=tag: ep["zone"] == z, n)):
                rec = record(env, ep, pol_f)
                path = VID / f"final_{tag}_{k}_{ep['family']}.mp4"
                episode_video(rec, path, f"Final agent (residual SAC, force-confirmed grasp): {ep['family']} at "
                                         f"({ep['xy'][0]:+.2f}, {ep['xy'][1]:+.2f}) m ({tag}), "
                                         f"{'success' if rec['success'] else rec['category']}")
                made.append(path.name)
                print("video", path.name, flush=True)
        env.cams.close()
    res_dir = best_seed("residual", runs)
    if res_dir is not None:
        cfg_r, pol_r = load_policy(res_dir)
        rows_r = json.loads((res_dir / "final.json").read_text())["episodes"]
        env = AnyGraspEnv(EnvConfig(**cfg_r["env"]))
        for ep in pick(rows_r, eps, lambda ep: ep["zone"] == "corner", 1):
            rec = record(env, ep, pol_r)
            path = VID / f"residual_corner_{ep['family']}.mp4"
            episode_video(rec, path, f"Residual SAC on the scripted controller: {ep['family']} in a corner, "
                                     f"{'success' if rec['success'] else rec['category']}")
            made.append(path.name)
            print("video", path.name, flush=True)
        env.cams.close()
    (VID / "manifest.json").write_text(json.dumps(made, indent=1))
    return made


def scripted_video(seed=3):
    """The scripted controller in a corner (works before any training)."""
    from .train import Policy

    VID.mkdir(exist_ok=True)
    env = AnyGraspEnv(EnvConfig())
    ep = next(e for e in grid_episodes() if e["zone"] == "corner" and e["family"] == "cylinder")
    rec = record(env, ep, Policy("scripted"))
    env.cams.close()
    path = VID / "scripted_corner_cylinder.mp4"
    episode_video(rec, path, f"Scripted reach-and-grasp controller (vision only), cylinder in a corner: "
                             f"{'success' if rec['success'] else rec['category']}")
    print("video", path.name, flush=True)


def force_timeline_figure(rec, weight, path, title):
    """Height, fingertip forces and wrist load through one grasp, with the vision and force confirmations."""
    n = len(rec["height"])
    t = np.arange(n) / 20
    touch = np.array(rec["touch"])
    conf = np.array(rec["confirmed"])
    cv_pinch = conf[:, 3] & conf[:, :3].any(axis=1)
    grasp, held = np.array(rec["grasp"]), np.array(rec["held"])
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.3, 1.1]})
    ax[0].plot(t, 100 * np.array(rec["height"]), color="k")
    ax[0].axhline(10, color="0.5", ls=":", lw=1)
    ax[0].set_ylabel("object height\n(cm)")
    phases = rec["phase"]
    for k in range(1, n):
        if phases[k] != phases[k - 1] and phases[k] in ("hover", "close", "lift", "hold"):
            for a in ax:
                a.axvline(t[k], color="0.75", lw=0.8)
            ax[0].text(t[k] + 0.05, ax[0].get_ylim()[1] * 0.85, phases[k], fontsize=8, color="0.35")
    for i, name in enumerate(("ff", "mf", "rf", "th")):
        ax[1].plot(t, touch[:, i], color=FINGER_COLORS[i], lw=1.2, label=f"{name} fingertip")
    ax[1].axhline(0.3, color="0.4", ls="--", lw=0.8, label="0.3 N threshold")
    ax[1].fill_between(t, 0, 1, where=grasp, transform=ax[1].get_xaxis_transform(), color="tab:green", alpha=0.12,
                       label="grasp confirmed by force", step="post")
    ax[1].fill_between(t, 0.93, 1.0, where=cv_pinch, transform=ax[1].get_xaxis_transform(), color="tab:blue",
                       alpha=0.5, label="thumb + finger confirmed by vision", step="post")
    ax[1].set_ylabel("fingertip force\n(N)")
    ax[1].legend(fontsize=7, ncol=3, loc="upper left")
    ax[2].plot(t, rec["load"], color="tab:purple", lw=1.2, label="wrist load above the free hand's weight")
    ax[2].axhline(weight, color="k", ls="--", lw=0.9, label=f"object's true weight ({weight:.2f} N)")
    ax[2].fill_between(t, 0, 1, where=held, transform=ax[2].get_xaxis_transform(), color="tab:orange", alpha=0.15,
                       label="hold confirmed (force grasp + weight felt)", step="post")
    ax[2].set_ylabel("wrist load\n(N)")
    ax[2].set_xlabel("time (s)")
    ax[2].legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def filmstrip_figure(rec, path, title):
    """Five moments of an episode from the camera that follows the hand."""
    frames = replay(rec, "follow_cam", 320, 240)
    phases = rec["phase"]
    first = lambda p, extra=0: min(len(frames) - 1, next((k for k, q in enumerate(phases) if q == p), 0) + extra)
    picks = [(0, "start (hand at the table centre)"), (first("hover"), "above the object (found by the overhead camera)"),
             (first("close", 12), "closing; grasp confirmed by force"), (first("lift", 8), "lifting"),
             (min(len(frames) - 1, first("hold", 40)), "holding; weight felt at the wrist")]
    fig, ax = plt.subplots(1, len(picks), figsize=(3.2 * len(picks), 2.9))
    for a, (k, label) in zip(ax, picks):
        a.imshow(frames[k])
        a.set_title(f"t = {k / 20:.1f} s: {label}", fontsize=8)
        a.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def final_agent_figures(runs="runs"):
    """Force timeline and film strip of the final DRL agent on a corner test episode that it grasps."""
    d = best_seed("residual_force", runs)
    if d is None:
        print("no final agent yet: run cell 3c first")
        return
    cfg, pol = load_policy(d)
    rows = json.loads((d / "final.json").read_text())["episodes"]
    ep = pick(rows, grid_episodes(), lambda e: e["zone"] == "corner", 1)[0]
    env = AnyGraspEnv(EnvConfig(**cfg["env"]))
    rec = record(env, ep, pol)
    weight = env.obj["mass"] * 9.81
    env.cams.close()
    where = f"{ep['family']} in a corner at ({ep['xy'][0]:+.2f}, {ep['xy'][1]:+.2f}) m"
    force_timeline_figure(rec, weight, FIG / "force_timeline.png",
                          f"Final DRL agent, {where}: vision confirms the contacts, the force sensors the grasp and "
                          f"the hold ({'success' if rec['success'] else rec['category']})")
    filmstrip_figure(rec, FIG / "filmstrip_final.png", f"Final DRL agent (residual SAC with force-confirmed grasp), "
                                                       f"{where}")
    print("figures force_timeline.png, filmstrip_final.png", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--videos", action="store_true")
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args(argv)
    FIG.mkdir(exist_ok=True)
    if a.figures:
        system_figure(FIG / "system.png")
        print("figure system.png", flush=True)
        final_agent_figures(a.runs)
    if a.scripted:
        scripted_video()
    if a.videos:
        policy_videos(a.runs, smoke=a.smoke)


if __name__ == "__main__":
    main()

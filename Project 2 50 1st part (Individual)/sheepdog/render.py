"""Matplotlib rendering of the field: still frames, trajectory overlays and MP4/GIF videos."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from .env import FREE, LOST, PENNED

INK, INK_2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
DOG, SHEEP, PEN, ROCK, WOLF = "#eb6834", "#ffffff", "#1baf7a", "#c9c8c3", "#6250d6"


def draw(ax, env, snap=None, title=None, trail=None):
    """Draw one state. ``snap`` is ``env.snapshot()`` (defaults to the current state)."""
    s = snap or env.snapshot()
    c = env.cfg
    ax.clear()
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, c.width)
    ax.set_ylim(0, c.height)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(INK_2)
    ax.add_patch(Rectangle((env.pen_x0, env.pen_y0), c.pen_depth, env.pen_y1 - env.pen_y0,
                           facecolor=PEN, alpha=0.15, edgecolor="none"))
    ax.plot([env.pen_x0, c.width], [env.pen_y0, env.pen_y0], color=INK, lw=2)
    ax.plot([env.pen_x0, c.width], [env.pen_y1, env.pen_y1], color=INK, lw=2)
    for cx, cy, r in env.obstacles:
        ax.add_patch(Circle((cx, cy), r, facecolor=ROCK, edgecolor="none"))
    if trail is not None and len(trail) > 1:
        ax.plot(trail[:, 0], trail[:, 1], color=DOG, lw=1, alpha=0.5)
    pos, st = s["pos"], s["status"]
    ax.scatter(pos[st == FREE, 0], pos[st == FREE, 1], s=28, c=SHEEP, edgecolors=INK, linewidths=0.8, zorder=3)
    ax.scatter(pos[st == PENNED, 0], pos[st == PENNED, 1], s=28, c=PEN, edgecolors=INK, linewidths=0.8, zorder=3)
    ax.scatter(pos[st == LOST, 0], pos[st == LOST, 1], s=28, marker="x", c=INK_2, zorder=3)
    if s["bark"] > 0.05:
        r = c.fear_radius * (1 + c.bark_radius_gain * s["bark"])
        ax.add_patch(Circle(s["dog"], r, fill=False, ls="--", edgecolor=DOG, alpha=0.4 + 0.5 * s["bark"]))
    ax.scatter([s["dog"][0]], [s["dog"][1]], s=70, c=DOG, edgecolors=INK, linewidths=0.8, zorder=4)
    if s["wolf"] is not None:
        ax.scatter([s["wolf"][0]], [s["wolf"][1]], s=70, marker="D", c=WOLF, edgecolors=INK, zorder=4)
    if title:
        ax.set_title(title, fontsize=9, loc="left", color=INK)


def rollout_frames(env, policy, seed, max_steps=None):
    """Run one episode and return the list of snapshots plus the final info."""
    obs, info = env.reset(seed=seed)
    frames = [env.snapshot()]
    limit = max_steps or env.cfg.max_steps
    for _ in range(limit):
        obs, _, term, trunc, info = env.step(policy(obs))
        frames.append(env.snapshot())
        if term or trunc:
            break
    return frames, info


def save_video(env, frames, path, title="", every=2, fps=30):
    """Write an MP4 (if ffmpeg is available) or a GIF of the given snapshots."""
    from matplotlib import animation

    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    shown = frames[::every] + [frames[-1]]

    def update(k):
        s = shown[k]
        n_pen = int((s["status"] == PENNED).sum())
        draw(ax, env, s, title=f"{title}   t={s['t']}   penned {n_pen}/{len(s['status'])}")
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(shown), blit=False)
    path = str(path)
    if path.endswith(".mp4") and animation.FFMpegWriter.isAvailable():
        anim.save(path, writer=animation.FFMpegWriter(fps=fps, bitrate=1200))
    else:
        anim.save(path.replace(".mp4", ".gif"), writer=animation.PillowWriter(fps=fps))
    plt.close(fig)

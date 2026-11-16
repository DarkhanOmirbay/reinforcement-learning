"""Local live demo of the final exam. Run from the repo root or from final_exam/:

    streamlit run final_exam/app.py

exp1  Grasp anywhere (Darkhan): put an object anywhere on the table, pick the agent (scripted controller, the final DRL
      agent with force-confirmed grasps, residual RL, full RL); the episode is simulated live and shown as a video with
      the vision contacts, the fingertip forces and the wrist load.
exp2  Pick & place anywhere (Beknur): his code (final_exam/beknur/code/VisuoGrasp_Part2, package ``visuograsp``) and his
      trained policy (final_exam/beknur/outputs); route from any point to any point, plus the 3-joint arm explorer.

All MuJoCo rendering runs in ONE dedicated worker thread (a GL context belongs to the thread that created it).
"""
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import streamlit as st

HERE = Path(__file__).resolve().parent
BEK = HERE / "beknur" / "code" / "VisuoGrasp_Part2"
BEK_OUT = HERE / "beknur" / "outputs"
sys.path.insert(0, str(HERE))                       # package anygrasp (exp1)

st.set_page_config(page_title="Final exam: grasp anywhere + pick & place", layout="wide")


@st.cache_resource
def gl_worker():
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="gl")


def on_gl(fn, *args, **kwargs):
    return gl_worker().submit(fn, *args, **kwargs).result()


st.title("Final exam: grasping anywhere on the table")
tab1, tab2 = st.tabs(["exp1: grasp anywhere + force confirmation (Darkhan)", "exp2: pick & place anywhere (Beknur)"])


# =============================================================================================== exp1
def exp1_agents():
    runs = HERE / "runs"
    out = {"Scripted controller (vision + force, no learning)": "scripted"}
    for name, label in (("residual_force", "Final DRL agent (residual SAC + force-confirmed grasp)"),
                        ("residual", "Residual RL (corrections +-0.5)"), ("main", "Full RL (SAC learns everything)")):
        if (runs / name / "seed0" / "model.pt").exists():
            out[label] = str(runs / name / "seed0")
    return out


@st.cache_resource(show_spinner="Loading the agent and the scene ...")
def exp1_load(run_dir):
    def build():
        from anygrasp import media
        from anygrasp.env import AnyGraspEnv, EnvConfig
        from anygrasp.train import Policy
        if run_dir == "scripted":
            return AnyGraspEnv(EnvConfig(confirm="cv+force")), Policy("scripted")
        cfg, pol = media.load_policy(run_dir)
        return AnyGraspEnv(EnvConfig(**cfg["env"])), pol
    return on_gl(build)


def exp1_run(env, pol, fam, size, x, y, yaw_deg, seed, start):
    from anygrasp import media
    from anygrasp.objects import sample_object
    from anygrasp.placement import HOME_START, random_start

    obj = sample_object(np.random.default_rng(seed), fam, size=size)
    st0 = HOME_START if start == "table centre" else random_start(np.random.default_rng(seed + 1))
    ep = {"seed": seed, "family": fam, "xy": (x, y), "yaw": float(np.radians(yaw_deg)), "start": st0}
    obs = env.reset(seed=seed, obj=obj, xy=ep["xy"], yaw=ep["yaw"], start=ep["start"])
    pol.begin(env)
    rec = {"obj": env.obj, "scene_kw": dict(env.scene_kw), "qpos": [], "frames": [], "pads_px": [], "gt": [],
           "confirmed": [], "height": [], "phase": [], "est": [], "top": None, "touch": [], "load": [], "held": [],
           "grasp": []}
    # reuse media.record's bookkeeping on the already-reset episode
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(pol(obs))
        done = term or trunc
        rec["qpos"].append(env.data.qpos.copy())
        rec["frames"].append({k: env.frames[k][0].copy() for k in ("wrist_cam", "side_cam")})
        rec["pads_px"].append({cam: media.project_pads(env, cam) for cam in ("wrist_cam", "side_cam")})
        rec["gt"].append(info["gt_contact"].copy())
        rec["confirmed"].append(info["cv_confirmed"].copy())
        rec["height"].append(info["height"])
        ctl = getattr(pol, "ctl", None) or getattr(getattr(pol, "res", None), "base", None)
        rec["phase"].append(ctl.phase if ctl is not None else "")
        rec["est"].append(None if env.tracker.pos is None else env.tracker.pos.copy())
        rec["touch"].append(info["touch"].copy())
        rec["load"].append(info["load_gain"])
        rec["held"].append(info["held_confirmed"])
        rec["grasp"].append(info["force_grasp"])
        if info["success"] and env.t > 0 and (info["force_success"] or env.t - env.stats["steps_to_success"] >= 30):
            break
    summary = env.episode_summary()
    weight = env.obj["mass"] * 9.81
    rec.update(success=bool(env.ever_success), category=env.failure_category())
    env.cams.close()
    env.cams = None
    d = Path(tempfile.mkdtemp())
    title = f"{fam} at ({x:+.2f}, {y:+.2f}) m, yaw {yaw_deg:.0f} deg"
    media.write_mp4(media.episode_frames(rec, title), d / "exp1.mp4")
    media.force_timeline_figure(rec, weight, d / "force.png", title)
    return (d / "exp1.mp4").read_bytes(), (d / "force.png").read_bytes(), summary, weight


with tab1:
    from anygrasp.objects import TRAIN_FAMILIES
    agents = exp1_agents()
    c1, c2 = st.columns([1, 2])
    with c1:
        label = st.selectbox("Agent", list(agents))
        fam = st.selectbox("Object", list(TRAIN_FAMILIES), index=TRAIN_FAMILIES.index("cylinder"))
        size = st.slider("Object size (cm)", 4.0, 8.0, 6.0, 0.5) / 100.0
        x = st.slider("Object x (m)", -0.38, 0.38, 0.30, 0.01)
        y = st.slider("Object y (m)", -0.38, 0.38, 0.30, 0.01)
        yaw = st.slider("Object angle (deg)", 0, 180, 45, 5)
        start = st.radio("Hand starts at", ["table centre", "random pose"], horizontal=True)
        seed = int(st.number_input("Seed", 0, 10 ** 6, 3, key="s1"))
        zone = "corner" if abs(x) >= 0.27 and abs(y) >= 0.27 else ("inner" if max(abs(x), abs(y)) <= 0.2 else "edge")
        st.caption(f"zone: **{zone}**, distance from the table centre {np.hypot(x, y):.2f} m")
        run1 = st.button("Run grasp", type="primary")
    with c2:
        if run1:
            env, pol = exp1_load(agents[label])
            with st.spinner("Simulating 12.5 s with cameras, vision contact and force sensors (about 20-40 s) ..."):
                st.session_state["e1"] = on_gl(exp1_run, env, pol, fam, size, x, y, yaw, seed, start)
        if "e1" in st.session_state:
            video, fig, s, weight = st.session_state["e1"]
            st.video(video)
            a, b, c, d = st.columns(4)
            a.metric("True success", "yes" if s["success"] else f"no ({s['category'].replace('_', ' ')})")
            b.metric("Force-confirmed success", "yes" if s["force_success"] else "no")
            c.metric("Max height", f"{100 * s['max_height']:.1f} cm")
            d.metric("Object weight", f"{weight:.2f} N")
            st.image(fig, caption="Fingertip forces, wrist load (settles on the object's weight) and confirmations")


# =============================================================================================== exp2
with tab2:
    if not BEK.exists():
        st.error(f"Beknur's code not found at {BEK}")
    else:
        if str(BEK) not in sys.path:
            sys.path.insert(0, str(BEK))
        sub_pp, sub_arm = st.tabs(["Pick & place anywhere", "Arm explorer (IK)"])

        @st.cache_resource(show_spinner="Building the MuJoCo scene ...")
        def get_explorer():
            from visuograsp.arm_demo import ArmExplorer
            return on_gl(ArmExplorer)

        @st.cache_resource(show_spinner="Loading the environment and the policy ...")
        def get_env2(policy_dir):
            from visuograsp.transport import make_env
            return on_gl(make_env, policy_dir)

        with sub_arm:
            ex = get_explorer()
            lo, hi = ex.limits
            a1, a2 = st.columns([1, 2])
            with a1:
                ax = st.slider("Target X, forward (m)", float(lo[0]), float(hi[0]), 0.0, 0.005)
                ay = st.slider("Target Y, sideways (m)", float(lo[1]), float(hi[1]), 0.0, 0.005)
                az = st.slider("Target Z, height (m)", float(lo[2]), float(hi[2]), 0.2, 0.005)
                closure = st.slider("Hand closure (0 open ... 1 grasp)", 0.0, 1.0, 0.0, 0.05)
                cam = st.radio("View", ["arm_cam", "show_cam"], horizontal=True,
                               format_func=lambda c: "overview" if c == "arm_cam" else "close-up")
            img, info = on_gl(ex.render, ax, ay, az, closure, cam)
            with a2:
                st.image(img, width="stretch")
            with a1:
                st.markdown(f"**Joints (RRR):** q0 = {info['q0_deg']:.1f}, q1 = {info['q1_deg']:.1f}, "
                            f"q2 = {info['q2_deg']:.1f} deg")
                st.progress(min(1.0, info["reach"]), text=f"reach {100 * info['reach']:.0f}% of the arm length")

        with sub_pp:
            from visuograsp.objects import TRAIN_FAMILIES as FAM2
            from visuograsp.objects import sample_object as sample2
            from visuograsp.place_env import PHASES, X_RANGE, Y_RANGE, sample_task
            from visuograsp.transport import list_policies, render_video, run_episode
            pols = {"scripted claw grasp": "scripted",
                    **{k: str(v) for k, v in list_policies([str(BEK_OUT)]).items()}}
            b1, b2 = st.columns([1, 2])
            with b1:
                pol_label = st.selectbox("Finger policy", list(pols), key="p2")
                fam2 = st.selectbox("Object", list(FAM2), index=list(FAM2).index("cylinder"), key="f2")
                size2 = st.slider("Object size (cm)", 4.0, 8.0, 6.0, 0.5, key="z2") / 100.0
                preset = st.selectbox("Route", ["Corner to opposite corner", "Left to right", "Front to back", "Random",
                                                "Custom (sliders)"])
                x0, x1, y0, y1 = X_RANGE[0], X_RANGE[1], Y_RANGE[0], Y_RANGE[1]
                seed2 = int(st.number_input("Seed", 0, 10 ** 6, 1, key="s2"))
                if preset == "Corner to opposite corner":
                    pick, place = np.array([x0, y0]), np.array([x1, y1])
                elif preset == "Left to right":
                    pick, place = np.array([0.04, y0]), np.array([0.04, y1])
                elif preset == "Front to back":
                    pick, place = np.array([x0, 0.0]), np.array([x1, 0.0])
                elif preset == "Random":
                    pick, place = sample_task(np.random.default_rng(seed2), 1.0)
                else:
                    pick = np.array([st.slider("Pick X (m)", x0, x1, x0, 0.01), st.slider("Pick Y (m)", y0, y1, y0, 0.01)])
                    place = np.array([st.slider("Place X (m)", x0, x1, x1, 0.01),
                                      st.slider("Place Y (m)", y0, y1, y1, 0.01)])
                st.caption(f"pick ({pick[0]:+.2f}, {pick[1]:+.2f}) m -> place ({place[0]:+.2f}, {place[1]:+.2f}) m, "
                           f"distance {np.linalg.norm(place - pick):.2f} m")
                run2 = st.button("Run pick & place", type="primary")
            with b2:
                if run2:
                    env2, agent2 = get_env2(pols[pol_label])
                    obj2 = sample2(np.random.default_rng(seed2), fam2, size=float(size2))
                    with st.spinner("Simulating 340 steps with the vision pipeline (about a minute) ..."):
                        rec = on_gl(run_episode, env2, agent2, obj2, seed2, pick, place)
                    with st.spinner("Rendering the video ..."):
                        path = Path(tempfile.mkdtemp()) / "pp.mp4"
                        on_gl(render_video, rec, path, f"{pol_label[:28]} / {fam2}")
                    st.session_state["pp"] = (path.read_bytes(), rec["metrics"])
                if "pp" in st.session_state:
                    video, m = st.session_state["pp"]
                    st.video(video)
                    q1, q2, q3, q4 = st.columns(4)
                    q1.metric("Grasped", "yes" if m["grasped"] else "no")
                    q2.metric("Carried", "yes" if m["carried"] else "no")
                    q3.metric("Placed within 3 cm", "yes" if m["placed"] else "no", f"error {100 * m['place_error_m']:.1f} cm",
                              delta_color="off")
                    q4.metric("Flew off the table", "yes" if m["fell"] else "no")
                    st.caption(f"Phases: " + " > ".join(PHASES))

"""MJCF scene for grasping anywhere: table, Allegro hand (palm down) on a 4-DoF wrist (x, y, z, yaw), three
perception cameras (palm, wrist-mounted side, overhead) and one object.

Wrist chain (all world-aligned except the yaw):

    wrist  (fixed HOME pose; slide joints wx, wy, wz relative to HOME)
      yaw  (origin = the tool centre point TCP = the claw's pinch point; hinge wyaw about z)
        mount (at TCP + (-0.01, -0.015, +0.105), rotated 180 deg about x so the palm faces the table)
          Menagerie Allegro hand, attached with <attach>, prefix "h_"

The yaw axis passes through the pinch point, so turning the wrist does not move the grasp point, and the slide
joints position the TCP directly: TCP = HOME + (qx, qy, qz). The hand closes along its own x axis (fingers at +x,
thumb at -x), so aligning the grasp means pointing hand-x along the object's narrow axis.

Cameras:
* ``wrist_cam`` (palm camera): on the mount, as in Part 2.
* ``side_cam``: on a virtual boom of the yaw link (no collision geometry). At a typical grasp height its pose relative
  to the TCP equals the Part-2 side camera's pose relative to the object, so the contact detector sees the same
  hand-relative view anywhere on the table. ``side_cam_mode="fixed_wide"`` instead mounts a world-fixed camera that
  sees the whole table; ``"fixed_old"`` is the Part-2 pose aimed at the table centre (perception benchmark only).
* ``top_cam``: fixed overhead RGB-D camera 2.2 m above the table looking straight down (26 deg lens); it sees the
  whole table at about 8 mm per pixel. Mounted high so the hand at HOME hides as little of the table as possible.
* ``show_wide`` and ``follow_cam``: media only, never used by the agent.

Lighting: one directional key light (casts shadows) and a directional fill, so the table is lit evenly; Part 2 used
two 45-degree spotlights aimed at the centre (corners got about half the light).
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .objects import object_xml

ROOT = Path(__file__).resolve().parent.parent
HAND_XML = ROOT / "assets" / "menagerie" / "wonik_allegro" / "right_hand.xml"
MOUNT_QUAT = (0.0, 1.0, 0.0, 0.0)                      # 180 deg about x: palm faces down
R_MOUNT = np.diag([1.0, -1.0, -1.0])                    # mount frame -> yaw frame rotation
TIP_BODIES = ["h_ff_tip", "h_mf_tip", "h_rf_tip", "h_th_tip"]
FINGERS = ["ff", "mf", "rf", "th"]

GRASP_OFFSET = np.array([0.01, 0.015, -0.105])        # TCP relative to the mount at yaw 0 (Part 2's claw pinch)
HOME = np.array([0.0, 0.0, 0.35])                       # TCP home position
XY_LIMIT = 0.42                                         # TCP x, y range
Z_RANGE = (0.015, 0.40)                                 # TCP z range (mount 0.12 ... 0.505)
YAW_LIMIT = 2.0                                         # rad
TABLE_HALF = 0.45                                       # table top is [-0.45, 0.45]^2 at z = 0
SIDE_CAM_REL = np.array([0.05, -0.28, 0.09])            # side camera relative to the TCP (yaw frame)
SIDE_CAM_TARGET = np.array([0.0, 0.0, 0.06])            # point it looks at, relative to the TCP
FIXED_WIDE_POS, FIXED_WIDE_TARGET = (0.0, -0.75, 0.35), (0.0, 0.0, 0.05)
FIXED_OLD_POS, FIXED_OLD_TARGET = (0.05, -0.28, 0.12), (0.0, 0.0, 0.09)
TOP_CAM_POS = (0.0, 0.0, 2.2)                          # ceiling camera, narrow lens: the hand hides less of
TOP_CAM_TARGET = (0.0, 0.0, 0.0)                        # the table (its shadow scales with h / (h - hand height))
TOP_CAM_FOVY = 26.0                                     # whole table in view, about 8 mm per pixel at 128 px


def _camera_axes(forward_world, up_hint=(1.0, 0.0, 0.0)):
    """xyaxes (in the mount frame) of a camera looking along ``forward_world`` (yaw-frame direction)."""
    f = np.asarray(forward_world, float)
    f /= np.linalg.norm(f)
    z = -f                                              # MuJoCo cameras look along their -z
    x = np.cross(np.asarray(up_hint, float), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    xl, yl = R_MOUNT.T @ x, R_MOUNT.T @ y
    return " ".join(f"{v:.5f}" for v in np.concatenate([xl, yl]))


def _lookat_xyaxes(pos, target):
    """xyaxes of a camera at ``pos`` looking at ``target`` with a level horizon (not for straight-down views)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    z = -f
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return " ".join(f"{v:.5f}" for v in np.concatenate([x, y]))


def _v(x):
    return " ".join(f"{float(v):.5f}" for v in x)


def build_xml(obj, obj_xy=(0.0, 0.0), obj_yaw=0.0, cam_res=128, wrist_cam_pos=(-0.045, 0.0, 0.035),
              wrist_cam_tilt_deg=35.0, side_cam_mode="wrist", shadowsize=1024, yaw_kp=30.0, yaw_damping=1.0,
              top_pos=TOP_CAM_POS, top_target=TOP_CAM_TARGET, top_fovy=TOP_CAM_FOVY, **_ignored):
    """Scene XML. The hand starts at HOME; the env sets the start pose through qpos and ctrl."""
    body, assets = object_xml(obj, obj_xy, 0.0, obj_yaw)
    tilt = np.radians(wrist_cam_tilt_deg)
    wrist_axes = _camera_axes([np.sin(tilt), 0.0, -np.cos(tilt)])
    mount_pos = -GRASP_OFFSET
    lo_z, hi_z = Z_RANGE[0] - HOME[2], Z_RANGE[1] - HOME[2]
    side_hand = side_world = ""
    if side_cam_mode == "wrist":
        side_hand = (f'<camera name="side_cam" pos="{_v(SIDE_CAM_REL)}" '
                     f'xyaxes="{_lookat_xyaxes(SIDE_CAM_REL, SIDE_CAM_TARGET)}" fovy="60"/>')
    else:
        pos, tgt = (FIXED_WIDE_POS, FIXED_WIDE_TARGET) if side_cam_mode == "fixed_wide" else (FIXED_OLD_POS,
                                                                                            FIXED_OLD_TARGET)
        side_world = f'<camera name="side_cam" pos="{_v(pos)}" xyaxes="{_lookat_xyaxes(pos, tgt)}" fovy="60"/>'
    if np.allclose(np.asarray(top_pos[:2]) - np.asarray(top_target[:2]), 0.0):
        top_axes = "1 0 0 0 1 0"                          # straight down (the look-at helper is degenerate)
    else:
        top_axes = _lookat_xyaxes(top_pos, top_target)
    show_pos, show_tgt = (0.0, -1.22, 0.95), (0.0, -0.02, 0.02)
    follow_pos = np.array([0.30, -0.42, 0.20])
    return f"""
<mujoco model="anygrasp">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" cone="elliptic" impratio="10" integrator="implicitfast"/>
  <visual>
    <global offwidth="{max(cam_res, 960)}" offheight="{max(cam_res, 720)}"/>
    <map znear="0.005" zfar="4"/>
    <quality shadowsize="{shadowsize}" offsamples="0"/>
    <headlight ambient="0.08 0.08 0.08" diffuse="0.25 0.25 0.25" specular="0.05 0.05 0.05"/>
  </visual>
  <asset>
    <model name="hand" file="{HAND_XML}"/>
    <material name="matte_table" rgba="0.62 0.62 0.60 1" specular="0.1" shininess="0.2"/>
    <material name="matte_floor" rgba="0.35 0.36 0.38 1" specular="0.1" shininess="0.2"/>
    {assets}
  </asset>
  <default>
    <default class="wrist"><joint type="slide" damping="200" armature="0.1"/><position kp="4000" forcerange="-150 150"/></default>
    <default class="yaw"><joint type="hinge" damping="{yaw_damping}" armature="0.005"/><position kp="{yaw_kp}" forcerange="-5 5"/></default>
  </default>
  <worldbody>
    <light name="key" type="directional" pos="0.3 -0.3 1.5" dir="-0.25 0.25 -1" diffuse="0.45 0.45 0.45" castshadow="true"/>
    <light name="fill" type="directional" pos="-0.4 0.4 1.5" dir="0.35 -0.35 -1" diffuse="0.20 0.20 0.20" castshadow="false"/>
    <geom name="floor" type="plane" size="3 3 0.1" pos="0 0 -0.04" material="matte_floor"/>
    <geom name="table" type="box" size="{TABLE_HALF} {TABLE_HALF} 0.02" pos="0 0 -0.02" material="matte_table" friction="0.8 0.005 0.0001"/>
    <camera name="top_cam" pos="{_v(top_pos)}" xyaxes="{top_axes}" fovy="{top_fovy}"/>
    {side_world}
    <camera name="show_wide" pos="{_v(show_pos)}" xyaxes="{_lookat_xyaxes(show_pos, show_tgt)}" fovy="45"/>
    <body name="wrist" pos="{_v(HOME)}">
      <joint name="wx" class="wrist" axis="1 0 0" range="{-XY_LIMIT} {XY_LIMIT}"/>
      <joint name="wy" class="wrist" axis="0 1 0" range="{-XY_LIMIT} {XY_LIMIT}"/>
      <joint name="wz" class="wrist" axis="0 0 1" range="{lo_z:.4f} {hi_z:.4f}"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
      <camera name="follow_cam" pos="{_v(follow_pos)}" xyaxes="{_lookat_xyaxes(follow_pos, (0, 0, -0.03))}" fovy="50"/>
      <body name="yaw" pos="0 0 0">
        <joint name="wyaw" class="yaw" axis="0 0 1" range="{-YAW_LIMIT} {YAW_LIMIT}"/>
        <inertial pos="0 0 0" mass="0.02" diaginertia="0.00002 0.00002 0.00002"/>
        <site name="tcp" pos="0 0 0" size="0.004" rgba="1 0 0 0" group="5"/>
        {side_hand}
        <body name="mount" pos="{_v(mount_pos)}" quat="{' '.join(map(str, MOUNT_QUAT))}">
          <camera name="wrist_cam" pos="{_v(wrist_cam_pos)}" xyaxes="{wrist_axes}" fovy="90"/>
          <attach model="hand" body="palm" prefix="h_"/>
        </body>
      </body>
    </body>
    {body}
  </worldbody>
  <actuator>
    <position name="awx" joint="wx" class="wrist" ctrlrange="{-XY_LIMIT} {XY_LIMIT}"/>
    <position name="awy" joint="wy" class="wrist" ctrlrange="{-XY_LIMIT} {XY_LIMIT}"/>
    <position name="awz" joint="wz" class="wrist" ctrlrange="{lo_z:.4f} {hi_z:.4f}"/>
    <position name="awyaw" joint="wyaw" class="yaw" ctrlrange="{-YAW_LIMIT} {YAW_LIMIT}"/>
  </actuator>
</mujoco>"""


TOUCH_SENSORS = [f"{b}_touch" for b in TIP_BODIES]


def add_force_sensors(spec):
    """Force sensing of a real hand: a touch sensor on every fingertip pad (normal force of all contacts inside a site
    3 mm larger than the pad capsule) and a force sensor between the wrist and the hand (the hand's weight, plus the
    weight of a lifted object)."""
    for b in TIP_BODIES:
        body = spec.body(b)
        pad = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_CAPSULE][0]
        body.add_site(name=f"{b}_touch", type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=list(pad.pos), quat=list(pad.quat),
                      size=[pad.size[0] + 0.003, pad.size[1] + 0.003, 0.0], group=5)
        spec.add_sensor(name=f"{b}_touch", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE,
                        objname=f"{b}_touch")
    spec.body("mount").add_site(name="wrist_ft", pos=[0.0, 0.0, 0.0], group=5)
    spec.add_sensor(name="wrist_force", type=mujoco.mjtSensor.mjSENS_FORCE, objtype=mujoco.mjtObj.mjOBJ_SITE,
                    objname="wrist_ft")


def compile_scene(obj, finger_kp=3.0, **kw):
    """Compile the scene (with the force sensors); scale the object's mass and inertia to the sampled mass; stiffen
    the finger servos."""
    spec = mujoco.MjSpec.from_string(build_xml(obj, **kw))
    add_force_sensors(spec)
    model = spec.compile()
    b = model.body("object").id
    ratio = obj["mass"] / model.body_mass[b]
    model.body_mass[b] *= ratio
    model.body_inertia[b] *= ratio
    for a in range(model.nu):
        if model.actuator(a).name.startswith("h_"):
            model.actuator_gainprm[a, 0] = finger_kp
            model.actuator_biasprm[a, 1] = -finger_kp
    mujoco.mj_setConst(model, mujoco.MjData(model))     # refresh mass-derived constants (constraint impedances)
    return model

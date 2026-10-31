"""MJCF scene: table, an Allegro hand (palm down) on a 3-DoF wrist slide, a palm camera, a side camera, an object.

The hand comes from MuJoCo Menagerie (wonik_allegro/right_hand.xml) and is attached with MJCF <attach>, prefix "h_".
Wrist frame: world-aligned slide joints wx, wy, wz (position actuators). Mount frame: rotated 180 degrees about x,
so the palm faces the table and the fingers curl downward.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .objects import object_xml

ROOT = Path(__file__).resolve().parent.parent
HAND_XML = ROOT / "assets" / "menagerie" / "wonik_allegro" / "right_hand.xml"
GRIPPER_XML = ROOT / "assets" / "menagerie" / "robotiq_2f85" / "2f85.xml"
GRIPPER_PADS = ["g_right_pad", "g_left_pad"]
GRIPPER_PINCH_Z = 0.14              # pad centres below the mount (the brief's simplified tier: parallel-jaw gripper)
MOUNT_QUAT = (0.0, 1.0, 0.0, 0.0)                      # 180 deg about x: palm faces down
R_MOUNT = np.diag([1.0, -1.0, -1.0])                    # mount frame -> world frame rotation
TIP_BODIES = ["h_ff_tip", "h_mf_tip", "h_rf_tip", "h_th_tip"]
FINGERS = ["ff", "mf", "rf", "th"]


def _camera_axes(forward_world, up_hint=(1.0, 0.0, 0.0)):
    """xyaxes (in the mount frame) of a camera looking along ``forward_world``."""
    f = np.asarray(forward_world, float)
    f /= np.linalg.norm(f)
    z = -f                                              # MuJoCo cameras look along their -z
    x = np.cross(np.asarray(up_hint, float), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    xl, yl = R_MOUNT.T @ x, R_MOUNT.T @ y
    return " ".join(f"{v:.5f}" for v in np.concatenate([xl, yl]))


def _lookat_xyaxes(pos, target):
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    z = -f
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return " ".join(f"{v:.5f}" for v in np.concatenate([x, y]))


def build_xml(obj, obj_xy=(0.0, 0.0), obj_yaw=0.0, wrist_start=(0.0, 0.0, 0.2), cam_res=128,
              wrist_cam_pos=(-0.045, 0.0, 0.035), wrist_cam_tilt_deg=35.0, side_cam_pos=(0.05, -0.28, 0.12),
              finger_kp=3.0, hand="allegro"):
    """Scene XML. ``wrist_cam_pos`` is in the mount frame (metres): behind the finger bases, on the palm face.
    ``hand="robotiq"`` swaps the Allegro hand for a Robotiq 2F-85 with its camera beside the gripper base."""
    body, assets = object_xml(obj, obj_xy, 0.0, obj_yaw)
    if hand == "allegro":
        tilt = np.radians(wrist_cam_tilt_deg)
        wrist_axes = _camera_axes([np.sin(tilt), 0.0, -np.cos(tilt)])
        hand_file, hand_body, prefix = HAND_XML, "palm", "h_"
    else:
        cam_world = np.array([0.0, -0.07, -0.05])                       # offset from the mount, world-aligned
        wrist_axes = _camera_axes(np.array([0.0, 0.0, -GRIPPER_PINCH_Z]) - cam_world, up_hint=(0.0, 0.0, 1.0))
        wrist_cam_pos = tuple(R_MOUNT.T @ cam_world)
        hand_file, hand_body, prefix = GRIPPER_XML, "base_mount", "g_"
    side_axes = _lookat_xyaxes(side_cam_pos, (obj_xy[0], obj_xy[1], 0.09))   # frames the grasp and the lift
    show_pos = (0.30, -0.36, 0.24)                                             # media only, never used by the agent
    show_axes = _lookat_xyaxes(show_pos, (obj_xy[0], obj_xy[1], 0.09))
    wx, wy, wz = wrist_start
    return f"""
<mujoco model="visuograsp">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" cone="elliptic" impratio="10" integrator="implicitfast"/>
  <visual>
    <global offwidth="{max(cam_res, 640)}" offheight="{max(cam_res, 480)}"/>
    <map znear="0.005" zfar="3"/>
    <quality shadowsize="2048" offsamples="0"/>
  </visual>
  <asset>
    <model name="hand" file="{hand_file}"/>
    {assets}
  </asset>
  <default>
    <default class="wrist"><joint type="slide" damping="200" armature="0.1"/><position kp="4000"/></default>
  </default>
  <worldbody>
    <light pos="0.3 -0.3 1.2" dir="-0.25 0.25 -1" diffuse="0.7 0.7 0.7"/>
    <light pos="-0.4 0.4 1.0" dir="0.4 -0.4 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 -0.04" rgba="0.35 0.36 0.38 1"/>
    <geom name="table" type="box" size="0.45 0.45 0.02" pos="0 0 -0.02" rgba="0.62 0.62 0.60 1" friction="0.8 0.005 0.0001"/>
    <camera name="side_cam" pos="{side_cam_pos[0]} {side_cam_pos[1]} {side_cam_pos[2]}" xyaxes="{side_axes}" fovy="60"/>
    <camera name="show_cam" pos="{show_pos[0]} {show_pos[1]} {show_pos[2]}" xyaxes="{show_axes}" fovy="42"/>
    <body name="wrist" pos="{wx} {wy} {wz}">
      <joint name="wx" class="wrist" axis="1 0 0" range="-0.15 0.15"/>
      <joint name="wy" class="wrist" axis="0 1 0" range="-0.15 0.15"/>
      <joint name="wz" class="wrist" axis="0 0 1" range="-0.25 0.25"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
      <body name="mount" quat="{' '.join(map(str, MOUNT_QUAT))}">
        <camera name="wrist_cam" pos="{wrist_cam_pos[0]} {wrist_cam_pos[1]} {wrist_cam_pos[2]}" xyaxes="{wrist_axes}" fovy="90"/>
        <attach model="hand" body="{hand_body}" prefix="{prefix}"/>
      </body>
    </body>
    {body}
  </worldbody>
  <actuator>
    <position name="awx" joint="wx" class="wrist" ctrlrange="-0.15 0.15"/>
    <position name="awy" joint="wy" class="wrist" ctrlrange="-0.15 0.15"/>
    <position name="awz" joint="wz" class="wrist" ctrlrange="-0.25 0.25"/>
  </actuator>
</mujoco>"""


def compile_scene(obj, finger_kp=3.0, **kw):
    """Compile the scene; scale the object's mass and inertia to the sampled mass; stiffen the finger servos."""
    model = mujoco.MjModel.from_xml_string(build_xml(obj, **kw))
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

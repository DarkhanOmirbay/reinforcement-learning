"""Learned contact detectors (brief 5.2): D1 CNN patch classifier and D2 temporal detector.

Features per fingertip pad (shared by the dataset, training and the environment, so they cannot drift apart):

* patch: a 24 x 24 crop centred on the pad's projection (forward kinematics) in each camera, 5 channels per camera:
  RGB, the colour-threshold object mask, and depth relative to the pad's own depth (clipped to +-3 cm). Both cameras
  are stacked: 10 channels. A pad outside an image gives a zero patch and a visibility flag of 0.
* scalars (9): the D0 gap seen by each camera, the fused D0 probability, the joint tracking error of the finger's four
  joints (commanded minus measured angle: the position servos push harder the larger it is, so it is a proprioceptive
  force cue a real robot also has), and the two visibility flags.

D1 sees the patch and the current scalars. D2 additionally sees the scalars of the previous four frames (5-frame
stack), which captures the change in the gap as the finger closes.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn

from .perception import camera_intrinsics, object_mask, pad_geom_groups
from .scene import TIP_BODIES

PATCH = 24
CAMS = ("wrist_cam", "side_cam")
N_SCALAR = 9
HIST = 5
DEPTH_RANGE = 0.03


def _gap_feature(g):
    return np.where(np.isfinite(g), np.clip(g, -0.01, 0.05), 0.05) * 20.0


def extract(model, data, frames, cam_gaps, d0_prob, track_err, res=128, pad_bodies=TIP_BODIES):
    """Patches (n_pads, 10, PATCH, PATCH) float32 and scalars (n_pads, N_SCALAR) float32."""
    groups = pad_geom_groups(model, pad_bodies)
    n = len(groups)
    half = PATCH // 2
    patches = np.zeros((n, 5 * len(CAMS), PATCH, PATCH), np.float32)
    vis = np.zeros((n, len(CAMS)), np.float32)
    for k, cam in enumerate(CAMS):
        rgb, depth = frames[cam]
        img = np.concatenate([rgb.astype(np.float32) / 255.0, object_mask(rgb)[..., None].astype(np.float32),
                              depth[..., None]], axis=-1)
        img = np.pad(img, ((PATCH, PATCH), (PATCH, PATCH), (0, 0)))
        f, cx, cy = camera_intrinsics(model, cam, res, res)
        c = data.cam(cam)
        rot = c.xmat.reshape(3, 3)
        for i, geoms in enumerate(groups):
            p = rot.T @ (data.geom_xpos[geoms].mean(axis=0) - c.xpos)
            z = -p[2]
            if z <= 1e-3:
                continue
            u, v = int(round(cx + f * p[0] / z)), int(round(cy - f * p[1] / z))
            if not (-half < u < res + half and -half < v < res + half):
                continue
            # image padded by PATCH on every side: the crop centred on (u, v) starts at (u + half, v + half), which
            # is valid also for pads up to half a patch outside the image (Part 2 dropped those by negative slicing)
            crop = img[v + half:v + half + PATCH, u + half:u + half + PATCH]
            if crop.shape[:2] != (PATCH, PATCH):
                continue
            vis[i, k] = 1.0
            d = crop[..., 4]
            rel = np.where(d > 0, np.clip((d - z) / DEPTH_RANGE, -1.0, 1.0), 0.0)
            patches[i, 5 * k:5 * k + 5] = np.concatenate([crop[..., :4], rel[..., None]], axis=-1).transpose(2, 0, 1)
    scalars = np.column_stack([_gap_feature(cam_gaps["wrist_cam"]), _gap_feature(cam_gaps["side_cam"]), d0_prob,
                               np.clip(track_err, -1.0, 1.0), vis]).astype(np.float32)
    return patches, scalars


class ContactNet(nn.Module):
    def __init__(self, hist=1):
        super().__init__()
        self.hist = hist
        self.conv = nn.Sequential(nn.Conv2d(10, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),       # 12 x 12
                                  nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),       # 6 x 6
                                  nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Flatten(),
                                  nn.Linear(64 * 6 * 6, 128), nn.ReLU())
        self.scal = nn.Sequential(nn.Linear(N_SCALAR * hist, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(192, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, patch, scalars):
        """patch (B, 10, P, P); scalars (B, hist, N_SCALAR), oldest first. Returns logits (B,)."""
        s = scalars[:, -self.hist:].reshape(len(scalars), -1)
        return self.head(torch.cat([self.conv(patch), self.scal(s)], dim=1)).squeeze(-1)


class LearnedDetector:
    """In-loop wrapper: keeps the per-pad scalar history and returns contact probabilities."""

    def __init__(self, path, n_pads=4):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = ContactNet(ck["hist"])
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.hist, self.n_pads, self.name = ck["hist"], n_pads, ck.get("name", "learned")
        self.reset()

    def reset(self):
        self.buf = deque([np.zeros((self.n_pads, N_SCALAR), np.float32)] * HIST, maxlen=HIST)

    @torch.no_grad()
    def __call__(self, patches, scalars):
        self.buf.append(scalars)
        hist = np.stack(list(self.buf), axis=1)                               # (pads, HIST, N_SCALAR)
        logits = self.net(torch.as_tensor(patches), torch.as_tensor(hist))
        return torch.sigmoid(logits).numpy().astype(np.float64)

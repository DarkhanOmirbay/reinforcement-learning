"""Procedural objects for the object sets of the brief (section 4.2).

Train: sphere, box, cylinder, ellipsoid, capsule, torus; characteristic size 4-8 cm, mass 50-300 g,
friction 0.5-1.2, all randomized per episode. Test-1: the same families at about 3 cm and 9 cm and extreme aspect
ratios. Test-2 (unseen families): cone, hexagonal prism, L-shape, mug, bottle.

Every object is one free body built from MuJoCo primitives or small convex meshes, so collisions are exact
(a torus is a ring of capsules: MuJoCo would collide a torus mesh as its convex hull). Objects get a saturated
colour so that a colour threshold can segment them from the black/white hand and the grey table.
"""
from __future__ import annotations

import numpy as np

TRAIN_FAMILIES = ["sphere", "box", "cylinder", "ellipsoid", "capsule", "torus"]
TEST2_FAMILIES = ["cone", "hex_prism", "l_shape", "mug", "bottle"]
PALETTE = [(0.85, 0.15, 0.15), (0.95, 0.55, 0.05), (0.90, 0.80, 0.05), (0.15, 0.65, 0.20),
           (0.10, 0.40, 0.90), (0.75, 0.15, 0.80)]   # red, orange, yellow, green, blue, magenta


def sample_object(rng, family, size=None, aspect_extreme=False):
    """Random object description. ``size`` = characteristic size in metres (default U(0.04, 0.08)). YCB families
    ("ycb:<name>", test-3) keep their real geometry and mass; friction and colour are randomized."""
    if family.startswith("ycb:"):
        from . import ycb
        name = family[4:]
        return {"family": family, "size": ycb.size(name), "aspect": [1.0, 1.0], "mass": ycb.YCB_MASS[name],
                "friction": float(rng.uniform(0.5, 1.2)), "rgba": [*PALETTE[int(rng.integers(len(PALETTE)))], 1.0]}
    s = float(size if size is not None else rng.uniform(0.04, 0.08))
    a = (lambda: rng.uniform(0.35, 0.5)) if aspect_extreme else (lambda: rng.uniform(0.6, 1.0))
    return {"family": family, "size": s, "aspect": [float(a()), float(a())],
            "mass": float(rng.uniform(0.05, 0.30)), "friction": float(rng.uniform(0.5, 1.2)),
            "rgba": [*PALETTE[int(rng.integers(len(PALETTE)))], 1.0]}


def _cyl_mesh(radius, half_h, n, apex=False):
    """Vertices of a convex n-gon prism (or cone when apex=True), as an MJCF vertex string."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([radius * np.cos(ang), radius * np.sin(ang)], 1)
    bottom = np.column_stack([ring, np.full(n, -half_h)])
    top = np.array([[0.0, 0.0, half_h]]) if apex else np.column_stack([ring, np.full(n, half_h)])
    return " ".join(f"{v:.5f}" for v in np.vstack([bottom, top]).ravel())


def object_parts(obj):
    """(geoms, meshes, half_height): geom attribute dicts in the body frame, mesh assets, and the height of the
    body origin above the table when the object rests upright."""
    f, s = obj["family"], obj["size"]
    if f.startswith("ycb:"):
        from . import ycb
        return ycb.parts(f[4:])
    a1, a2 = obj["aspect"]
    r = s / 2
    geoms, meshes = [], []
    if f == "sphere":
        geoms = [{"type": "sphere", "size": f"{r}"}]
        hh = r
    elif f == "box":
        hx, hy, hz = r, r * a1, r * a2
        geoms = [{"type": "box", "size": f"{hx} {hy} {hz}"}]
        hh = hz
    elif f == "cylinder":
        rad, hz = r * (0.6 + 0.3 * a1), r * (0.8 + 0.5 * a2)
        geoms = [{"type": "cylinder", "size": f"{rad} {hz}"}]
        hh = hz
    elif f == "ellipsoid":
        ax, ay, az = r, r * a1, r * a2
        geoms = [{"type": "ellipsoid", "size": f"{ax} {ay} {az}"}]
        hh = az
    elif f == "capsule":   # lying on its side
        rad, half_len = r * 0.45 * (0.8 + 0.4 * a1), r * (0.5 + 0.5 * a2)
        geoms = [{"type": "capsule", "size": f"{rad} {half_len}", "euler": "1.5708 0 0"}]
        hh = rad
    elif f == "torus":     # flat ring of capsules
        R, rr = r * 0.7, r * 0.3 * (0.8 + 0.4 * a1)
        n = 16
        seg = np.pi * R / n
        for k in range(n):
            t = 2 * np.pi * (k + 0.5) / n
            geoms.append({"type": "capsule", "size": f"{rr} {seg}", "pos": f"{R * np.cos(t):.5f} {R * np.sin(t):.5f} 0",
                          "euler": f"1.5708 0 {t + np.pi / 2:.5f}"})
        hh = rr
    elif f == "cone":
        meshes = [("cone", _cyl_mesh(r, r * 0.9, 24, apex=True))]
        geoms = [{"type": "mesh", "mesh": "cone"}]
        hh = r * 0.9
    elif f == "hex_prism":
        meshes = [("hex", _cyl_mesh(r * 0.85, r * 0.8, 6))]
        geoms = [{"type": "mesh", "mesh": "hex"}]
        hh = r * 0.8
    elif f == "l_shape":
        t = r * 0.45
        geoms = [{"type": "box", "size": f"{r} {t} {t}", "pos": f"0 0 0"},
                 {"type": "box", "size": f"{t} {t} {r * 0.8}", "pos": f"{r - t} 0 {r * 0.8 + t}"}]
        hh = t
    elif f == "mug":
        rad, hz = r * 0.75, r * 0.9
        geoms = [{"type": "cylinder", "size": f"{rad} {hz}"}]
        for k in range(5):   # handle: an arc of capsules on the +x side
            t = -np.pi / 2 + np.pi * k / 4
            hr = hz * 0.55
            geoms.append({"type": "capsule", "size": f"{r * 0.12} {hr * 0.35}",
                          "pos": f"{rad + hr * 0.6 * np.cos(t):.5f} 0 {hr * np.sin(t):.5f}",
                          "euler": f"0 {t:.5f} 0"})
        hh = hz
    elif f == "bottle":
        rad, hz = r * 0.6, r * 1.0
        geoms = [{"type": "cylinder", "size": f"{rad} {hz}"},
                 {"type": "capsule", "size": f"{rad * 0.9} {rad * 0.1}", "pos": f"0 0 {hz}"},
                 {"type": "cylinder", "size": f"{rad * 0.4} {r * 0.35}", "pos": f"0 0 {hz + r * 0.5}"}]
        hh = hz
    else:
        raise ValueError(f"unknown family {f}")
    return geoms, meshes, hh


def object_xml(obj, pos_xy=(0.0, 0.0), table_z=0.0, yaw=0.0):
    """MJCF body (with a free joint) and mesh assets for an object resting on the table."""
    geoms, meshes, hh = object_parts(obj)
    rgba = " ".join(f"{c:.3f}" for c in obj["rgba"])
    fr = f"{obj['friction']:.3f} 0.005 0.0001"
    lines = [f'<body name="object" pos="{pos_xy[0]:.4f} {pos_xy[1]:.4f} {table_z + hh + 0.001:.4f}" '
             f'euler="0 0 {yaw:.4f}">', '  <freejoint name="object_free"/>']
    for k, g in enumerate(geoms):
        attrs = " ".join(f'{key}="{val}"' for key, val in g.items())
        lines.append(f'  <geom name="obj_{k}" {attrs} rgba="{rgba}" friction="{fr}" density="500" '
                     f'condim="4" group="0"/>')
    lines.append("</body>")
    assets = [f'<mesh name="{n}" file="{v["file"]}"/>' if isinstance(v, dict) else f'<mesh name="{n}" vertex="{v}"/>'
              for n, v in meshes]
    return "\n".join(lines), "\n".join(assets)

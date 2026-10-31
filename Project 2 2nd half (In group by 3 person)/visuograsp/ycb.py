"""Test-3 (brief 4.2): YCB objects that fit the Allegro hand, from the official YCB "google_16k" scans
(https://www.ycbbenchmarks.com, CC BY 4.0). Only the non-textured mesh is kept.

    python -m visuograsp.ycb --download          # about 120 MB transfer, 12 STL files kept in assets/ycb/

Each object becomes one mesh geom (MuJoCo collides it as its convex hull: the mug's handle opening is filled) with
the real mass from the YCB object list and a random saturated colour like the procedural objects, so the colour
threshold of the perception module applies unchanged (texture-level segmentation is out of scope).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
YCB_DIR = ROOT / "assets" / "ycb"
URL = "https://ycb-benchmarks.s3.amazonaws.com/data/google/{}_google_16k.tgz"
YCB_MASS = {                         # kg, from the YCB object set paper
    "005_tomato_soup_can": 0.349, "007_tuna_fish_can": 0.171, "011_banana": 0.066, "013_apple": 0.068,
    "014_lemon": 0.029, "016_pear": 0.049, "017_orange": 0.047, "025_mug": 0.118, "055_baseball": 0.148,
    "056_tennis_ball": 0.058, "061_foam_brick": 0.028, "077_rubiks_cube": 0.252,
}
TEST3_FAMILIES = [f"ycb:{k}" for k in YCB_MASS]


def mesh_path(name):
    return YCB_DIR / f"{name}.stl"


def available():
    return all(mesh_path(n).exists() for n in YCB_MASS)


@lru_cache(maxsize=None)
def bounds(name):
    """(min, max) corners of the mesh's bounding box (binary STL, metres)."""
    data = mesh_path(name).read_bytes()
    n = int(np.frombuffer(data[80:84], np.uint32)[0])
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    v = rec["v"].reshape(-1, 3)
    return v.min(axis=0), v.max(axis=0)


def parts(name):
    """Geom list, mesh assets and half height for objects.object_parts: the body origin is the box centre."""
    lo, hi = bounds(name)
    c = (lo + hi) / 2
    geoms = [{"type": "mesh", "mesh": name, "pos": f"{-c[0]:.5f} {-c[1]:.5f} {-c[2]:.5f}"}]
    return geoms, [(name, {"file": str(mesh_path(name))})], float((hi[2] - lo[2]) / 2)


def size(name):
    lo, hi = bounds(name)
    return float(max(hi[:2] - lo[:2]))


def download():
    YCB_DIR.mkdir(parents=True, exist_ok=True)
    for name in YCB_MASS:
        if mesh_path(name).exists():
            continue
        with tempfile.TemporaryDirectory() as tmp:
            tgz = Path(tmp) / "obj.tgz"
            subprocess.run(["curl", "-sSfL", "-o", str(tgz), URL.format(name)], check=True)
            with tarfile.open(tgz) as tar:
                member = tar.getmember(f"{name}/google_16k/nontextured.stl")
                member.name = "mesh.stl"
                tar.extract(member, tmp, filter="data")
            shutil.copy(Path(tmp) / "mesh.stl", mesh_path(name))
        print(f"downloaded {name}: {size(name) * 100:.1f} cm wide, {2 * parts(name)[2] * 100:.1f} cm tall", flush=True)
    (YCB_DIR / "SOURCE.txt").write_text("YCB object set, google_16k scans, non-textured meshes only.\n"
                                        "https://www.ycbbenchmarks.com  License: CC BY 4.0\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    if ap.parse_args().download:
        download()

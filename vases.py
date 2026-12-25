"""Two sizes of the turned vase scan, in the original free joint frames."""

from functools import lru_cache
from itertools import pairwise
from xml.etree.ElementTree import SubElement

import mujoco as mj
import numpy as np

from fruit import clip, inertia, scan
from tableware import unit

PAIR = {
    "ceramic_vase_02": ((-0.52, 2.58, 1.125), 0.37, 1.26),
    "ceramic_vase_02.001": ((-0.28, 2.58, 1.055), 0.23, 0.53),
}
COUNT = 26


@lru_cache
def sections(name):
    # The scan has 52 meridians. Repeat two adjacent angular intervals.
    # Split at the shoulder and throat so the hollow stays accessible.
    center, h, _ = PAIR[name]
    v, f = scan(name, center)
    a = np.pi / COUNT
    wedge = v[f]
    for side in [-1, 1]:
        wedge = clip(wedge, [np.sin(a), side * np.cos(a), 0], 0)
    levels = np.array([-1, 21, 95, 183, 239, 281, 319, 345, 371]) * h / 370 - h / 2
    result = []
    for lo, hi in pairwise(levels):
        tris = clip(clip(wedge, [0, 0, 1], lo), [0, 0, -1], -hi)
        # A single flat disk supports utensils near the wheel axis. End
        # the sectors inside the disk so no radial joint reaches its centre.
        if not result:
            tris = clip(tris, [1, 0, 0], 0.035 * h / 0.37)
        pts = tris.reshape(-1, 3)
        # Give the bearing ring its own contact samples instead of a
        # manifold from every overlapping hull on the counter.
        pts[:, 2] = np.maximum(pts[:, 2], -h / 2 + 0.00045)
        result.append(np.unique(pts.round(6), axis=0))
    return result


def install(assets, obj, collider, xyz):
    for name, (home, h, mass) in PAIR.items():
        b = obj(name, home)
        com, tensor = inertia(name, mass, home)
        SubElement(b, "inertial", pos=xyz(com), mass=str(mass), fullinertia=xyz(tensor))
        scale = h / 0.37
        collider(
            b,
            "cylinder",
            (0, 0, -h / 2 + 0.0129 * scale),
            (0.042 * scale, 0.0064 * scale),
            0,
            friction=".49 .002 .0001",
            solref=".004 1",
        )
        for angle in np.arange(10) * np.pi / 5:
            r = 0.0889 * h / 0.37
            collider(
                b,
                "sphere",
                (r * np.cos(angle), r * np.sin(angle), -h / 2 + 0.002),
                (0.002,),
                0,
                friction=".49 .002 .0001",
                solref=".004 1",
            )
        for j, pts in enumerate(sections(name)):
            key = f"{name}_band{j}"
            SubElement(
                assets, "mesh", name=key, vertex=xyz(pts.ravel()), inertia="convex"
            )
            for k in range(COUNT):
                a = k * np.pi / COUNT
                collider(
                    b,
                    "mesh",
                    (0, 0, 0),
                    (),
                    0,
                    mesh=key,
                    quat=xyz((np.cos(a), 0, 0, np.sin(a))),
                    friction=".49 .002 .0001",
                    solref=".004 1",
                ).attrib.pop("size")


def finish(m, i, v, f):
    """Average slopes around each wheel-thrown ring, preserving all UV islands."""
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, m.geom_quat[i])
    rot = rot.reshape(3, 3)
    p = v[:, :3] @ rot.T + m.geom_pos[i]
    f = f.reshape(-1, 3)
    a, b, c = p[f].transpose(1, 0, 2)
    face = unit(np.cross(b - a, c - a))
    radius = np.linalg.norm(p[:, :2], axis=1)
    radial = unit(p[:, :2])
    # Average in the radial/axial frame instead of the world frame so
    # opposite sides of the pot contribute to the same profile normal.
    keys = np.round(np.c_[radius, p[:, 2]], 5)
    _, idx = np.unique(keys, axis=0, return_inverse=True)
    idx = idx.ravel()
    average = np.zeros((idx.max() + 1, 2))
    for j in range(3):
        k = f[:, j]
        np.add.at(average, idx[k], np.c_[(face[:, :2] * radial[k]).sum(1), face[:, 2]])
    slope = unit(average)[idx]
    n = np.c_[radial * slope[:, :1], slope[:, 1]]
    n[radius < 1e-6, :2] = 0.0
    v[:, 3:6] = unit(n) @ rot
    # Split each edge at its cubic Hermite midpoint. Endpoint tangents
    # are projected onto the two tangent planes. Keep the scan UV seams.
    edges = np.stack([f, np.roll(f, -1, axis=1)], axis=-1).reshape(-1, 2)
    edges, back = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    left, right = v[edges].transpose(1, 0, 2)
    middle = (left + right) * 0.5
    delta = right[:, :3] - left[:, :3]
    for end, sign in ((left, -1), (right, 1)):
        normal = end[:, 3:6]
        middle[:, :3] += (
            sign * 0.125 * normal * np.sum(delta * normal, axis=1, keepdims=True)
        )
    middle[:, 3:6] = unit(middle[:, 3:6])
    a, b, c = f.T
    ab, bc, ca = back.reshape(-1, 3).T + len(v)
    return np.vstack([v, middle]), np.vstack(
        [np.c_[a, ab, ca], np.c_[b, bc, ab], np.c_[c, ca, bc], np.c_[ab, bc, ca]]
    )

"""Pair scanned blades with their petioles and fit compliant root contacts."""

from functools import lru_cache
from xml.etree.ElementTree import SubElement

import numpy as np

from planters import components, nums

COUNTS = {26: 91, 28: 21, 30: 21}


def endpoints(stem):
    # The two end rings are at opposite ends of the longest chord.
    p = stem[np.linalg.norm(stem - stem.mean(0), axis=1).argmax()]
    q = stem[np.linalg.norm(stem - p, axis=1).argmax()]
    return [
        stem[np.argsort(np.linalg.norm(stem - x, axis=1))[:6]].mean(0) for x in (p, q)
    ]


@lru_cache
def pairs(path):
    vertices, uv, faces, group, labels = components(path)
    keys = np.unique(group)
    # Only the stem islands occupy narrow strips on the supplied atlas.
    stem = [k for k in keys if np.min(np.ptp(uv[group == k], axis=0)) < 0.10]
    blade = [k for k in keys if k not in stem]
    assert len(blade) == len(stem) == COUNTS[int(path.stem)]
    ends = np.array([endpoints(np.unique(vertices[group == k], axis=0)) for k in stem])
    dist = np.array(
        [
            np.linalg.norm(ends[:, :, None] - vertices[group == k], axis=-1).min(
                axis=-1
            )
            for k in blade
        ]
    )
    # Reserve each tip once, in order of confidence. Intersecting leaves
    # sometimes touch the same stem near the base of a fork.
    cost = dist.min(2)
    result = []
    for _ in blade:
        i, j = np.unravel_index(cost.argmin(), cost.shape)
        side = dist[i, j].argmin()
        join = ends[j, side]
        root = ends[j, 1 - side]
        idx, tri = np.unique(
            faces[(labels == blade[i]) | (labels == stem[j])], return_inverse=True
        )
        result.append(
            (
                root,
                join,
                vertices[idx] - root,
                uv[idx],
                tri.reshape(-1, 3),
                vertices[group == blade[i]] - root,
                dist[i, j, side],
            )
        )
        cost[i, :] = np.inf
        cost[:, j] = np.inf
    return result


def install(assets, w, props, material, path):
    # Give each pair two orthogonal bending axes. Gravity compensation
    # makes the photographed hanging pose the unloaded equilibrium.
    contact = {
        "group": "3",
        "rgba": "0 0 0 0",
        "contype": "0",
        "conaffinity": "1",
        "mass": "0",
        "friction": ".32 .0008 .0001",
        "solref": ".019 1",
        "solimp": ".46 .91 .007",
        "priority": "1",
    }
    for k, (root, join, v, uv, tri, blade, gap) in enumerate(pairs(path)):
        assert gap < 0.011
        name = f"blade_{path.stem}_{k}"
        body = SubElement(w, "body", name=name, pos=nums(root), gravcomp="1")
        props[name] = body
        axis = join - root
        length = np.linalg.norm(axis)
        axis /= length
        tangent = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
        tangent /= np.linalg.norm(tangent)
        span = np.linalg.norm(np.ptp(blade, axis=0))
        mass = np.clip(0.21 * span**2, 0.0014, 0.014)
        # A longer petiole carries more inertia and sways more slowly.
        pivot = mass * (np.mean(blade**2, axis=0).sum() + 0.25 * length**2)
        omega = 2 * np.pi * np.clip(1.5 + 0.36 / (length + 0.035), 1.9, 5.5)
        for j, direction in enumerate((tangent, np.cross(axis, tangent))):
            SubElement(
                body,
                "joint",
                name=f"bend_{path.stem}_{k}_{j}",
                axis=nums(direction),
                type="hinge",
                limited="true",
                range="-.52 .52",
                solreflimit=".012 1",
                armature=str(0.25 * pivot),
                stiffness=str(pivot * omega**2),
                damping=str(0.48 * pivot * omega),
            )
        scan = f"{material}_sprig{k}"
        SubElement(
            assets,
            "mesh",
            name=scan,
            vertex=nums(v.round(7)),
            texcoord=nums(uv),
            face=nums(tri),
            smoothnormal="true",
            inertia="convex",
        )
        SubElement(
            body,
            "geom",
            name=name,
            type="mesh",
            mesh=scan,
            material=material,
            group="2",
            mass=str(mass),
            contype="0",
            conaffinity="0",
        )
        # Separate the blade and stalk so the triangular space below the
        # leaf stays open. Approximate the blade's cupped outline by its hull.
        key = f"lamina_{path.stem}_{k}"
        SubElement(
            assets,
            "mesh",
            name=key,
            vertex=nums(np.unique(blade.round(6), axis=0)),
            inertia="convex",
            maxhullvert="32",
        )
        SubElement(body, "geom", name=key, type="mesh", mesh=key, **contact)
        SubElement(
            body,
            "geom",
            name=f"stalk_{path.stem}_{k}",
            type="capsule",
            fromto=nums(np.r_[np.zeros(3), join - root]),
            size=".002",
            **contact,
        )

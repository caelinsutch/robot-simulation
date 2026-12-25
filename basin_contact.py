"""Convex collision pieces in the steel pressing's millimetre frame."""

from xml.etree.ElementTree import SubElement

import numpy as np

from steel_sink import ORIGIN, SLOTS, pressing


def numbers(values):
    return " ".join(f"{x:.10g}" for x in values)


def install(w, assets, slab):
    def hull(name, points, copies=1):
        key = "basin_" + name
        points = np.unique(np.round(points, 5), axis=0) * 0.001
        center = points.mean(axis=0)
        SubElement(
            assets,
            "mesh",
            name=key,
            vertex=numbers((points - center).ravel()),
            inertia="convex",
        )
        for i in range(copies):
            a = 2 * np.pi * i / copies
            c, s = np.cos(a), np.sin(a)
            pos = ORIGIN + np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ center
            SubElement(
                w,
                "geom",
                name=key if not i else f"{key}_{i}",
                type="mesh",
                mesh=key,
                pos=numbers(pos),
                quat=numbers([np.cos(a / 2), 0, 0, np.sin(a / 2)]),
                group="3",
                rgba="0 0 0 0",
                contype="0",
                conaffinity="1",
                solref=".005 1",
                solimp=".98 .999 .001",
                friction=".37 .003 .0002",
            )

    rows = np.stack(pressing())
    quarter = rows.shape[1] // 4
    toe = len(rows) - 17
    for q in range(4):
        for start, end in [*((i, i + 4) for i in range(0, 24, 4)), (24, quarter)]:
            idx = (q * quarter + np.array([start, end])) % rows.shape[1]
            a = q * np.pi / 2 + np.minimum([start, end], 24) * np.pi / 48
            outward = np.c_[np.cos(a), np.sin(a), np.zeros(2)]
            # The rolled lip is convex down to the start of the lower cove.
            # Overlap adjacent pieces by a few microns at the seams to
            # tolerate single-precision mesh recentering.
            overlap = np.c_[-np.sin(a), np.cos(a), np.zeros(2)] * np.array(
                [[-0.02], [0.02]]
            )
            wall = (rows[: toe + 1, idx] + overlap).reshape(-1, 3)
            hull(f"press_{q}_{start}", np.vstack([wall, wall[-2:] + 6 * outward]))
            # Split the concave toe so its hull cannot bridge the inside curve.
            for j in range(toe, len(rows) - 1, 2):
                face = rows[[j, j + 2]][:, idx] + overlap
                hull(
                    f"cove_{q}_{start}_{j}",
                    np.vstack([face, face + 4 * outward - [0, 0, 4]]).reshape(-1, 3),
                )

    x, y, z = ORIGIN
    gap = 0.037
    for name, l, r, b, t in [
        ("basin_floor", -0.317, -gap, -0.185, 0.185),
        ("basin_right", gap, 0.317, -0.185, 0.185),
        ("basin_front", -gap, gap, -0.185, -gap),
        ("basin_back", -gap, gap, gap, 0.185),
    ]:
        slab(name, x + l, x + r, y + b, y + t, z - 0.014, z)
    slab("drain_bottom", x - gap, x + gap, y - gap, y + gap, z - 0.043, z - 0.036)

    def turn(name, profile, angles, copies=SLOTS):
        hull(
            name,
            [[r * np.cos(a), r * np.sin(a), h] for r, h in profile for a in angles],
            copies,
        )

    half = np.pi / SLOTS
    sector = np.linspace(-half, half, 5)
    turn(
        "flange",
        [
            (33, 1.5),
            (41.5, 1.75),
            (46, 1.6),
            (50.5, 1.4),
            (52, 1.2),
            (53.6, 0.64),
            (54, 0.2),
            (54, -8),
            (37, -8),
            (33, 0),
        ],
        sector,
    )
    turn("throat", [(37, -7), (37, -15), (44, -15), (44, -7)], sector)
    turn("shoulder", [(37, -15), (31, -21), (44, -21), (44, -15)], sector)
    turn("outlet", [(31, -21), (25, -22), (24, -36), (44, -36), (44, -21)], sector)
    turn(
        "bridge",
        [(14, 1.5), (34, 1.5), (34, 0), (14, 0)],
        [2.5 / 24, 2 * half - 2.5 / 24],
    )
    ring = np.arange(36) * half
    turn("drain", [(15, 0), (15, 1.5), (10, 2), (9, -1)], ring, 1)
    turn(
        "drain_cap",
        [(9, 1), (9, 2.3), (8.8, 3.4), (8.2, 4.2), (7.5, 4.6), (6, 4.9), (0, 5)],
        ring,
        1,
    )

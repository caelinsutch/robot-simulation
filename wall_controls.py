"""Countertop wall fittings. Local dimensions in millimetres, world in metres."""

import numpy as np

from appliances import bevel
from backsplash import FACE

CENTRES = (-0.91, 1.01, 2.93)
Z = 1.275
WIDTH = (0.035, 0.058, 0.035)
PIVOT = (CENTRES[1] + 0.023, FACE - 0.010, Z)
ROCKER = "task_rocker"
PLATES = tuple(f"outlet_{i}" for i in range(3))


def install(collider, w):
    for i, name in enumerate(PLATES):
        collider(
            w,
            "box",
            (CENTRES[i], FACE - 0.004, Z),
            (WIDTH[i], 0.004, 0.057),
            name=name,
            group="2",
            rgba=".85 .82 .73 1",
        )
    collider(
        w,
        "box",
        PIVOT,
        (0.015, 0.005, 0.032),
        name=ROCKER,
        group="2",
        rgba=".87 .84 .79 1",
    )


def rotation(on):
    # Pressing the upper end towards the wall turns the lights on.
    a = -0.077 if on else 0.077
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def aperture(bounds, center, half, r):
    # Each patch spans a rectangle with one rounded cutout. Walk both
    # boundaries in the same order, then sweep a lip and a dark well.
    lo, hi = np.array(bounds).reshape(2, 2)
    corners = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    t = np.arange(12) / 12
    outside = (
        corners[:, None]
        + t[None, :, None] * (np.roll(corners, -1, axis=0) - corners)[:, None]
    ).reshape(-1, 2)
    ray = outside - center
    ray /= np.linalg.norm(ray, axis=1)[:, None]

    def boundary(extra):
        a = np.zeros((len(ray), 1))
        b = np.full_like(a, 10.0)
        for _ in range(18):
            m = (a + b) * 0.5
            delta = np.maximum(abs(ray * m) - half + r, 0)
            inside = np.linalg.norm(delta, axis=1)[:, None] < r + extra
            a, b = np.where(inside, m, a), np.where(inside, b, m)
        return center + ray * a

    def ring(xz, y):
        return np.c_[xz[:, 0], np.full(len(xz), y), xz[:, 1]]

    def strip(a, b):
        return np.stack(
            [a, np.roll(a, -1, 0), np.roll(b, -1, 0), a, np.roll(b, -1, 0), b], axis=1
        ).reshape(-1, 3)

    rim = ring(boundary(0.32), -5.0)
    throat = ring(boundary(0.0), -4.65)
    end = throat + [0, 3.55, 0]
    return strip(ring(outside, -5.0), rim), strip(rim, throat), strip(throat, end)


def mesh(name):
    chunks = []

    def add(points, tag, phase=0.0):
        p = points.reshape(-1, 3, 3) * 0.001
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        chunks.append(
            np.c_[
                p.reshape(-1, 3),
                n.repeat(3, axis=0),
                np.tile([tag, phase], (3 * len(p), 1)),
            ]
        )

    if name == ROCKER:
        add(bevel([0, 0, 0], [14.45, 3.2, 31.5], 1.45), 5)
        add(bevel([0, -3.2, 23], [3.1, 0.21, 0.69], 0.16), 6)
    else:
        i = PLATES.index(name)
        x = -23 if i == 1 else 0
        add(bevel([0, 1.4, 0], [WIDTH[i] * 1000, 3.6, 57], 3.35), 0)
        add(bevel([x, -2.25, 0], [17.16, 0.55, 34.12], 0.5), 1)
        front = bevel([x, -3.6, 0], [16.6, 1.4, 33.6], 1.1).reshape(-1, 3, 3)
        add(front[~np.all(np.isclose(front[:, :, 1], -5), axis=1)], 2)
        for sign in (1, -1):
            z = sign * 16.0
            # Each blade and ground opening has a separate throat.
            for side in (-1, 1):
                a, b = sorted((x, x + side * 15.5))
                for tag, p in enumerate(
                    aperture(
                        [a, z - 3, b, z + 10],
                        [x + side * 6.35, z + 3.4],
                        [0.93, 4.25 if side < 0 else 3.5],
                        0.27,
                    )
                ):
                    add(p, [2, 3, 1][tag])
            for tag, p in enumerate(
                aperture(
                    [x - 15.5, z - 12, x + 15.5, z - 3],
                    [x, z - 7.25],
                    [2.58, 2.68],
                    2.33,
                )
            ):
                add(p, [2, 3, 1][tag])
        for lo, hi in ((-32.5, -28), (-6, 4), (26, 32.5)):
            a, b, c, d = np.array(
                [
                    [x - 15.5, -5, lo],
                    [x + 15.5, -5, lo],
                    [x + 15.5, -5, hi],
                    [x - 15.5, -5, hi],
                ]
            )
            add(np.array([a, b, c, a, c, d]), 2)
        for side in (-1, 1):
            add(bevel([x, -5.12, -1 + side * 2.39], [6.55, 0.56, 2.19], 0.37), 4, side)
        if i == 1:
            add(bevel([23, -2.42, 0], [15.45, 0.49, 32.65], 0.43), 1)
        for u in [x, 23] if i == 1 else [0]:
            for sign in (-1, 1):
                # Concentric stamped recess and a slotted, enamelled screw.
                t = np.arange(32) * np.pi / 16

                def circle(r, y, u=u, t=t, sign=sign):
                    return np.c_[
                        u + r * np.cos(t), np.full(32, y), 48 * sign + r * np.sin(t)
                    ]

                for a, b, tag in [
                    (circle(3.58, -2.25), circle(3.1, -2.42), 8),
                    (circle(3.1, -2.42), circle(2.6, -2.92), 0),
                ]:
                    add(
                        np.stack(
                            [
                                a,
                                np.roll(a, -1, 0),
                                np.roll(b, -1, 0),
                                a,
                                np.roll(b, -1, 0),
                                b,
                            ],
                            axis=1,
                        ),
                        tag,
                    )
                rim = circle(2.6, -2.92)
                add(
                    np.stack([rim, np.roll(rim, -1, 0), circle(0, -2.92)], axis=1), 7, u
                )
    vertices = np.vstack(chunks)
    return vertices, np.arange(len(vertices)).reshape(-1, 3)


def press(m, d, geom, on):
    """Moment around the horizontal rocker pivot from compressive contacts."""
    import mujoco as mj

    moment = 0.0
    for i in np.flatnonzero((d.contact.geom == geom).any(axis=1)):
        contact = d.contact[i]
        if abs(contact.frame[1]) < 0.8:
            continue
        wrench = np.empty(6)
        mj.mj_contactForce(m, d, int(i), wrench)
        moment += wrench[0] * abs(contact.frame[1]) * (contact.pos[2] - Z)
    # Hysteresis across the centre detent. Holding either side won't chatter.
    return True if moment > 0.027 else False if moment < -0.027 else on

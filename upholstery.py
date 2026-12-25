"""Box cushions with a sewn-in welt on the load-bearing face, in metres."""

from functools import lru_cache

import mujoco as mj
import numpy as np


@lru_cache(maxsize=6)
def cover(panel):
    back = panel >= 3
    half = np.array([0.32 if back else 0.439, 0.44])
    depth = 0.134 if back else 0.105
    radius = 0.083 if back else 0.071
    core = half - radius
    nx, ny = np.ceil(core / 0.0033).astype(int)
    # The broad faces share their boundary vertices with the curved gusset.
    x, y = np.meshgrid(
        np.linspace(-core[0], core[0], nx + 1), np.linspace(-core[1], core[1], ny + 1)
    )
    xy = np.c_[x.ravel(), y.ravel()]
    grid = np.arange(len(xy)).reshape(x.shape)
    quad = grid[:-1, :-1].ravel()[:, None] + [0, 1, nx + 2, 0, nx + 2, nx + 1]
    triangles = [quad.reshape(-1, 3), quad.reshape(-1, 3)[:, ::-1] + len(xy)]
    points = []
    uv = []
    for sign in (1, -1):
        points.append(np.c_[xy, np.full(len(xy), sign * depth)])
        uv.append(
            np.c_[np.full(len(xy), -0.053 if sign > 0 else 0.4), np.zeros(len(xy))]
        )
    # Duplicate the corner index at the root of each quarter-circle fan.
    rim = []
    angle = []
    for side, ids in enumerate([grid[0], grid[:, -1], grid[-1, ::-1], grid[::-1, 0]]):
        rim.extend(ids[:-1])
        angle.extend([side - 1.0] * (len(ids) - 1))
        rim.extend([ids[-1]] * 12)
        angle.extend(side - 1 + np.arange(12) / 12)
    rim = np.array(rim)
    angle = np.array(angle) * np.pi / 2
    radial = np.c_[np.cos(angle), np.sin(angle)]
    start = xy[rim]
    # Profile coordinate is arc length from the center of the welt. The
    # two recessed channels flank the rounded cord woven into the seam.
    arc = 0.72 * radius
    seam = (
        np.array(
            [
                -15,
                -10,
                -7,
                -5.6,
                -4.5,
                -3.9,
                -3.3,
                -2.5,
                -1.5,
                0,
                1.5,
                2.5,
                3.3,
                3.9,
                4.5,
                5.6,
                7,
                10,
                15,
            ]
        )
        * 0.001
    )
    profile = np.r_[
        np.linspace(0, arc - 0.015, 8, endpoint=False)[1:],
        arc + seam,
        np.linspace(arc + 0.015, radius * np.pi / 2, 9)[1:],
    ]
    full = radius * np.pi + 2 * (depth - radius)
    profile = np.r_[
        profile,
        np.linspace(radius * np.pi / 2, full - radius * np.pi / 2, 11)[1:],
        full - np.linspace(radius * np.pi / 2, 0, 12)[1:-1],
    ]
    a = start + radial * radius * np.sin(0.72)
    length = np.linalg.norm(a - np.roll(a, 1, axis=0), axis=1)
    along = np.cumsum(length) - length[0]
    phase = panel * 4.381
    # Integer harmonics close at the join between the first and last stitch.
    angle = along * (2 * np.pi / length.sum())
    wave = np.sin(9 * angle + phase) + 0.52 * np.cos(24 * angle + phase * 2)
    offset = 2 * len(xy)
    prev = rim

    def join(first, last):
        a, b = first, np.roll(first, -1)
        c, d = last, np.roll(last, -1)
        triangles.extend([np.c_[a, c, d][c != d], np.c_[a, d, b][a != b]])

    for path in profile:
        s = path - arc
        theta = np.clip(min(path, full - path) / radius, 0, np.pi / 2)
        sign = 1 if path < full / 2 else -1
        # Sparse folds radiate from locally gathered sections of the seam.
        t = angle + 0.64 * s * np.cos(phase + angle * 11)
        amp = (0.5 + 0.5 * np.sin(12 * angle + phase)) ** 3
        crease = (
            0.5 + 0.5 * np.cos(t * 69 + phase + 1.45 * np.sin(22 * t + phase))
        ) ** 5
        lift = 0.0056 * np.exp(-((s / 0.00345) ** 2)) - 0.00165 * np.exp(
            -(((abs(s) - 0.0047) / 0.00185) ** 2)
        )
        lift += 0.00145 * wave * np.exp(-((s / 0.054) ** 2))
        lift -= 0.0052 * amp * crease * np.exp(-((s / 0.037) ** 2))
        # Keep the edge free to meander without a discontinuity at the face.
        fade = min(1.0, path / 0.024)
        lift *= fade
        slide = 0.00185 * wave * np.exp(-((s / 0.024) ** 2)) * fade
        rho = (radius + lift) * np.sin(theta) + slide * np.cos(theta)
        height = sign * (
            max(0, depth - radius - max(0, min(path, full - path) - radius * np.pi / 2))
            + (radius + lift) * np.cos(theta)
        ) - slide * np.sin(theta)
        points.append(np.c_[start + rho[:, None] * radial, height])
        uv.append(np.c_[np.full(len(rim), s), along])
        current = offset + np.arange(len(rim))
        join(prev, current)
        prev = current
        offset += len(rim)
    join(prev, rim + len(xy))
    p = np.vstack(points)
    # Slight crown and uneven tension in the boxed sides. Preserve the
    # nominal top plane where the pillows and the compression test rest.
    u, v, w = p.T.copy()
    face = (w / depth).clip(0, 1) ** 3
    roll = (u / half[0]) ** 4 + (v / half[1]) ** 4
    p[:, 2] += face * (
        0.0016 * np.sin(10 * u + phase) * np.cos(12 * v - phase) - 0.0042 * roll
    )
    p[:, 1] += 0.0023 * (v / half[1]) ** 5 * np.cos(w * 23 + u * 8 + phase)
    p[:, 0] += 0.0028 * (u / half[0]) ** 5 * np.sin(v * 16 + phase + w * 18)
    # Short tucks where loose face fabric feeds into the stiffer seam tape.
    # Mix narrow dart-like depressions with much wider, shallower ripples.
    rng = np.random.default_rng(2407 + panel)
    for axis in (0, 1):
        across, along = (u, v) if axis == 0 else (v, u)
        for side in (-1, 1):
            inward = half[axis] - side * across - 0.029
            width = core[1 - axis]
            mask = (inward > -0.028) & (inward < 0.22) & (face > 0.01)
            d = inward[mask]
            a = along[mask]
            gather = np.zeros_like(d)
            for j in range(11):
                at = (
                    rng.uniform(-width, width)
                    if j > 3
                    else (1 if j % 2 else -1) * (width - rng.uniform(0.004, 0.064))
                )
                span = rng.uniform(0.048, 0.149)
                scale = rng.uniform(0.006, 0.016)
                drift = rng.uniform(-0.58, 0.58)
                q = (a - at + d * drift + 0.004 * np.sin(42 * d + phase)) / (
                    scale + np.maximum(d, 0) * 0.049
                )
                envelope = np.exp(-(((d - 0.022) / span) ** 2)) * np.clip(
                    (d + 0.019) / 0.042, 0, 1
                )
                gather += (
                    rng.uniform(0.0027, 0.0064)
                    * envelope
                    * (0.29 * np.exp(-0.20 * q * q) - np.exp(-q * q))
                )
            p[mask, 2] += np.clip(gather, -0.007, 0.003) * face[mask]
    if back:
        c, s = np.cos(0.16), np.sin(0.16)
        p = p @ np.array([[s, 0, -c], [0, 1, 0], [c, 0, s]])
    p += [
        -3.01 if back else -2.69,
        -1.14 + 0.89 * (panel % 3),
        0.747 if back else 0.445,
    ]
    f = np.vstack(triangles).astype("i")
    a, b, c = p[f].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    normals = np.zeros_like(p)
    for idx in f.T:
        np.add.at(normals, idx, area)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return p, normals, np.vstack(uv), f


def mesh(m, i, panel):
    p, n, uv, f = cover(panel)
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, m.geom_quat[i])
    rot = rotation.reshape(3, 3)
    return np.c_[(p - m.geom_pos[i]) @ rot, n @ rot, uv].astype("f"), f

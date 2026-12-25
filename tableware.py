"""Body-local turned stoneware for the live renderer and RGB cameras."""

import itertools

import numpy as np


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def grid(p, uv, poles=False):
    """Closed rings along axis 1. Use balanced tangents at unevenly spaced rows."""
    row = unit(np.diff(p, axis=0))
    tangent = np.concatenate([row[:1], row[1:] + row[:-1], row[-1:]])
    around = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
    normal = unit(np.cross(around, tangent))
    n = p.shape[1]
    a = np.arange(p.shape[0] * n).reshape(-1, n)
    if poles:
        normal[0] = [0, 0, -1]
        normal[-1] = [0, 0, 1]
        a[0] = 0
        a[-1] = a[-1, 0]
    b = np.roll(a, -1, axis=1)
    f = np.stack([a[:-1], b[:-1], b[1:], a[:-1], b[1:], a[1:]], axis=-1).reshape(-1, 3)
    v = np.concatenate([p, normal, uv], axis=-1).reshape(-1, 8)
    if poles:
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2])]
        ids, f = np.unique(f.ravel(), return_inverse=True)
        f = f.reshape(-1, 3)
        v = v[ids]
    return v, f


def turned(profile, scale, index=None):
    t = np.arange(128) * np.pi / 64
    radius, z = np.asarray(profile).T[:, :, None] * scale
    if index is None:
        # Resolve the shadow under the two handle roots without changing
        # the turned profile, seating face or the interior liquid taper.
        points = []
        for start, end in itertools.pairwise(profile):
            steps = max(1, int(np.ceil(abs(end[1] - start[1]) / 0.045)))
            points.extend(np.linspace(start, end, steps, endpoint=False))
        radius, z = np.array([*points, profile[-1]]).T[:, :, None] * scale
    phase = 0.0 if index is None else index * 1.73
    # Slight ovality and uneven rim height from throwing and firing. Keep
    # the foot planar and the interior taper at the liquid solver radius.
    wave = np.sin(3 * t + phase) + 0.48 * np.cos(5 * t - phase)
    if index is not None:
        lip = np.clip((radius - 0.072) / 0.04, 0, 1) ** 2
        z = z + 0.00051 * lip * wave
        radius = radius * (1 + lip * 0.004 * np.cos(2 * t + phase))
    else:
        z = z + 0.00014 * wave * np.clip((z / scale - 0.81) / 0.24, 0, 1)
    x, y = radius * np.cos(t), radius * np.sin(t)
    p = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    if index is not None:
        uv = p[:, :, :2] + [3 + index, 0]
    else:
        uv = np.stack([p[:, :, 2], np.hypot(x, y)], axis=-1) / scale
    return grid(p, uv, True)


def dish(index):
    # Millimetres. Foot-to-well pitch follows the 13.8 mm stacked contacts.
    return turned(
        [
            (0, -2.4),
            (41, -2.4),
            (46, -2.65),
            (48, -3.25),
            (49, -4.3),
            (49.6, -6.35),
            (50.3, -6.9),
            (53.3, -6.9),
            (54, -6.5),
            (54.8, -4),
            (56, -3.1),
            (59, -2.65),
            (70, -2.4),
            (78, -1.5),
            (84, 0.2),
            (91, 3.45),
            (99, 8),
            (106, 11.4),
            (110, 12.45),
            (111.4, 13.1),
            (112, 14.25),
            (111.8, 15.55),
            (111, 16.35),
            (109.8, 16.55),
            (106, 15.88),
            (100, 14.05),
            (91, 10.55),
            (84, 8.45),
            (78, 7.23),
            (72, 6.9),
            (58, 6.9),
            (0, 6.9),
        ],
        0.001,
        index,
    )


def mug(r):
    v, f = turned(
        [
            (0, -0.979),
            (0.61, -0.979),
            (0.676, -0.988),
            (0.71, -1.009),
            (0.724, -1.034),
            (0.74, -1.04),
            (0.802, -1.04),
            (0.82, -1.028),
            (0.835, -0.999),
            (0.895, -0.976),
            (0.934, -0.932),
            (0.948, -0.88),
            (0.953, -0.79),
            (0.97, -0.24),
            (0.991, 0.46),
            (0.997, 0.91),
            (1.0, 0.992),
            (0.996, 1.022),
            (0.983, 1.043),
            (0.961, 1.055),
            (0.94, 1.055),
            (0.921, 1.047),
            (0.91, 1.035),
            (0.902, 0.669),
            (0.878, -0.429),
            (0.870918, -0.753),
            (0.86, -0.779),
            (0.831, -0.791),
            (0.75, -0.795),
            (0, -0.795),
        ],
        r,
    )
    p = handle(r)
    loop, faces = grid(
        p, np.stack([p[:, :, 2], np.linalg.norm(p[:, :, :2], axis=2)], axis=-1) / r
    )
    return np.vstack([v, loop]), np.vstack([f, faces + len(v)])


def handle(r):
    # A pulled loop, thicker at the upper thumb rest. End rings terminate
    # inside the wall, between the outer glaze and the liquid.
    t = np.linspace(0, np.pi, 56)[:, None]
    a = np.arange(24) * np.pi / 12
    y = -0.938 - 0.686 * np.sin(t) * (1 + 0.082 * np.cos(t)) - 0.015 * np.cos(t)
    z = 0.597 * np.cos(t) + 0.048 * np.sin(2 * t) * np.sin(t)
    dy, dz = np.gradient(y, axis=0), np.gradient(z, axis=0)
    norm = np.hypot(dy, dz)
    w = 0.127 + 0.015 * np.cos(t) + 0.053 * np.cos(t) ** 28
    p = (
        np.stack(
            [
                1.09 * w * np.cos(a),
                y + w * np.sin(a) * dz / norm,
                z - w * np.sin(a) * dy / norm,
            ],
            axis=-1,
        )
        * r
    )
    return p


def mesh(m, i, owner):
    import mujoco as mj

    v, f = (
        dish(int(owner[-1]))
        if owner.startswith("plate")
        else mug(0.046 if owner == "cup" else 0.044)
    )
    if owner == "counter_cup":
        v[:, 7] += 3.0  # Offset the radial channel for the dipped glaze.
    # Undo MuJoCo's principal-axis recentering before applying the live geom pose.
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, m.geom_quat[i])
    rot = rotation.reshape(3, 3)
    v[:, :3] = (v[:, :3] - m.geom_pos[i]) @ rot
    v[:, 3:6] = v[:, 3:6] @ rot
    return v.astype("f"), f.astype("i")


def bake_mugs():
    """Bake local occlusion in the mug frame, independent of the room."""
    from pathlib import Path

    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    from robot_finish import visibility

    archive = {}
    for mm in (44, 46):
        v, f = mug(mm * 0.001)
        scene = EmbreeScene()
        geometry = TriangleMesh(scene, v[f, :3].astype("f"))
        # Rotate samples between passes to avoid bands around the cylinder.
        values = []
        for angle in (0.0, 0.73, 1.35, 2.17):
            outward = v[:, 3:6]
            # Keep all passes cosine weighted around the same normal.
            values.append(
                visibility(
                    scene, v[:, :3].astype("f"), outward.astype("f"), phase=angle
                )
            )
        blocked = 1.0 - np.mean(values, axis=0)
        archive[str(mm)] = blocked.astype("f2")
        del geometry
    np.savez_compressed(Path(__file__).parent / "assets/live/mug_shadow.npz", **archive)


if __name__ == "__main__":
    bake_mugs()

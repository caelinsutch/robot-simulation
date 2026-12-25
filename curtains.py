"""Sill-length linen panels and slip rings. Closure runs from 0 to 1."""

import mujoco as mj
import numpy as np

BAKES = ((0.0, "bounce.npy"), (0.5, "bounce-half.npy"), (1.0, "bounce-closed.npy"))
PLEATS = 7


def geometry(closure):
    vertices = []
    faces = []
    count = 0

    def grid(pos, normal, u, v, reverse=False):
        nonlocal count
        h, w = pos.shape[:2]
        vertices.append(
            np.column_stack(
                (
                    pos.reshape(-1, 3),
                    normal.reshape(-1, 3),
                    np.broadcast_to(u, (h, w)).ravel(),
                    np.broadcast_to(v, (h, w)).ravel(),
                )
            )
        )
        start = np.arange(h * w).reshape(h, w)[:-1, :-1].reshape(-1, 1) + count
        for corners in ([0, 1, w], [w, 1, w + 1]):
            faces.append(start + (corners[::-1] if reverse else corners))
        count += h * w

    def fitting(center, radius, tube, axis=1):
        a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 29), np.linspace(0, 2 * np.pi, 11))
        radial = np.stack((np.cos(a), np.sin(a), np.zeros_like(a)), -1)
        normal = radial * np.cos(b[..., None])
        normal[..., 2] = np.sin(b)
        order = [0, 2, 1] if axis == 1 else [2, 0, 1]
        grid(
            center + (radius * radial + tube * normal)[..., order],
            normal[..., order],
            -1,
            0,
            axis == 1,
        )

    u, t = np.meshgrid(
        np.linspace(0, 1, PLEATS * 24 + 1), np.linspace(0, 1, 73) ** 1.25
    )
    for s in (1, -1):
        # Fixed outer stop and sliding inner rings. Allow a small scallop
        # between clips and a fuller, slightly skewed skirt at the sill.
        width = 0.37 + 1.01 * closure - 0.006 * closure * np.exp(-18 * t)
        f = 2 * np.pi * PLEATS * u
        flare = (1 - closure) * (0.045 * t + 0.015 * np.sin(t * 5 + s) * t)
        y = -0.8 + s * (
            -1.38
            + u * width
            + flare * (2 * u - 1)
            + 0.004 * np.sin(17 * u + s) * np.sin(np.pi * u)
        )
        z = (
            2.603
            - 1.706 * t
            - (0.007 + 0.009 * closure) * np.sin(0.5 * f) ** 2 * np.exp(-8 * t)
        )
        z += t**5 * (0.004 * np.sin(f + 1.3 * s) + 0.006 * np.cos(13 * u + s))
        phase = (
            f
            + 0.54 * t * np.sin(11 * u + 4 * t + s)
            + 0.26 * np.sin(5 * u + 7 * t) * np.sin(np.pi * t)
        )
        wave = np.sin(phase) + 0.15 * np.sin(2 * phase + s * 0.4) * np.sin(0.5 * f) ** 2
        wave *= 1 + 0.14 * np.sin(17 * u + s + 3 * t)
        wave += 0.17 * np.sin(23 * u + 5 * t) * t
        # Keep the cloth width constant as the rod span changes.
        dx2 = np.diff(wave, axis=1) ** 2
        dy2 = np.diff(y, axis=1) ** 2
        lo, hi = 0.0, 0.09
        for _ in range(13):
            mid = (lo + hi) / 2
            short = np.sqrt(dy2 + dx2 * mid**2).sum(axis=1, keepdims=True) < 1.72
            lo, hi = np.where(short, mid, lo), np.where(short, hi, mid)
        x = -3.12 + wave * mid
        # Tuck behind the sofa back and keep the meeting edges together.
        x -= 0.073 * np.clip((t - 0.76) / 0.24, 0, 1) ** 2
        x -= closure**6 * u**12 * wave[:, -1:] * mid
        pos = np.stack([x, y, z], axis=-1)
        down, across = np.gradient(pos, axis=(0, 1))
        normal = s * np.cross(down, across)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        arc = np.cumsum(np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)), axis=1)
        grid(
            pos, normal, np.pad(arc / arc[:, -1:], ((0, 0), (1, 0))), 1.706 * t, s == 1
        )
        for j, yy in enumerate(y[0, ::24]):
            fitting([-3.12, yy, 2.65], 0.026, 0.0036)
            # Keep each pendant on the panel side of the closing seam.
            hook = yy - s * 0.007 if j == PLEATS else yy
            fitting([-3.12, hook, 2.611], 0.012, 0.003, axis=0)
            fitting([-3.12, hook, 2.601], 0.005, 0.005, axis=0)
        end = -0.77 - 1.55 * s
        fitting([-3.12, end, 2.65], 0.016, 0.009)
        fitting([-3.12, end - 0.015 * s, 2.65], 0.011, 0.011)
        # Wall return and rosette at the rail end.
        stop = end + 0.062 * s
        fitting([-3.36, stop, 2.65], 0.024, 0.011, axis=0)
        a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 17), [-3.42, -3.12])
        n = np.stack([0 * a, np.cos(a), np.sin(a)], axis=-1)
        grid(np.stack([b, 0 * a + stop, 0 * a + 2.65], axis=-1) + 0.011 * n, n, -1, 0)
    return np.vstack(vertices).astype("f"), np.vstack(faces).astype("i")


def horizons(v):
    """Steepest sightlines toward the glass along each cross-section."""
    cloth = v[:, 6] >= 0
    left, right = v[cloth, :2].reshape(2, -1, PLEATS * 24 + 1, 2)
    x, y = np.concatenate((left, right[:, ::-1]), axis=1).transpose(2, 0, 1).copy()
    low, high = np.zeros_like(x), np.zeros_like(x)
    for k in range(1, x.shape[1]):
        slope = (x[:, k:] - x[:, :-k]) / np.maximum(y[:, k:] - y[:, :-k], 0.0001)
        np.maximum(low[:, k:], slope, out=low[:, k:])
        np.maximum(high[:, :-k], -slope, out=high[:, :-k])
    a, b = np.split(np.stack((low, high), axis=-1), 2, axis=1)
    field = np.zeros((len(v), 2), "f")
    field[cloth] = np.stack((a, b[:, ::-1])).reshape(-1, 2)
    return field


def mesh(m, i, closure=0.0, horizon=None):
    v, f = geometry(closure)
    if horizon is not None:
        horizon[:] = horizons(v)
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, m.geom_quat[i])
    rot = rot.reshape(3, 3)
    v[:, :3] = (v[:, :3] - m.geom_pos[i]) @ rot
    v[:, 3:6] = v[:, 3:6] @ rot
    return v, f

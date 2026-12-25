"""Woven floor rug. Dimensions and paths in world metres."""

from functools import lru_cache

import mujoco as mj
import numpy as np

CENTER = np.array([-1.55, -0.24])
HALF = np.array([0.95, 1.58])


def grid(n, h):
    # Turn the weft around a cord, down to the backing at the floor.
    d = np.array([0.0, 0.0009, 0.0025, 0.004, 0.006, 0.009, 0.014])
    return np.r_[-h + d, np.linspace(-h + 0.021, h - 0.021, n), h - d[::-1]]


def face():
    x, y = np.meshgrid(grid(116, HALF[0]), grid(196, HALF[1]))
    u, v = 0.5 + x / 1.9, 0.5 - y / 3.16
    # Follow the photographed selvedges, omitting the backdrop and the
    # original fringe. Sample in the orientation of the uploaded texture.
    # AIC 6761. Inset the crop by several pixels to avoid leaking
    # the museum background into the mip chain at grazing angles.
    left = np.interp(v, [0, 0.13, 0.29, 0.62, 0.85, 1], [32, 43, 51, 47, 52, 59])
    right = np.interp(v, [0, 0.19, 0.49, 0.81, 1], [787, 783, 796, 795, 785])
    top = np.interp(u, [0, 0.43, 0.74, 1], [46, 48, 49, 55])
    bottom = np.interp(u, [0, 0.41, 0.75, 1], [1755, 1750, 1756, 1768])
    uv = np.stack(
        [(left + (right - left) * u) / 843, (top + (bottom - top) * v) / 1818], -1
    )
    edge = np.minimum(HALF[0] - abs(x), HALF[1] - abs(y))
    # Irregular binding. Keep the inner field on the 10 mm contact plane.
    x += np.exp(-(HALF[0] - abs(x)) * 20) * (
        0.0016 * np.sin(18 * y) + 0.00061 * np.sin(51 * y + 3 * x)
    )
    y += np.exp(-(HALF[1] - abs(y)) * 20) * (
        0.0014 * np.cos(20 * x + y) + 0.0007 * np.cos(53 * x)
    )
    z = np.interp(
        edge,
        [0, 0.0009, 0.0025, 0.004, 0.006, 0.009, 0.014],
        [0.0002, 0.0068, 0.0091, 0.00935, 0.0084, 0.0099, 0.010],
    )
    z += 0.00029 * np.sin(25 * x + 6 * y) * np.cos(32 * y - 5 * x) + 0.00021 * np.cos(
        72 * x + 13 * y
    )
    z = np.maximum(0.0001, z)
    pos = np.stack([x + CENTER[0], y + CENTER[1], z], -1)
    dy, dx = np.gradient(pos, axis=(0, 1))
    normal = np.cross(dx, dy)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    n = x.shape[1]
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].reshape(-1, 1)
    return np.concatenate([pos, normal, uv], -1).reshape(-1, 8), (
        i + [0, 1, n, 1, n + 1, n]
    ).reshape(-1, 3)


def fringe(sign, paths=False):
    rng = np.random.default_rng(912 + sign)
    count, plies, sides = 248, 4, 5
    t = np.array([0, 0.09, 0.18, 0.29, 0.46, 0.64, 0.82, 1.0])[None, :]

    def bundle(scale):
        return np.repeat(rng.uniform(-scale, scale, (count, 1)), plies, axis=0)

    def thread(scale):
        return rng.uniform(-scale, scale, (count * plies, 1))

    start = np.repeat(np.linspace(-0.943, 0.943, count), plies)[:, None] + bundle(
        0.00065
    )
    # Short strands leave the binding as a bunch then splay and kink.
    spread = np.tile(np.arange(plies) - 1.5, count)[:, None]
    dx = 0.008 * np.sin(start * 34) + 0.004 * np.cos(start * 17) + bundle(0.005)
    length = 0.037 + 0.005 * np.sin(24 * start) + bundle(0.006) + thread(0.0065)
    x = start + dx * t + spread * (0.00122 + 0.00065 * t) + thread(0.0044) * t * t
    x += thread(0.0024) * np.sin(t * 7 + thread(2)) * t
    y = sign * (HALF[1] - 0.0035 + t * length)
    z = (
        0.00064
        + 0.0048 * np.exp(-5 * t)
        + (0.00053 + thread(0.00049)) * np.sin(5 * t + thread(3)) ** 2
    )
    pos = np.stack([x + CENTER[0], y + CENTER[1], z], -1)
    tangent = np.gradient(pos, axis=1)
    tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
    axis = np.cross(tangent, [0, 0, 1])
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    up = np.cross(tangent, axis)
    theta = np.arange(sides) * 2 * np.pi / sides
    n = (
        axis[:, :, None, :] * np.cos(theta)[:, None]
        + up[:, :, None, :] * np.sin(theta)[:, None]
    )
    r = (0.00078 + thread(0.00013)) * (
        1.0 + 0.42 * np.exp(-(((t - 0.15) / 0.08) ** 2)) - 0.48 * t**4
    )
    if paths:
        return pos, r
    p = pos[:, :, None, :] + r[:, :, None, None] * n
    p[..., 2] = np.maximum(0.000055, p[..., 2])
    # Encode individual yarn shade and along-strand distance outside the photo UV range.
    uv = np.broadcast_to(
        np.stack([np.broadcast_to(-1.0 + thread(0.19), x.shape), t * length], -1)[
            :, :, None, :
        ],
        (*p.shape[:3], 2),
    )
    q = np.arange(np.prod(p.shape[:3])).reshape(p.shape[:3])[:, :-1, :]
    b = np.roll(q, -1, axis=2)
    faces = np.stack([q, b, q + sides, b, b + sides, q + sides], -1)
    tips = np.arange(np.prod(p.shape[:3])).reshape(p.shape[:3])[:, -1, :]
    caps = tips[:, [0, 1, 2, 0, 2, 3, 0, 3, 4]].reshape(-1, 3)
    return np.concatenate((p, n, uv), -1).reshape(-1, 8), np.vstack(
        (faces.reshape(-1, 3), caps)
    )


@lru_cache(maxsize=1)
def woven():
    verts, indices = [], []
    for v, f in (face(), fringe(-1), fringe(1)):
        indices.append(f + sum(map(len, verts)))
        verts.append(v)
    return np.vstack(verts), np.vstack(indices).astype("i")


def mesh(m, i):
    v, f = woven()
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, m.geom_quat[i])
    rot = rot.reshape(3, 3)
    return np.c_[(v[:, :3] - m.geom_pos[i]) @ rot, v[:, 3:6] @ rot, v[:, 6:]], f


@lru_cache(maxsize=1)
def contact_map():
    """Project both ends onto two 0.25 mm grids and soften by yarn height."""

    def soften(grid, radius):
        for _ in range(3):
            for axis in (0, 1):
                pad = [(0, 0), (0, 0)]
                pad[axis] = (radius + 1, radius)
                integral = np.pad(grid, pad).cumsum(axis=axis)
                width = 2 * radius + 1
                grid = (
                    integral[width:] - integral[:-width]
                    if axis == 0
                    else integral[:, width:] - integral[:, :-width]
                ) / width
        return grid

    grids = []
    for sign in (-1, 1):
        grid = np.zeros((256, 7680), "f")
        pos, r = fringe(sign, paths=True)
        for u in np.arange(0.0, 1.0, 0.04):
            centers = pos[:, :-1] * (1 - u) + pos[:, 1:] * u
            radius = r[:, :-1] * (1 - u) + r[:, 1:] * u
            x, y, z = (centers - np.r_[CENTER, 0]).transpose(2, 0, 1)
            ix = ((x + 0.96) * 4000).astype(int)
            iy = ((sign * y - 1.572) * 4000).astype(int)
            strength = np.clip(radius / (z + 0.00028), 0, 1)
            np.maximum.at(grid, (iy, ix), strength)
        grids.append(np.clip(7 * soften(grid, 3) + 15 * soften(grid, 10), 0, 1))
    return np.uint8(255 * np.vstack(grids))


class PileMemory:
    """Time-dependent nap compression and lay in the rug's world frame."""

    size = (228, 380)
    recovery = 23.0

    def __init__(self, m):
        self.model = m
        self.geom = m.geom("rug_pile").id
        self.ball = m.geom("weight_surface").id
        self.field = np.zeros((*self.size[::-1], 3), "f")
        self.scale = np.array(self.size) / (2 * HALF)
        self.wrench = np.empty(6)
        self.twist = np.empty(6)

    def reset(self):
        self.field.fill(0.0)

    def advance(self, d, dt):
        self.field *= np.exp(-dt / self.recovery)
        c = d.contact
        rows, sides = np.nonzero(c.geom == self.geom)
        for row, side in zip(rows, sides, strict=True):
            other = c.geom[row, 1 - side]
            body = self.model.geom_bodyid[other]
            if not body or c.efc_address[row] < 0:
                continue
            mj.mj_contactForce(self.model, d, row, self.wrench)
            force = self.wrench[0]
            if force < 0.05:
                continue
            point = c.pos[row]
            mj.mj_objectVelocity(
                self.model, d, mj.mjtObj.mjOBJ_BODY, body, self.twist, 0
            )
            # A rolling weight presses yarn down. Sliding against the pile
            # also brushes it in the direction of the slip velocity.
            slip = self.twist[3:] + np.cross(self.twist[:3], point - d.xipos[body])
            direction = slip[:2] / max(0.1, np.linalg.norm(slip[:2]))
            loc = (point[:2] - CENTER + HALF) * self.scale - 0.5
            radius = 0.021 if other == self.ball else 0.014
            radius += min(0.014, 0.0015 * np.sqrt(force))
            lo = np.maximum(0, np.floor(loc - 2 * radius * self.scale).astype(int))
            hi = np.minimum(
                self.size, np.ceil(loc + 2 * radius * self.scale).astype(int) + 1
            )
            if np.any(hi <= lo):
                continue
            x, y = lo
            u, v = hi
            r2 = ((np.arange(x, u) - loc[0]) / (radius * self.scale[0])) ** 2
            r2 = (
                r2
                + ((np.arange(y, v)[:, None] - loc[1]) / (radius * self.scale[1])) ** 2
            )
            dose = -np.expm1(
                -dt * min(85.0, force * 0.48) * np.maximum(0.0, 1.0 - r2 * 0.25) ** 5
            )
            area = self.field[y:v, x:u]
            area[:, :, 0] += dose * (1.0 - area[:, :, 0])
            area[:, :, 1:] += dose[:, :, None] * (direction - area[:, :, 1:])

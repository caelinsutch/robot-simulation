"""Immersion of the rounded wood block in a moving, tapered mug (SI)."""

from functools import lru_cache

import mujoco as mj
import numpy as np

from hardwood import HALF, ROUNDING


@lru_cache
def columns():
    """Integrate through the centre and both rounded edge strips separately."""
    core = HALF[0] - ROUNDING
    x, w = np.polynomial.legendre.leggauss(14)
    edge = core + (x + 1) * ROUNDING / 2
    coord = np.r_[-edge, core * x, edge]
    weights = np.r_[w * ROUNDING / 2, w * core, w * ROUNDING / 2]
    xy = np.stack(np.meshgrid(coord, coord), axis=-1).reshape(-1, 2)
    rise = ROUNDING**2 - (np.maximum(0, abs(xy) - core) ** 2).sum(1)
    use = rise >= 0
    return xy[use], np.outer(weights, weights).ravel()[use], core + np.sqrt(rise[use])


def section(cup, d):
    """Clip exact column lengths to the ceramic floor, lip and tapered side."""
    cube = d.body("cube")
    mug = d.body(cup.name)
    delta = cube.xpos - mug.xpos
    if delta @ delta > 0.108**2:
        return None
    axes = mug.xmat.reshape(3, 3)
    center = axes.T @ delta
    if (
        abs(center[2]) > cup.r * 1.035 + 0.044
        or center[:2] @ center[:2] > (0.91 * cup.r + 0.044) ** 2
    ):
        return None
    rot = axes.T @ cube.xmat.reshape(3, 3)
    normal = axes.T @ cup.normal
    # The most vertical local axis avoids near-parallel cuts at the waterline.
    i = np.argmax(abs(normal @ rot))
    direction = rot[:, i].copy()
    if direction @ normal < 0:
        direction *= -1
    xy, area, extent = columns()
    p = center + xy @ rot[:, [(i + 1) % 3, (i + 2) % 3]].T
    floor = -0.795 * cup.r
    roof = 1.035 * cup.r
    if abs(direction[2]) > 1e-10:
        a = (floor - p[:, 2]) / direction[2]
        b = (roof - p[:, 2]) / direction[2]
        lo = np.maximum(-extent, np.minimum(a, b))
        hi = np.minimum(extent, np.maximum(a, b))
    else:
        lo = -extent
        hi = np.where((p[:, 2] >= floor) & (p[:, 2] <= roof), extent, lo)
    # Inside the cone when A*t^2 + 2*B*t + C <= 0. Only one branch
    # is possible below the lip and above the base (both radii positive).
    radius = 0.87 * cup.r + (0.04 / 1.83) * (p[:, 2] - floor)
    dr = direction[2] * 0.04 / 1.83
    A = direction[:2] @ direction[:2] - dr * dr
    B = p[:, :2] @ direction[:2] - radius * dr
    C = (p[:, :2] ** 2).sum(1) - radius**2
    disc = B * B - A * C
    root = np.sqrt(np.maximum(0, disc))
    if A > 1.0e-10:
        lo = np.maximum(lo, (-B - root) / A)
        hi = np.minimum(hi, (-B + root) / A)
    else:
        # A steep column either enters or leaves through the wall.
        outside_lo = (A * lo + 2 * B) * lo + C > 0
        outside_hi = (A * hi + 2 * B) * hi + C > 0
        crossing = -C / np.where(abs(B) > 1e-14, B + np.copysign(root, B), 1.0)
        hi = np.where(outside_hi & outside_lo, lo, np.where(outside_hi, crossing, hi))
        lo = np.where(outside_lo & ~outside_hi, crossing, lo)
    keep = (hi > lo) & (disc >= 0)
    if not keep.any():
        return None
    return Section(cup.r, p[keep], area[keep], direction, lo[keep], hi[keep], normal)


class Section:
    def __init__(self, r, p, area, direction, lo, hi, normal):
        self.p = p
        self.area = area
        self.direction = direction
        self.lo = lo
        self.width = hi - lo
        slope = direction @ normal
        self.start = (p @ normal + lo * slope) / r + 1.045 * normal[2]
        self.scale = r / slope

    def lengths(self, level):
        return np.clip((level - self.start) * self.scale, 0, self.width)

    def volume(self, level):
        return self.area @ self.lengths(level)

    def moments(self, level):
        length = self.lengths(level)
        mass = length * self.area
        volume = mass.sum()
        if volume < 1e-12:
            return None
        centers = self.p + (self.lo + 0.5 * length)[:, None] * self.direction
        mean = mass @ centers / volume
        second = (centers.T * mass) @ centers
        second += np.outer(self.direction, self.direction) * (mass @ (length**2) / 12)
        return volume, mean, second / volume


def apply(m, d, cup):
    """Reciprocal buoyancy and drag at the submerged centroid."""
    if cup.volume <= 0:
        return
    mug = d.body(cup.name)
    solid = section(cup, d)
    if solid is None:
        return
    cos = float(np.clip(mug.xmat[2::3] @ cup.normal, -1, 1))
    # Replace the previous block sample while keeping trapped spoon liquid.
    previous = cup.block_water[0] if cup.block_water else 0.0
    level = cup.solve_level(cos, solid, previous)
    submerged = solid.moments(level)
    if submerged is None:
        return
    volume, local, _ = submerged
    point = mug.xpos + mug.xmat.reshape(3, 3) @ local

    def velocity(name, joint):
        b = d.body(name)
        q = d.joint(joint).qvel
        omega = b.xmat.reshape(3, 3) @ q[3:]
        return q[:3] + np.cross(omega, point - b.xpos)

    relative = velocity("cube", "object_pose") - velocity(cup.name, "free_" + cup.name)
    # Linear damping at low speed, quadratic form drag during entry.
    # Limit the impulse over one 20 ms update to avoid reversing the slip.
    drag = min(
        2.4, (1.25 + 1.32 * np.linalg.norm(relative)) * min(1.0, volume / 6.5e-5)
    )
    force = np.array([0.0, 0.0, 9810.0 * volume]) - drag * relative
    for body, f in ((d.body("cube"), force), (mug, -force)):
        mj.mj_applyFT(m, d, f, np.zeros(3), point, body.id, d.qfrc_applied)


@lru_cache
def skin():
    """Body-fixed samples on the six faces, with the rendered edge radius."""
    x, y = np.meshgrid(np.linspace(-0.025, 0.025, 32), np.linspace(-0.025, 0.025, 32))
    p = np.stack((np.full_like(x, 0.025), x, y), axis=2)
    points = np.vstack(
        [
            np.roll(p * [sign, 1, 1], axis, axis=2)
            for axis in range(3)
            for sign in (-1, 1)
        ]
    ).reshape(-1, 3)
    core = np.clip(points, -HALF + ROUNDING, HALF - ROUNDING)
    delta = points - core
    return core + delta * (ROUNDING / np.linalg.norm(delta, axis=1))[:, None]


class Finish:
    """Visual moisture history and a damped surface wake for each mug."""

    def __init__(self):
        self.film = np.zeros((6 * 32, 32, 2), "f")
        self.covered = np.zeros(self.film.shape[:2], bool)
        self.wake = np.zeros((2, 4), "f")
        self.previous = np.zeros(2)

    def update(self, d, cups):
        self.covered.fill(False)
        for i, cup in enumerate(cups):
            displaced = cup.block_water[0] if cup.block_water else 0.0
            delta = displaced - self.previous[i]
            self.previous[i] = displaced
            mug = d.body(cup.name)
            cube = d.body("cube")
            rot = mug.xmat.reshape(3, 3)
            offset = (cube.xpos - mug.xpos) @ rot
            if abs(delta) > self.wake[i, 3] * 0.000065:
                self.wake[i] = [*offset[:2], 0.0, min(1.0, abs(delta) / 0.000065)]
            if not displaced:
                continue
            points = skin() @ cube.xmat.reshape(3, 3).T @ rot + offset
            height = points[:, 2] / cup.r + 1.045
            radius = (0.87 + 0.04 * (height - 0.25) / 1.83) * cup.r
            wet = (
                (height >= 0.25)
                & (height <= 2.08)
                & ((points[:, :2] ** 2).sum(1) < radius**2)
            )
            plane = (cup.level - 1.045 * (cup.normal @ rot[:, 2])) * cup.r
            wet &= points @ (rot.T @ cup.normal) < plane
            self.covered.ravel()[wet] = True
            flat = self.film.reshape(-1, 2)
            flat[wet, 0] = 1.0
            flat[wet, 1] = np.maximum(flat[wet, 1], 1.0 - cup.clear)

    def dry(self, seconds):
        self.wake[:, 2] += seconds
        self.wake[:, 3] *= np.exp(-seconds * 6.0)
        if self.film[:, :, 0].any():
            self.film[:, :, 0] = np.maximum(
                self.covered, self.film[:, :, 0] - seconds / 150.0
            )


class EntryWave:
    """Short-lived attached sheet raised around the entering block."""

    def __init__(self, d, mug, volume_change):
        cube = d.body("cube")
        frame = mug.xmat.reshape(3, 3)
        self.origin = (cube.xpos - mug.xpos) @ frame
        self.axes = frame.T @ cube.xmat.reshape(3, 3)
        self.age = 0.0
        self.strength = min(1.0, (volume_change - 12e-6) / 72e-6)

    def deform(self, rings, grid, normal, mug, clearance):
        # Freeze the impact footprint in the mug frame, independent of
        # the subsequent rebound and spin of the block.
        frame = mug.xmat.reshape(3, 3)
        vertices = rings.reshape(-1, 8)
        points = vertices[:, :3].astype(float)
        local = ((points - mug.xpos) @ frame - self.origin) @ self.axes
        lateral = np.argsort(abs(self.axes[2]))[:2]
        xy = local[:, lateral]
        q = abs(xy) - HALF[lateral] + ROUNDING
        gap = (
            np.linalg.norm(np.maximum(q, 0), axis=1)
            + np.minimum(q.max(1), 0)
            - ROUNDING
        )
        theta = np.arctan2(xy[:, 1], xy[:, 0])
        t = self.age
        lobes = (
            0.53 * np.sin(9 * theta + 0.3)
            + 0.31 * np.sin(14 * theta - 1.7)
            + 0.16 * np.sin(21 * theta + 1.8)
        )
        # A narrow breaking crest followed by damped capillary waves.
        width = 0.0019 + 0.014 * t
        front = 0.003 + 0.16 * t + lobes * 0.00075
        crest = np.exp(-0.5 * ((gap - front) / width) ** 2)
        wave = (1 + 0.83 * lobes) * crest * np.exp(-22 * t)
        wave += 0.19 * np.sin(440 * gap - 78 * t + lobes) * np.exp(-9 * t)
        fade = np.clip((0.9 - vertices[:, 6]) / 0.066, 0, 1) * np.clip(
            (gap + 0.001) / 0.002, 0, 1
        )
        # Integrate the linear surface on the actual projected triangles.
        # Leave the contact line fixed and balance the displaced sheet.
        a, b, c = grid.reshape(-1, 3).T
        area = abs(np.cross(points[b] - points[a], points[c] - points[a]) @ normal)
        weights = np.bincount(grid, weights=area.repeat(3), minlength=len(points))
        exposed = weights @ fade
        if exposed < 1e-10:
            return
        height = fade * (wave - weights @ (wave * fade) / exposed)
        amplitude = min(0.009, clearance / max(1e-6, abs(height).max()))
        points += (amplitude * self.strength * height)[:, None] * normal
        vertices[:, :3] = points
        faces = np.cross(points[b] - points[a], points[c] - points[a])
        normals = np.column_stack(
            [
                np.bincount(grid, weights=v.repeat(3), minlength=len(points))
                for v in faces.T
            ]
        )
        vertices[:, 3:6] = normals / np.maximum(
            np.linalg.norm(normals, axis=1, keepdims=True), 1e-15
        )

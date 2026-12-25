"""Volume quadrature through the pressed steel, with reciprocal fluid loads."""

from functools import lru_cache

import mujoco as mj
import numpy as np

from flatware import shell
from tea import UP


@lru_cache
def steel():
    """Pair upper and lower faces of the section at each longitudinal station."""
    v, _ = shell()
    a = np.arange(33)
    top, bottom = v[:, a], v[:, -a % 64]
    mid = (top + bottom) * 0.5
    # Two triangles per quad. Integrate sheet thickness over its XY projection.
    i = np.arange(mid.size // 3).reshape(mid.shape[:2])[:-1, :-1].ravel()
    f = np.vstack([np.c_[i, i + 1, i + 33], np.c_[i + 1, i + 34, i + 33]])
    tri = mid.reshape(-1, 3)[f]
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = 0.5 * abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    gauge = (top - bottom)[:, :, 2].ravel()[f].mean(1)
    # A ramp over the projected cell thickness avoids a staircase as the
    # plane moves across nearly parallel patches.
    return tri.mean(1), area * gauge, gauge, u, v


def displaced(c, d, points, rot):
    b = d.body(c.name)
    local = (points - b.xpos) @ b.xmat.reshape(3, 3) / c.r
    z = local[:, 2] + 0.795
    r = 0.87 + 0.04 * z / 1.83
    ids = np.flatnonzero(
        (z >= 0) & (z <= 1.83) & (local[:, 0] ** 2 + local[:, 1] ** 2 < r * r)
    )
    if not ids.size:
        return None
    p = points[ids]
    _, weights, gauge, u, v = steel()
    n = rot.T @ c.normal
    span = np.maximum(
        1.0e-6, gauge[ids] * abs(n[2]) + abs(u[ids] @ n) + abs(v[ids] @ n)
    )
    base = b.xpos - c.r * 1.045 * b.xmat[2::3]
    h = c.level * c.r - (p - base) @ c.normal
    wet = weights[ids] * np.clip(0.5 + h / span, 0, 1)
    volume = wet.sum()
    if volume < 1.0e-12:
        return None
    return volume, wet @ p / volume


class Immersion:
    def __init__(self):
        self.loads = []

    def update(self, d, cups, spoon):
        self.loads.clear()
        b = d.body("teaspoon")
        rot = b.xmat.reshape(3, 3)
        points = None
        for c in cups:
            c.displaced = 0.0
            mug = d.body(c.name)
            if c.volume <= 0 or np.linalg.norm(mug.xpos - b.xpos) > 0.153:
                continue
            if points is None:
                points = steel()[0] @ rot.T + b.xpos
            result = displaced(c, d, points, rot)
            if result is None:
                continue
            volume, pt = result
            # Count tea in the bowl only where it occupies space below
            # the surrounding liquid. The mug has already lost this amount.
            if spoon.water is not None:
                centroid = b.xpos + rot @ spoon.com
                base = mug.xpos - c.r * 1.045 * mug.xmat[2::3]
                head = c.level * c.r - (centroid - base) @ c.normal
                trapped = spoon.volume * np.clip(0.5 + head / 0.003, 0, 1)
                pt = (pt * volume + centroid * trapped) / (volume + trapped)
                volume += trapped
            c.displaced = volume
            self.loads.append((c.name, pt, volume))

    def apply(self, m, d):
        for name, pt, volume in self.loads:
            force = 9810.0 * volume * UP
            for body, f in (("teaspoon", force), (name, -force)):
                mj.mj_applyFT(m, d, f, np.zeros(3), pt, d.body(body).id, d.qfrc_applied)


@lru_cache
def underside():
    # Five stations, with centre and two flank readings on each section.
    v, _ = shell()
    return v[np.ix_([15, 23, 30, 37, 45], [41, 48, 55])].reshape(-1, 3)


class Coating:
    """Pinned wet patches under the steel. No free flow along the handle."""

    area = 5.8e-5
    thickness = 0.000041

    def __init__(self):
        self.amount = np.zeros(15)

    def step(self, d, tea):
        if not tea.spoon.immersion.loads and not self.amount.any():
            return
        b = d.body("teaspoon")
        sites = underside() @ b.xmat.reshape(3, 3).T + b.xpos
        for c in tea.cups:
            if not any(name == c.name for name, _, _ in tea.spoon.immersion.loads):
                continue
            cup = d.body(c.name)
            base = cup.xpos - c.r * 1.045 * cup.xmat[2::3]
            h = c.level * c.r - (sites - base) @ c.normal
            q = (sites - base) @ cup.xmat.reshape(3, 3) / c.r
            mask = (
                (h > 0)
                & (q[:, 2] > 0.25)
                & (q[:, 2] < 2.08)
                & (np.linalg.norm(q[:, :2], axis=1) < 0.895)
            )
            take = np.maximum(0, self.area * self.thickness - self.amount) * mask * 0.41
            take *= min(1.0, c.volume / max(1e-15, take.sum()))
            c.volume = max(0.0, c.volume - take.sum())
            self.amount += take
            # The retained layer occupies space while still immersed.
            c.displaced += self.amount[mask].sum()
        for i in np.flatnonzero(self.amount > 1e-12):
            x, y, z = sites[i]
            if 0.54 < x < 1.28 and abs(y) < 0.78:
                top = 0.74
            elif (
                -1.85 < x < 3.15
                and 2.22 < y < 2.94
                and not (-0.09 < x < 0.55 and 2.34 < y < 2.72)
            ):
                top = 0.94
            else:
                continue
            gap = z - top
            if -0.0004 < gap < 0.00045:
                volume = self.amount[i] * 0.37
                pool = tea.deposit(np.array([x, y, top]), volume)
                # A film squeezed under steel covers more wood than the
                # same volume of tea falling freely as a rounded drop.
                tea.drying.press(pool)
                self.amount[i] -= volume

    def dry(self, depth):
        lost = np.minimum(self.amount, depth * self.area)
        self.amount -= lost
        return lost.sum()

    def shader(self):
        return np.c_[underside(), self.amount / (self.area * self.thickness)].astype(
            "f"
        )

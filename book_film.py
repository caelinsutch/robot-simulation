"""Mobile tea and rinse films on the two tabletop hardcovers, in SI units."""

import mujoco as mj
import numpy as np

from drying import FLUX
from tray_flow import mop_film

DX = 0.002
AREA = DX**2
NX, NY = 107, 142
HALF = np.array([NX, NY]) * DX / 2
X, Y = np.meshgrid(
    (np.arange(NX) + 0.5) * DX - HALF[0], (np.arange(NY) + 0.5) * DX - HALF[1]
)
PIN = 0.000078 + 0.000023 * np.sin(271 * X + 31 * Y) * np.cos(491 * Y)
BASE = 0.015


class Board:
    def __init__(self, d, k, side):
        self.index = k
        self.side = side
        self.body = d.body(f"book{k}").id
        self.geom = int(d.model.body_geomadr[self.body])
        self.depth = np.zeros((2, NY, NX))
        self.mark = np.zeros_like(X)
        self.vapor = np.zeros(2)
        self.active = False
        self.pose(d)

    def pose(self, d):
        self.center = d.geom_xpos[self.geom].copy()
        self.rot = d.geom_xmat[self.geom].reshape(3, 3) * [1, self.side, self.side]

    @property
    def volume(self):
        return self.depth.sum(axis=(1, 2)) * AREA

    def deposit(self, xy, vol, clear):
        self.land(xy, np.array([0.0, vol] if clear else [vol, 0.0]))

    def land(self, xy, amounts):
        vol = amounts.sum()
        radius = np.clip(np.sqrt(vol / (np.pi * 0.00075)), 0.004, 0.076)
        # A jet landing repeatedly on one spot expands over the existing
        # puddle. Limit local buildup until the entire board is flooded.
        room = np.maximum(0.0, 0.0019 - self.depth.sum(axis=0))
        dist = (X - xy[0]) ** 2 + (Y - xy[1]) ** 2
        dist *= (
            1
            + 0.09 * np.sin(182 * X + 66 * Y)
            + 0.056 * np.cos(330 * Y - 113 * X)
            + 0.041 * np.sin(407 * Y + 281 * X)
        )
        while True:
            shape = np.maximum(0, 1 - dist / radius**2)
            w = room * shape
            space = w.sum() * AREA
            if space >= vol:
                break
            if radius > 0.42:
                w = shape
                space = w.sum() * AREA
                break
            radius *= 1.32
        self.depth += w * (amounts[:, None, None] / space)
        self.active = True

    def apply(self, m, d):
        if not self.active:
            return
        h = self.depth.sum(axis=0)
        mass = h.sum() * AREA * 1000
        point = self.center + self.rot @ np.array(
            [(X * h).sum() / h.sum(), (Y * h).sum() / h.sum(), BASE]
        )
        mj.mj_applyFT(
            m, d, m.opt.gravity * mass, np.zeros(3), point, self.body, d.qfrc_applied
        )

    def dry(self, seconds):
        if not self.active:
            return
        before = self.volume
        h = self.depth.sum(axis=0)
        self.depth *= np.maximum(0, 1 - FLUX * seconds / np.maximum(h, 1e-30))
        self.vapor += before - self.volume
        self.active = bool(self.depth.any())

    def emit(self, t, d, xy, vol, direction, key):
        point = self.center + self.rot @ np.r_[xy, BASE]
        twist = d.cvel[self.body]
        vel = (
            twist[3:]
            + np.cross(twist[:3], point - d.xipos[self.body])
            + self.rot @ direction
        )
        for amount, label in zip(vol, ("tea", "rinse"), strict=True):
            if amount > 0:
                t.emit(point, vel, amount, ("book", self.index, self.side, key, label))

    def step(self, t, d):
        if not self.active:
            return
        h = self.depth.sum(axis=0)
        np.maximum(
            self.mark,
            np.minimum(1, h / 0.00023) * self.depth[0] / np.maximum(h, 1e-30),
            out=self.mark,
        )
        t.tap.absorbed += mop_film(
            self.depth, self.center, self.rot, BASE, DX, 0.001, t.absorbents
        )
        # Film pinning, gravity and surface levelling. Bound the transfer to
        # less than one cell per substep even on a vertical board.
        g = -self.rot[2]
        steps = 1 + int(np.linalg.norm(g[:2]) * 6)
        for _ in range(steps):
            h = self.depth.sum(axis=0)
            mobile = np.maximum(0, h - PIN)
            if g[2] > 0.12 and mobile.any():
                lost = self.depth * (mobile / np.maximum(h, 1e-30))
                self.depth -= lost
                xy = np.array([(X * mobile).sum(), (Y * mobile).sum()]) / mobile.sum()
                self.emit(t, d, xy, lost.sum(axis=(1, 2)) * AREA, [0, 0, 0.04], -1)
                break
            if not mobile.any():
                break
            # Upwind transport preserves concentration and positivity.
            j, i = np.nonzero(mobile)
            source = self.depth[:, j, i].copy()
            for axis, sign in ((0, -1), (0, 1), (1, -1), (1, 1)):
                x, y = i + sign * (axis == 0), j + sign * (axis == 1)
                inside = (x >= 0) & (x < NX) & (y >= 0) & (y < NY)
                adjacent = np.zeros_like(i, dtype=float)
                adjacent[inside] = h[y[inside], x[inside]]
                fraction = (
                    np.clip((h[j, i] - adjacent) * 180 / steps, 0, 0.116)
                    + max(0, sign * g[axis]) * 1.75 / steps
                )
                flux = source * (fraction * mobile[j, i] / h[j, i])
                self.depth[:, j, i] -= flux
                self.depth[:, y[inside], x[inside]] += flux[:, inside]
                if inside.all():
                    continue
                spill = flux[:, ~inside]
                if not spill.any():
                    continue
                # Keep spatially separated rivulets distinct along a lip.
                along = (X if axis else Y)[j[~inside], i[~inside]]
                bins = np.floor(along / 0.032).astype(int)
                for b in np.unique(bins):
                    mask = bins == b
                    w = spill[:, mask].sum(axis=0)
                    if not w.any():
                        continue
                    xy = np.zeros(2)
                    xy[axis] = sign * (HALF[axis] + 0.0007)
                    xy[1 - axis] = np.average(along[mask], weights=w)
                    direction = np.array([0.0, 0.0, -0.02])
                    direction[axis] = sign * 0.108
                    self.emit(
                        t,
                        d,
                        xy,
                        spill[:, mask].sum(axis=1) * AREA,
                        direction,
                        (axis, sign, int(b)),
                    )
        self.active = bool(self.depth.any())

    def texture(self):
        return np.stack(
            (self.depth[0] * 1000, self.depth[1] * 1000, self.mark), axis=-1
        ).astype("f")


def crossing(boards, p, end):
    hit = None
    best = 1.00000001
    for board in boards:
        normal = board.rot[:, 2]
        start = (p - board.center) @ normal - BASE
        distance = (p - end) @ normal
        if distance <= 0 or start < 0 or start > distance:
            continue
        u = start / distance
        if u >= best:
            continue
        point = p + (end - p) * u
        xy = (point - board.center) @ board.rot[:, :2]
        if (abs(xy) <= HALF).all():
            hit = board, point, xy
            best = u
    return hit

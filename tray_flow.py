"""Shallow liquid in the moving 250 mm tray, in metres and cubic metres."""

import mujoco as mj
import numpy as np

from drying import FLUX

N = 50
DX = 0.005
AREA = DX**2
BASE = 0.010
RIM = 0.040
AXIS = (np.arange(N) + 0.5 - N / 2) * DX
X, Y = np.meshgrid(AXIS, AXIS)
PIN = 0.00016 + 0.00006 * np.cos(X * 191) * np.sin(Y * 223)
EDGE = np.linspace(-0.125, 0.125, N + 1)
VX, VY = np.meshgrid(EDGE, EDGE)
I = np.arange((N + 1) ** 2).reshape(N + 1, N + 1)[:-1, :-1]
FACES = I[:, :, None] + [0, 1, N + 2, 0, N + 2, N + 1]


class TrayFlow:
    def __init__(self, d):
        self.depth = np.zeros((2, N, N))
        self.speed = np.zeros_like(self.depth)
        self.stain = np.zeros_like(X)
        self.vapor = np.zeros(2)
        self.active = False
        self.lib = None
        self.body = d.body("tray").id
        self.pose(d)
        self.velocity = np.zeros(3)

    def pose(self, d):
        b = d.body(self.body)
        self.previous = getattr(self, "center", b.xpos)
        self.previous_rot = getattr(self, "rot", b.xmat.reshape(3, 3))
        self.center = b.xpos.copy()
        self.rot = b.xmat.reshape(3, 3).copy()

    @property
    def volume(self):
        return self.depth.sum(axis=(1, 2)) * AREA

    def crossing(self, p, end):
        # Intersect in the moving frame so a fast translation or lift
        # cannot pass through a falling parcel between observations.
        a = (p - self.previous) @ self.previous_rot
        b = (end - self.center) @ self.rot
        if min(a[2], b[2]) > BASE or max(a[2], b[2]) < BASE:
            return None
        if a[2] <= BASE or b[2] > BASE:
            return None
        t = (a[2] - BASE) / (a[2] - b[2])
        xy = a[:2] + t * (b[:2] - a[:2])
        if np.linalg.norm(np.maximum(abs(xy) - 0.110, 0)) > 0.015:
            return None
        return p + t * (end - p), xy

    def deposit(self, xy, amount, clear):
        radius = np.clip(np.cbrt(amount) * 1.85, 0.008, 0.055)
        w = np.maximum(0.0, 1 - ((X - xy[0]) ** 2 + (Y - xy[1]) ** 2) / radius**2)
        self.depth[int(clear)] += w * (amount / (AREA * w.sum()))
        self.active = True

    def mop(self, linens):
        """Draw from the local film once per 20 ms for all touching yarns."""
        if not self.active:
            return 0.0
        clear = mop_film(self.depth, self.center, self.rot, BASE, DX, 0.015, linens)
        self.active = bool(self.depth.any())
        if not self.active:
            self.speed.fill(0.0)
        return clear

    def apply(self, m, d):
        if not self.active:
            return
        h = self.depth.sum(axis=0)
        mass = h.sum() * AREA * 1000
        xy = np.array([(h * X).sum(), (h * Y).sum()]) / h.sum()
        point = self.center + self.rot @ np.r_[xy, BASE]
        mj.mj_applyFT(
            m, d, m.opt.gravity * mass, np.zeros(3), point, self.body, d.qfrc_applied
        )

    def flow(self, tea, d, dt):
        from textiles import library

        b = d.body(self.body)
        velocity = b.cvel[3:].copy()
        gravity = (
            np.array([0.0, 0.0, -9.81]) - (velocity - self.velocity) / dt
        ) @ self.rot
        self.velocity = velocity
        if not self.active:
            return
        if self.rot[2, 2] <= 0:
            # Inversion releases the sheet directly out of the open face.
            h = self.depth.sum(axis=0)
            xy = np.array([(h * X).sum(), (h * Y).sum()]) / h.sum()
            self.release(
                tea,
                0,
                np.r_[xy, RIM + 0.003],
                np.array([0.0, 0.0, 0.13]),
                self.volume,
                b,
            )
            self.depth.fill(0)
            self.speed.fill(0)
            self.active = False
            return
        # A positive constant keeps every tray cell above the basin solver's
        # drain sentinel. The effective head includes horizontal acceleration.
        tilt = np.clip(gravity[:2] / max(1.0, -gravity[2]), -10.0, 10.0)
        bed = 3.0 - tilt[0] * X - tilt[1] * Y
        gap = np.full_like(self.speed, np.inf)
        for cup in tea.cups:
            mug = d.body(cup.name)
            axis = mug.xmat[2::3] @ self.rot
            foot = (mug.xpos - self.center) @ self.rot - 1.04 * cup.r * axis
            if axis[2] < 0.93 or abs(foot[2] - BASE) > 0.003:
                continue
            inside = (X - foot[0]) ** 2 + (Y - foot[1]) ** 2 < (0.771 * cup.r) ** 2
            gap[0, :, :-1][inside[:, :-1] != inside[:, 1:]] = max(0.0, foot[2] - BASE)
            gap[1, :-1, :][inside[:-1] != inside[1:]] = max(0.0, foot[2] - BASE)
        drained = np.zeros(2)
        if self.lib is None:
            self.lib = library()
        self.lib.basin_flow(
            N,
            N,
            DX,
            dt,
            bed.ctypes.data,
            PIN.ctypes.data,
            self.depth.ctypes.data,
            self.speed.ctypes.data,
            gap.ctypes.data,
            drained.ctypes.data,
        )
        # Discharge above each rail, transporting both constituents together.
        for k, (axis, sign) in enumerate(((0, -1), (0, 1), (1, -1), (1, 1))):
            edge = (
                self.depth[:, :, 0 if sign < 0 else -1]
                if axis == 0
                else self.depth[:, 0 if sign < 0 else -1, :]
            )
            h = edge.sum(axis=0)
            head = np.maximum(0.0, h + 0.5 * DX * tilt[axis] * sign - (RIM - BASE))
            frac = np.minimum(0.85, 1.7 * dt * head**1.5 / (DX * np.maximum(h, 1e-12)))
            out = edge * frac
            total = out.sum()
            if total <= 0:
                continue
            edge -= out
            pos = np.array([0.0, 0.0, RIM + 0.001])
            pos[axis] = sign * 0.137
            pos[1 - axis] = out.sum(axis=0) @ AXIS / total
            speed = np.zeros(3)
            speed[axis] = sign * (0.08 + np.sqrt(9.81 * head.max()))
            self.release(tea, k, pos, speed, out.sum(axis=1) * AREA, b)

    def release(self, tea, k, pos, speed, amounts, b):
        point = self.center + self.rot @ pos
        v = self.velocity + np.cross(b.cvel[:3], point - self.center) + self.rot @ speed
        for amount, kind in zip(amounts, ("tea", "rinse")):
            if amount > 0:
                key = ("tray", k // 2, k, kind)
                tea.emit(point, v, amount, key)
                start = pos.copy()
                start[k // 2] *= 0.124 / 0.137
                tea.lips[key[:-1]] = (
                    self.center + self.rot @ start,
                    v,
                    sum(amounts),
                    key[:-1],
                    tea.time,
                )

    def dry(self, seconds):
        if not self.active:
            return
        lost = self.depth * np.minimum(
            1.0, seconds * FLUX / np.maximum(self.depth.sum(axis=0), 1e-20)
        )
        self.vapor += lost.sum(axis=(1, 2)) * AREA
        self.stain += lost[0]
        self.depth -= lost
        self.active = bool(self.depth.any())
        if not self.active:
            self.speed.fill(0.0)

    def mesh(self):
        d = np.pad(self.depth, ((0, 0), (1, 1), (1, 1)), mode="edge")
        vertices = (
            d[:, 1:, 1:] + d[:, 1:, :-1] + d[:, :-1, 1:] + d[:, :-1, :-1]
        ) * 0.25
        h = vertices.sum(axis=0)
        z = BASE + np.where(h > 0.000025, h, -0.00055)
        pos = np.stack([VX, VY, z], axis=-1) @ self.rot.T + self.center
        dy, dx = np.gradient(h, DX)
        n = np.stack([-dx, -dy, np.ones_like(h)], axis=-1) @ self.rot.T
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        clear = vertices[1] / np.maximum(h, 1e-16)
        v = np.column_stack(
            [pos.reshape(-1, 3), n.reshape(-1, 3), -1000 * h.ravel(), 2 + clear.ravel()]
        )
        ids = FACES[(h.ravel()[FACES] > 0.000025).any(axis=2)]
        return v[ids.ravel()]


def mop_film(depth, center, rot, base, dx, radius, linens):
    """Share a moving rectangular film between all contacting absorbents."""
    size = np.array(depth.shape[1:][::-1])
    half = size * dx / 2
    area = dx**2
    h = depth.sum(axis=0).ravel()
    # Collect requests before removing any film. Overlapping folds and
    # multiple cloths must share the same limited supply in a grid cell.
    demand = np.zeros_like(h)
    requests = []
    for cloth in linens:
        lo, hi = cloth.bounds()
        if (lo > center + 0.23).any() or (hi < center - 0.23).any():
            continue
        pos = (cloth.positions() - center) @ rot
        xy = pos[:, :2]
        z = pos[:, 2] - base
        inside = (
            np.linalg.norm(np.maximum(abs(xy) - (half - radius), 0.0), axis=1) < radius
        )
        ids = np.flatnonzero(
            inside & (z >= -0.0005) & (z <= cloth.skin + h.max() + 0.00045)
        )
        if not ids.size:
            continue
        coord = np.clip(xy[ids] / dx + (size - 1) / 2, 0, size - 1)
        ij = np.minimum(coord.astype(int), size - 2)
        x, y = (coord - ij).T
        idx = ij[:, 0] + size[0] * ij[:, 1]
        cells = idx[:, None] + np.array([0, 1, size[0], size[0] + 1])
        weights = np.stack([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y], axis=1)
        # A dry corner of the interpolation stencil cannot donate. Each
        # textile sample can accept at most the free space in its pores.
        gap = z[ids, None] - cloth.skin
        immersion = np.clip((h[cells] + 0.00045 - gap) / 0.00045, 0, 1)
        space = np.maximum(0.0, cloth.capacity - cloth.water.ravel()[ids])
        want = 0.115 * space[:, None] * weights * immersion
        demand += np.bincount(cells.ravel(), weights=want.ravel(), minlength=h.size)
        requests.append((cloth, ids, cells, want))
    if not requests:
        return 0.0
    fraction = np.minimum(1.0, demand / np.maximum(h * area, 1e-30))
    removed = depth * fraction.reshape(depth.shape[1:])
    depth -= removed
    share = removed.reshape(2, -1) * area / np.maximum(demand, 1e-30)
    for cloth, ids, cells, want in requests:
        tea, clear = np.einsum("kij,ij->ki", share[:, cells], want)
        if tea.any() or clear.any():
            cloth.water.ravel()[ids] += tea + clear
            cloth.rinse.ravel()[ids] += clear
            cloth.active = True
    return float(removed[1].sum() * area)

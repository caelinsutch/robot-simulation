"""Local steel wetting and conservative transport to the open strainer."""

import numpy as np

from drying import FLUX

DX = 0.005
NX, NY = 128, 76
AREA = DX**2
CENTER = np.array([0.23, 2.53])
ORIGIN = CENTER - [0.32, 0.19]
X, Y = np.meshgrid((np.arange(NX) + 0.5) * DX - 0.32, (np.arange(NY) + 0.5) * DX - 0.19)
R = np.hypot(X, Y)
# Effective fall towards the strainer under the visually flat steel sheet.
# The outermost few mm include the steel between the slots and flange.
DRAIN = 0.031
BED = np.where(R < DRAIN, -0.01, 0.024 * (R - DRAIN))
PIN = np.random.default_rng(406).uniform(0.000018, 0.000074, R.shape)
OFF = np.arange(-7, 8)
I, J = np.meshgrid(OFF, OFF)


class Basin:
    def __init__(self):
        self.depth = np.zeros((2, NY, NX))
        self.speed = np.zeros_like(self.depth)
        self.vapor = np.zeros(2)
        self.stain = np.zeros_like(R)
        self.active = False
        self.lib = None
        self.gap = np.full_like(self.depth, np.inf)

    def clearances(self, d, cups):
        """Restrict the flux between cells that straddle a ceramic foot."""
        self.gap.fill(np.inf)
        feet = [(f"plate{k}", 0.0518, 0.0069) for k in range(5)]
        feet.extend((c.name, 0.771 * c.r, 1.04 * c.r) for c in cups)
        for name, radius, drop in feet:
            body = d.body(name)
            axis = body.xmat[2::3]
            center = body.xpos - drop * axis
            if (
                axis[2] < 0.7
                or center[2] - radius * np.linalg.norm(axis[:2]) > 0.78
                or center[2] < 0.74
            ):
                continue
            u, v = (center[:2] - ORIGIN) / DX
            n = int(np.ceil(radius / DX)) + 2
            left, right = max(0, int(u) - n), min(NX, int(u) + n + 1)
            front, back = max(0, int(v) - n), min(NY, int(v) + n + 1)
            if left >= right or front >= back:
                continue
            box = np.s_[front:back, left:right]
            x, y = X[box], Y[box]
            dx, dy = x + CENTER[0] - center[0], y + CENTER[1] - center[1]
            # Project the tilted ring onto the floor. Interpolate the height
            # at each crossing, even when the foot is narrower than a cell.
            z = -(dx * axis[0] + dy * axis[1]) / axis[2]
            distance = np.sqrt(dx * dx + dy * dy + z * z) - radius
            for k, dim in enumerate((1, 0)):
                a, b = (
                    (np.s_[:, :-1], np.s_[:, 1:])
                    if dim
                    else (np.s_[:-1, :], np.s_[1:, :])
                )
                hit = (distance[a] < 0) != (distance[b] < 0)
                if not hit.any():
                    continue
                start = distance[a][hit]
                t = start / (start - distance[b][hit])
                height = center[2] - 0.761 + z[a][hit] * (1 - t) + z[b][hit] * t
                r = np.hypot(x[a][hit] + (1 - k) * t * DX, y[a][hit] + k * t * DX)
                steel = (
                    np.interp(
                        r * 1000,
                        [0, 36, 38, 41.5, 46, 50.5, 52, 54, 54.4],
                        [1.5, 1.5, 0, 1.75, 1.6, 1.4, 1.2, 0.2, 0],
                    )
                    * 0.001
                )
                gap = self.gap[k][box][a]
                gap[hit] = np.minimum(gap[hit], np.maximum(0, height - steel))

    @property
    def volume(self):
        return self.depth.sum(axis=(1, 2)) * AREA

    def deposit(self, point, amount, clear):
        """Return the part falling straight through the open strainer."""
        if amount <= 0:
            return 0.0
        x, y = point[:2] - CENTER
        if x * x + y * y < 0.036**2:
            return amount
        u, v = (point[:2] - ORIGIN) / DX - 0.5
        i, j = I + round(u), J + round(v)
        radius = np.clip(np.cbrt(amount) * 1.72, 0.0055, 0.033) / DX
        weight = np.maximum(0, 1 - ((i - u) ** 2 + (j - v) ** 2) / radius**2)
        valid = (i >= 0) & (i < NX) & (j >= 0) & (j < NY) & (weight > 0)
        x, y = i[valid], j[valid]
        part = weight[valid]
        if not part.size:
            return amount
        part *= amount / part.sum()
        keep = BED[y, x] >= 0
        self.depth[int(clear), y[keep], x[keep]] += part[keep] / AREA
        self.active = True
        return part[~keep].sum()

    def flow(self, tea, seconds):
        if not self.active:
            return
        if self.lib is None:
            from textiles import library

            self.lib = library()
        out = np.zeros(2)
        self.lib.basin_flow(
            NX,
            NY,
            DX,
            seconds,
            BED.ctypes.data,
            PIN.ctypes.data,
            self.depth.ctypes.data,
            self.speed.ctypes.data,
            self.gap.ctypes.data,
            out.ctypes.data,
        )
        tea.drained += out[0]
        tea.tap.drained += out[1]
        # A moving clear sheet washes off earlier soluble deposits.
        self.stain *= np.exp(-seconds * 900 * self.depth[1])

    def preview_flow(self, tea, seconds):
        if not self.active:
            return
        # Resolve the initial wave, then approximate the slow tail using
        # the terminal velocity of a thin sheet on the same slope.
        self.flow(tea, min(seconds, 4.0))
        if seconds <= 4 or np.any(self.gap < 0.002):
            return
        h = self.depth.sum(axis=0)
        mobile = np.maximum(h - PIN, 0.0)
        remaining = mobile / np.sqrt(
            1
            + 2
            * (seconds - 4)
            * 0.024
            * 9.81
            * mobile**2
            / (3.6e-6 * np.maximum(0.005, R - DRAIN))
        )
        loss = (mobile - remaining) / np.maximum(h, 1.0e-20) * self.depth
        self.depth -= loss
        self.speed.fill(0)
        tea.drained += loss[0].sum() * AREA
        tea.tap.drained += loss[1].sum() * AREA

    def dry(self, seconds):
        if not self.active:
            return
        h = self.depth.sum(axis=0)
        loss = np.minimum(1.0, seconds * FLUX / np.maximum(h, 1e-20)) * self.depth
        self.vapor += loss.sum(axis=(1, 2)) * AREA
        self.stain += loss[0]
        self.depth -= loss
        self.active = bool(self.depth.any())
        if not self.active:
            self.speed.fill(0)

    def texture(self):
        return (
            np.stack(
                (self.depth.sum(axis=0), self.depth[0], self.stain), axis=-1
            ).astype("f")
            * 1000
        )

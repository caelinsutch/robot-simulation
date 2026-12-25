"""Capillary transport in a thermal slip. SI units, at the 50 Hz liquid step."""

import mujoco as mj
import numpy as np

from receipt import COUNT, HALF, MASS, NAMES, PITCH, STIFFNESS, THICK, WIDTH

# One sample per square millimetre. Rows follow the chain from the torn end.
NX, NY = 58, 18 * COUNT
CELL = WIDTH * PITCH * COUNT / (NX * NY)
Y, X = np.meshgrid(
    (np.arange(NY) + 0.5) / NY, (np.arange(NX) + 0.5) / NX, indexing="ij"
)
LOCAL = np.stack(((X - 0.5) * WIDTH, ((Y * COUNT) % 1 - 0.5) * PITCH), axis=-1)
PANEL = np.arange(NY) * COUNT // NY


class PaperWater:
    skin = THICK / 2
    name = "receipt"

    def __init__(self, d):
        self.d = d
        self.ids = np.array([d.body(n).id for n in NAMES])
        self.folds = [d.model.joint(f"fold{k}").id for k in range(COUNT) if k != HALF]
        # Estimated uptake is 0.7 g/g, lower than the loose linen weave.
        self.capacity = 0.7 * MASS / (1000 * NX * NY)
        self.water = np.zeros_like(X)
        self.rinse = np.zeros_like(X)
        self.peak = np.zeros_like(X)
        self.damp = np.zeros_like(X)
        self.rinse_vapor = 0.0
        self.active = False
        rng = np.random.default_rng(5532)
        self.rates = [
            rng.uniform(0.055, 0.102, (NY - 1, NX)),
            rng.uniform(0.023, 0.058, (NY, NX - 1)),
        ]
        self.front = 1.0 + 2.4 * (
            np.pad(self.rates[0], ((0, 1), (0, 0)), mode="edge") - 0.0785
        )
        self.load = np.zeros(COUNT)
        self.sync()

    def history(self, level, seed, boards):
        """An earlier cup footprint can cross an edge of the dry receipt."""
        rng = np.random.default_rng([seed, 815])
        if rng.random() >= {"tidy": 0.0, "slight": 0.17, "busy": 0.43}[level]:
            return
        radius = rng.uniform(0.026, 0.037)
        cx = rng.choice([-1, 1]) * rng.uniform(0.021, 0.041)
        cy = rng.uniform(-0.059, 0.059)
        phase = rng.uniform(0, 2 * np.pi)
        fibre = rng.uniform(-1, 1, X.shape)
        width = rng.uniform(0.0016, 0.0031)

        def imprint(u, v, noise):
            x, y = u - cx, v - cy
            theta = np.arctan2(y, x)
            distance = np.hypot(x, y) - radius + 0.00035 * noise
            contact = np.clip(
                0.55
                + 0.45 * np.sin(3 * theta + phase)
                + 0.2 * np.sin(11 * theta)
                + 0.22 * noise,
                0,
                1,
            )
            return contact * np.exp(-((distance / width) ** 2))

        self.damp[:] = self.capacity * imprint(
            (X - 0.5) * WIDTH, (Y - 0.5) * PITCH * COUNT, fibre
        )
        if rng.random() >= 0.72:
            return
        strength = rng.uniform(0.21, 0.53)
        self.peak[:] = self.damp * strength

        # Project once at reset. The uncovered arc stays on the supporting
        # board if someone subsequently lifts or slides the receipt away.
        import book_film

        root = self.ids[HALF]
        center = self.d.xpos[root]
        axes = self.d.xmat[root].reshape(3, 3)
        for b in boards:
            local = (center - b.center) @ b.rot
            if (
                abs(local[2] - book_film.BASE) > 0.001
                or (abs(local[:2]) > book_film.HALF).any()
            ):
                continue
            basis = b.rot.T @ axes
            x, y = book_film.X - local[0], book_film.Y - local[1]
            u = x * basis[0, 0] + y * basis[1, 0]
            v = x * basis[0, 1] + y * basis[1, 1]
            exposed = (abs(u) > WIDTH / 2) | (abs(v) > PITCH * COUNT / 2)
            b.mark[:] = exposed * strength * imprint(u, v, rng.uniform(-1, 1, u.shape))
            break

    def sync(self):
        # Per-panel forces and softening are evaluated from material space.
        wet = self.water.reshape(COUNT, -1).mean(axis=1) / self.capacity
        self.load[:] = self.water.reshape(COUNT, -1).sum(axis=1) * 1000
        self.d.model.jnt_stiffness[self.folds] = STIFFNESS * (
            1.0 - 0.62 * 0.5 * (wet[1:] + wet[:-1])
        )

    def apply(self, m, d):
        if not self.active:
            return
        for i, bid in enumerate(self.ids):
            if self.load[i] > 0:
                mj.mj_applyFT(
                    m,
                    d,
                    m.opt.gravity * self.load[i],
                    np.zeros(3),
                    d.xipos[bid],
                    bid,
                    d.qfrc_applied,
                )

    def bounds(self):
        centers = self.d.xpos[self.ids]
        return centers.min(0) - 0.034, centers.max(0) + 0.034

    def positions(self):
        # Preserve disconnected layers of a folded sheet.
        axes = self.d.xmat[self.ids].reshape(COUNT, 3, 3)
        return (
            self.d.xpos[self.ids][PANEL, None]
            + np.einsum("ijk,ilk->ijl", LOCAL, axes[PANEL, :, :2])
        ).reshape(-1, 3)

    def crossing(self, p, q):
        centers = self.d.xpos[self.ids]
        if np.any(np.maximum(p, q) < centers.min(0) - 0.032) or np.any(
            np.minimum(p, q) > centers.max(0) + 0.032
        ):
            return None
        axes = self.d.xmat[self.ids].reshape(COUNT, 3, 3)
        a = np.einsum("ij,ijk->ik", p - centers, axes)
        ray = (q - p) @ axes
        depth = np.sign(a[:, 2]) * self.skin
        t = np.divide(
            depth - a[:, 2],
            ray[:, 2],
            out=np.full(COUNT, -1.0),
            where=abs(ray[:, 2]) > 1e-12,
        )
        t[abs(a[:, 2]) < self.skin] = 0.0
        x, y = (a[:, :2] + t[:, None] * ray[:, :2]).T
        valid = (t >= 0) & (t <= 1) & (abs(x) <= WIDTH / 2) & (abs(y) <= PITCH / 2)
        if not valid.any():
            return None
        k = np.argmin(np.where(valid, t, np.inf))
        return t[k], np.array([x[k] / WIDTH + 0.5, (k + 0.5 + y[k] / PITCH) / COUNT])

    def take(self, where, volume, clear=False):
        r = np.clip(np.sqrt(volume / (np.pi * 0.00011)), 0.002, 0.016)
        dist = ((X - where[0]) * WIDTH) ** 2 + ((Y - where[1]) * PITCH * COUNT) ** 2
        # Fibres interrupt the spreading front at millimetre scales.
        demand = np.maximum(0, self.capacity - self.water) * np.maximum(
            0, 1 - dist / (r * r * self.front)
        )
        space = demand.sum()
        if space <= 0:
            return volume
        demand *= min(1.0, volume / space)
        self.water += demand
        if clear:
            self.rinse += demand
        self.active = True
        return max(0.0, volume - space)

    def mop(self, pools, clear=False):
        if not pools:
            return 0.0
        lo, hi = self.bounds()
        points = None
        taken = 0.0
        for pool in pools:
            if (pool[:3] + pool[4] < lo).any() or (pool[:3] - pool[4] > hi).any():
                continue
            if points is None:
                points = self.positions()
            delta = points - pool[:3]
            depth = min(0.003, pool[3] / (np.pi * pool[4] ** 2))
            hit = (delta[:, 2] >= -0.00025) & (
                delta[:, 2] < depth + self.skin + 0.00015
            )
            hit &= np.einsum("ij,ij->i", delta[:, :2], delta[:, :2]) <= pool[4] ** 2
            want = 0.18 * np.maximum(0, self.capacity - self.water.ravel()[hit])
            total = want.sum()
            if total <= 0:
                continue
            want *= min(1.0, pool[3] / total)
            self.water.ravel()[hit] += want
            if clear:
                self.rinse.ravel()[hit] += want
            self.active = True
            taken += min(total, pool[3])
            pool[3] = max(0.0, pool[3] - total)
        pools[:] = [p for p in pools if p[3] > 0]
        return taken

    def wick(self):
        if not self.active:
            return
        # The same convex exchange moves both tracers. No diffusion through
        # air between folds and no cell can exceed its storage capacity.
        for layer in (self.water, self.rinse):
            if layer is self.rinse and not layer.any():
                continue
            for axis, rate in enumerate(self.rates):
                flux = rate * np.diff(layer, axis=axis)
                field = layer.T if axis else layer
                transfer = flux.T if axis else flux
                field[:-1] += transfer
                field[1:] -= transfer
        np.maximum(self.peak, self.water - self.rinse, out=self.peak)
        np.maximum(self.damp, self.water, out=self.damp)
        self.sync()

    def dry(self, depth):
        if not self.active:
            return 0.0
        old = self.water.sum()
        clear = self.rinse.sum()
        end = np.maximum(
            0.0,
            np.sqrt(self.water / self.capacity) - 0.5 * depth * CELL / self.capacity,
        )
        remaining = self.capacity * end**2
        self.rinse[:] = (self.rinse / np.maximum(self.water, 1.0e-30)) * remaining
        self.rinse_vapor += clear - self.rinse.sum()
        self.water[:] = remaining
        self.active = bool(remaining.any())
        self.sync()
        return old - remaining.sum()

    def texture(self):
        return (
            np.stack((self.water, self.peak, self.damp), axis=-1)[::-1] / self.capacity
        ).astype("f")

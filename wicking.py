"""Water retained in deforming household linens. All volumes are in cubic metres."""

import numpy as np

from drying import FLUX

SIZE = 64
SPAN = np.array([0.202, 0.224])
UV = (np.arange(SIZE) + 0.5) / SIZE
GRID = np.stack(np.meshgrid(UV, UV), axis=-1)


class Wicking:
    def __init__(self, piece):
        self.piece = piece
        self.span = (
            np.ptp(piece.rest[:, :2], axis=0).astype(float)
            if piece.name == "towel"
            else SPAN
        )
        self.water = np.zeros((SIZE, SIZE))
        # Rinse is the clear fraction of total pore water. It contributes
        # to mass and saturation but leaves no tannin after evaporation.
        self.rinse = np.zeros_like(self.water)
        self.rinse_vapor = 0.0
        # Estimated saturation is 1.8 g water per gram of dry fabric.
        self.capacity = piece.dry_mass * 1.8 / 1000 / self.water.size
        self.peak = np.zeros_like(self.water)
        self.active = False
        # Warp and weft bundles have different permeabilities. Keep the
        # variation fixed to material coordinates even when the cloth folds.
        rng = np.random.default_rng(51)
        self.rates = [
            rate
            * rng.uniform(0.55, 1.45, (1, SIZE))
            * rng.uniform(0.72, 1.28, (SIZE - 1, SIZE))
            for rate in np.array([0.087, 0.036]) * (SPAN[::-1] / self.span[::-1]) ** 2
        ]
        self.edge = rng.uniform(0.86, 1.14, (SIZE, SIZE))
        # Same triangle diagonal as the particle grid. Transfer absorbed
        # mass back to those particles with the same barycentric weights.
        xy = GRID.reshape(-1, 2) * (piece.n - 1)
        x, y = xy.astype(int).T
        a, b = (xy % 1).T
        left = y * piece.n + x
        self.indices = np.stack(
            (left, left + piece.n + 1, left + np.where(a > b, 1, piece.n)), axis=1
        )
        self.weights = np.stack(
            (1 - np.maximum(a, b), np.minimum(a, b), abs(a - b)), axis=1
        )
        self.node_area = np.bincount(self.indices.ravel(), weights=self.weights.ravel())
        self.node_uv = np.stack(
            np.meshgrid(*[np.linspace(0, 1, piece.n)] * 2), axis=-1
        ).reshape(-1, 2)

    @property
    def skin(self):
        return self.piece.skin

    def bounds(self):
        return self.piece.p.min(0), self.piece.p.max(0)

    def positions(self):
        return np.einsum("ijk,ij->ik", self.piece.p[self.indices], self.weights)

    def crossing(self, p, q):
        """First crossing along a falling stream, on either side of the fabric."""
        cloth = self.piece
        if (np.minimum(p, q) > cloth.p.max(0)).any() or (
            np.maximum(p, q) < cloth.p.min(0)
        ).any():
            return None
        t, ids, w = cloth.intersection(p, q - p)
        if t > 1:
            return None
        return t, w @ self.node_uv[ids]

    def absorb(self, p, q, volume):
        hit = self.crossing(p, q)
        if hit is None:
            return volume, None
        t, where = hit
        return self.take(where, volume), p + (q - p) * t

    def take(self, where, volume, clear=False):
        distance = np.sum(((GRID - where) * self.span) ** 2, axis=2)
        # Capillary entry around the impact point, with finite storage.
        radius = np.clip(np.sqrt(volume / (np.pi * 0.018)), 0.004, 0.018)
        free = self.capacity - self.water
        take = free * np.maximum(0, 1 - distance / (2.8 * radius) ** 2)
        available = take.sum()
        if available > 0:
            take *= min(1.0, volume / available)
            self.water += take
            if clear:
                self.rinse += take
            self.active = True
            volume = max(0.0, volume - available)
        return volume

    def mop(self, pools, *, clear=False, positions=None):
        """Conserve the separate rinse tracer when lifting surface water."""
        taken = 0.0
        if positions is None:
            positions = self.positions()
        for pool in pools:
            dz = positions[:, 2] - pool[2]
            touches = (dz >= -0.0005) & (dz < self.piece.skin + 0.0016)
            if not touches.any():
                continue
            dx = positions[:, :2] - pool[:2]
            touches &= np.einsum("ij,ij->i", dx, dx) < pool[4] ** 2 * self.edge.ravel()
            if not touches.any():
                continue
            uptake = (self.capacity - self.water.ravel()[touches]) * 0.115
            total = uptake.sum()
            if total > 0:
                uptake *= min(1.0, pool[3] / total)
                if clear:
                    self.rinse.ravel()[touches] += uptake
                taken += uptake.sum()
                self.water.ravel()[touches] += uptake
                pool[3] = max(0.0, pool[3] - total)
                self.active = True
        pools[:] = [p for p in pools if p[3] > 0]
        return taken

    def wick(self, pools):
        if not self.active and not pools:
            return
        positions = None
        if pools or self.piece.name == "towel":
            # Only material touching a wet support can mop up its contents.
            positions = self.positions()
            if pools:
                self.mop(pools, positions=positions)
        if not self.active:
            return
        # Conservative flux between neighbouring yarns. A transverse fold
        # never creates a shortcut between unrelated points in the weave.
        s = self.water
        # On the hanging hem, allow mobile water to migrate downhill.
        # Bound each exchange by source water and destination pore space.
        z = positions[:, 2].reshape(s.shape) if self.piece.name == "towel" else None
        clear = self.rinse.any()
        for axis, (direction, rate) in enumerate(
            zip((s, s.T), self.rates, strict=True)
        ):
            flux = rate * (direction[1:] - direction[:-1])
            if clear:
                tracer = self.rinse.T if axis else self.rinse
                transfer = rate * (tracer[1:] - tracer[:-1])
            if z is not None:
                dz = np.diff(z.T if axis else z, axis=0)
                slope = np.clip(dz * SIZE / self.span[1 - axis], -1, 1)
                lo, hi = direction[:-1], direction[1:]
                source = np.where(slope > 0, hi, lo)
                free = self.capacity - np.where(slope > 0, lo, hi)
                downhill = (
                    0.075
                    * slope
                    * np.minimum(source, free)
                    * (source / self.capacity) ** 2
                )
                flux += downhill
                if clear:
                    concentration = np.where(
                        slope > 0, tracer[1:], tracer[:-1]
                    ) / np.maximum(source, 1e-30)
                    transfer += downhill * concentration
            if clear:
                tracer[:-1] += transfer
                tracer[1:] -= transfer
            direction[:-1] += flux
            direction[1:] -= flux
        np.maximum(self.peak, s - self.rinse, out=self.peak)
        self.update_load()

    def squeeze(self, tea, d):
        """Express liquid from saturated yarns under both jaws at 50 Hz."""
        if not self.active:
            return
        grip = tea.pinch
        tips = grip.points(d)[grip.hand]
        ids = grip.tips[grip.hand]
        gap = np.linalg.norm(tips[1] - tips[0])
        _, force = grip.compression(self.piece, ids, gap)
        if force <= 0:
            return
        # An empirical compression curve leaves bound water in the weave.
        collapse = 0.79 * force / (force + 0.60)
        water = self.water.ravel()
        wet = np.flatnonzero(water > self.capacity * (1.0 - collapse))
        if not wet.size:
            return
        index = self.indices[wet]
        weights = self.weights[wet]
        pos = np.einsum("ijk,ij->ik", self.piece.p[index], weights)
        distance = grip.tip_distance(d, ids, tips, pos)
        contact = np.clip(
            1.0 - np.maximum(distance, 0.0) / (self.piece.skin + 0.001), 0.0, 1.0
        )
        capacity = self.capacity * (1.0 - collapse * contact)
        excess = np.maximum(0.0, water[wet] - capacity)
        # Capillary retention: sub-drop surplus remains in the fabric.
        volume = excess.sum()
        if volume < 3e-9:
            return
        # Limit discharge per tick and detach near the lowest wet yarn.
        take = excess * min(0.46, 25e-9 / volume)
        rinse = self.rinse.ravel()
        clear = take * np.clip(rinse[wet] / water[wet], 0.0, 1.0)
        water[wet] -= take
        rinse[wet] -= clear
        self.update_load()
        lower = np.flatnonzero(take > 0.12 * take.max())
        j = lower[pos[lower, 2].argmin()]
        origin = pos[j].copy()
        origin[2] -= min(0.002, self.piece.skin)
        previous = weights[j] @ self.piece.prev[index[j]]
        # Textile Verlet positions are separated by a 5 ms substep.
        velocity = np.clip((pos[j] - previous) / 0.005, -1.5, 1.5)
        velocity[2] -= 0.09
        parts = np.array([(take - clear).sum(), clear.sum()])
        tea.expressed += parts
        uv = GRID.reshape(-1, 2)[wet[j]]
        for amount, kind in zip(parts, ("tea", "rinse"), strict=True):
            if amount > 0:
                tea.emit(
                    origin, velocity, amount, ("squeeze", self.piece.name, *uv, kind)
                )

    def dry(self, depth):
        """Each material cell dries from the exposed side. Keep its stain."""
        seconds = depth / FLUX
        if not self.active:
            self.piece.relax(seconds)
            return 0.0
        # At low saturation evaporation slows as moisture retreats into fibres.
        # Integrate ds/dt proportional to -sqrt(s) without negative volumes.
        total = self.water.sum()
        cell_area = self.span.prod() / self.water.size
        clear = self.rinse.sum()
        if clear:
            concentration = self.rinse / np.maximum(self.water, 1e-30)
        root = np.sqrt(self.water / self.capacity)
        rate = 0.5 * FLUX * cell_area / self.capacity
        end = np.maximum(0.0, root - 0.5 * depth * cell_area / self.capacity)
        if self.piece.lasting_bend is not None and self.piece.grab < 0:
            # The square root of saturation is linear until the cell is dry.
            # Integrate its square exactly and project into material space.
            duration = np.minimum(seconds, root / rate)
            integral = duration * (root * root + root * end + end * end) / 3
            exposure = (
                np.bincount(
                    self.indices.ravel(),
                    weights=(self.weights * integral.reshape(-1, 1)).ravel(),
                )
                / self.node_area
            )
            self.piece.relax(seconds, exposure.reshape(self.piece.n, self.piece.n, 1))
        self.water[:] = self.capacity * end**2
        remaining = self.water.sum()
        if clear:
            self.rinse[:] = self.water * concentration
            self.rinse_vapor += clear - self.rinse.sum()
        if remaining == 0:
            self.active = False
            self.piece.node_mass = None
            self.piece.mass = self.piece.dry_mass
        else:
            self.update_load()
        return total - remaining

    def update_load(self):
        s = self.water
        piece = self.piece
        extra = (
            np.bincount(
                self.indices.ravel(),
                weights=(self.weights * s.reshape(-1, 1)).ravel(),
                minlength=len(piece.p),
            )
            * 1000
        )
        piece.node_mass = np.ascontiguousarray(
            extra + piece.dry_mass / len(piece.p), "f"
        )
        piece.mass = piece.dry_mass + extra.sum()

    def texture(self):
        return (
            np.stack((self.water, self.peak, self.rinse), axis=-1).astype("f")
            / self.capacity
        )


def spill(env, controls):
    """Stage an accidental pour with an external hand before the robot moves."""
    d = env.d
    cup = env.m.body("cup").id
    start = d.xpos[cup].copy()
    aim = env.fabrics.items["napkin"].p.mean(0) + [-0.044, -0.142, 0.176]
    hold = d.ctrl.copy()

    def ease(t):
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    for tick in range(154):
        point = start + (aim - start) * (
            ease((tick - 12) / 32) - ease((tick - 91) / 33)
        )
        point[2] = start[2] + (aim[2] - start[2]) * (
            ease(tick / 24) - ease((tick - 120) / 27)
        )
        angle = 0.635 * (ease((tick - 49) / 18) - ease((tick - 75) / 18))
        goal = np.array([0.0, np.sin(angle), np.cos(angle)])
        axis = d.xmat[cup].reshape(3, 3)[:, 2]
        torque = 0.34 * np.cross(axis, goal) - 0.026 * d.cvel[cup, :3]
        acc = (
            112 * (point - d.xpos[cup])
            - 19 * d.joint("free_cup").qvel[:3]
            + [0, 0, 9.81]
        )
        d.xfrc_applied[cup, :3] = env.m.body_mass[cup] * acc
        d.xfrc_applied[cup, 3:] = np.clip(torque, -0.19, 0.19)
        yield "spill", hold
    d.xfrc_applied[cup] = 0
    yield from controls
    # Let the wet folds settle under the last actuator target after release.
    final = d.ctrl.copy()
    for _ in range(27):
        yield "settle", final

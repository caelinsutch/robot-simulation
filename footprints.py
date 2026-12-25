"""Thin rinse-water films on two ceramic feet. SI units, separate from tea."""

from dataclasses import dataclass, field

import numpy as np

from drying import FLUX

LIMIT = 48
SECTORS = 64
# One row per fresh mark followed by four square tiles for older residue.
MAP_SIZE = (SECTORS, LIMIT + 4 * SECTORS)
ANGLE = np.arange(SECTORS) * (2 * np.pi / SECTORS)
CIRCLE = np.stack((np.cos(ANGLE), np.sin(ANGLE)), axis=1)


@dataclass
class Print:
    start: np.ndarray
    end: np.ndarray
    top: float
    radius: float
    axis: np.ndarray
    film: np.ndarray = field(default_factory=lambda: np.zeros(SECTORS))
    mineral: np.ndarray = field(default_factory=lambda: np.zeros(SECTORS))
    total: float = 0.0

    @property
    def water(self):
        return float(self.film.sum())

    def area(self):
        # Annular band swept along a short drag. Both arcs cross the surface.
        return 2 * np.pi * self.radius * 0.00285 + 4 * self.radius * np.linalg.norm(
            self.end - self.start
        )


class Footprints:
    def __init__(self, m, cups, level, layout, history):
        self.history = history
        self.clean = np.ones((4, SECTORS, SECTORS), "f")
        self.pads = None
        self.motion = {}
        self.absorbed = 0.0
        self.marks = []
        self.current = [None, None]
        self.previous = [None, None]
        self.radius = np.array([c.r for c in cups])
        self.bodies = [m.body(c.name).id for c in cups]
        self.foot = np.zeros(m.ngeom, np.int8)
        self.tops = np.zeros(m.ngeom)
        for j, c in enumerate(cups):
            for k in range(6):
                self.foot[m.geom(f"{c.name}_foot_{k}").id] = j + 1
        for name in (
            "worktop",
            "counter_left",
            "counter_right",
            "counter_front",
            "counter_back",
            "cooktop",
        ):
            g = m.geom(name)
            self.tops[g.id] = g.pos[2] + g.size[2]
        self.area = 2 * np.pi * 0.771 * self.radius * 0.062 * self.radius
        # A partly dried base after washing, independent of the mug contents.
        rng = np.random.default_rng([layout, 748])
        self.initial = self.area * rng.uniform(0.000072, 0.000129, 2)
        if level == "tidy":
            self.initial[:] = 0
        elif level == "slight":
            self.initial *= 0.54
        # Moisture clings in patches on the ceramic. Periodic smoothing
        # correlates neighbouring sectors without a seam at the handle.
        w = rng.normal(size=(len(cups), SECTORS))
        for _ in range(6):
            w = (np.roll(w, 1, 1) + 2 * w + np.roll(w, -1, 1)) * 0.25
        w = np.clip(1 + 1.25 * (w - w.mean(1, keepdims=True)), 0.015, 1.85)
        self.remaining = w * (self.initial / w.sum(1))[:, None]
        self.vapor = 0.0
        self.untracked = 0.0

    def step(self, d, dt):
        if not self.remaining.any():
            return
        # Only active solver contacts on a foot initiate transfer. Passing over a
        # surface, touching the handle or resting on a plate leaves no print.
        geom = d.contact.geom
        hits = self.foot[geom]
        pairs = np.flatnonzero(hits.any(axis=1) & (d.contact.efc_address >= 0))
        supports = np.zeros(2)
        for row in pairs:
            a, b = geom[row]
            if self.foot[b]:
                a, b = b, a
            if self.tops[b] and abs(d.contact.frame[row, 2]) > 0.98:
                supports[self.foot[a] - 1] = self.tops[b]
        for j, top in enumerate(supports):
            if not self.remaining[j].any():
                continue
            body = self.bodies[j]
            axis = d.xmat[body, 2::3]
            # Let an existing capillary bridge persist through tiny solver
            # separations on a sliding contact, up to the initial film depth.
            mark = self.current[j]
            separation = 0.0
            if not top and mark is not None:
                gap = d.xpos[body, 2] - 1.04 * self.radius[j] * axis[2] - mark.top
                # The centre can rise well above the film while the low
                # side still grazes the table as the mug rocks.
                separation = max(0.0, gap - mark.radius * np.linalg.norm(axis[:2]))
                if (
                    gap >= -self.initial[j] / self.area[j]
                    and separation < self.initial[j] / self.area[j]
                ):
                    top = mark.top
            if not top or axis[2] < 0.995:
                self.current[j] = self.previous[j] = None
                continue
            xy = d.xpos[body, :2] - 1.04 * self.radius[j] * axis[:2]
            prev = self.previous[j]
            if mark is None or mark.top != top or np.linalg.norm(xy - prev) > 0.022:
                prev = xy
                mark = None
            delta = np.linalg.norm(xy - prev)
            if (
                mark is None
                or np.linalg.norm(axis[:2] - mark.axis) > 0.009
                or (
                    np.linalg.norm(xy - mark.start)
                    > (0.0007 if mark.total > 1e-8 else 0.009)
                )
            ):
                if len(self.marks) >= LIMIT:
                    # Retire the least pronounced inactive residue first.
                    old = min(
                        (
                            p
                            for p in self.marks
                            if all(p is not q for q in self.current)
                        ),
                        key=lambda p: p.total,
                    )
                    self.untracked += old.water
                    self.marks = [p for p in self.marks if p is not old]
                mark = Print(prev, xy, top, 0.771 * self.radius[j], axis[:2].copy())
                self.current[j] = mark
                self.marks.append(mark)
            elif np.linalg.norm(xy - mark.start) > 0.0007:
                mark.end = xy
            self.previous[j] = xy
            # Rapid initial transfer, then saturation. Sliding exposes new dry wood.
            fraction = 1 - np.exp(-dt / 0.31 - delta / 0.061)
            capacity = max(0.0, self.initial[j] * 0.55 - mark.total)
            if capacity:
                self.transfer(
                    j, mark, d.xmat[body].reshape(3, 3), fraction, capacity, separation
                )

    def transfer(self, j, mark, rotation, fraction, capacity, separation=0.0):
        # Measure height relative to the lowest part of the tilted foot.
        # Only the lower arc can maintain a capillary bridge.
        gap = mark.radius * (CIRCLE @ rotation[2, :2] + np.linalg.norm(rotation[2, :2]))
        reach = np.clip((0.00046 - separation - gap) / 0.00041, 0.0, 1.0)
        amount = self.remaining[j] * (fraction * reach**2 * (3 - 2 * reach))
        total = amount.sum()
        if not total:
            return
        if total > capacity:
            amount *= capacity / total
        self.remaining[j] -= amount
        # Scatter body angles onto the fixed table. Fractional rotations
        # split each deposit across the two adjacent world sectors.
        xy = CIRCLE @ rotation[:2, :2].T
        arc = np.arctan2(xy[:, 1], xy[:, 0]) * (SECTORS / (2 * np.pi))
        left = np.floor(arc).astype(int)
        right = amount * (arc - left)
        deposited = np.bincount(left % SECTORS, amount - right, minlength=SECTORS)
        deposited += np.bincount((left + 1) % SECTORS, right, minlength=SECTORS)
        mark.film += deposited
        mark.mineral += deposited
        mark.total += deposited.sum()
        if self.remaining[j].sum() < 1e-12:
            self.untracked += self.remaining[j].sum()
            self.remaining[j].fill(0.0)

    def dry(self, seconds):
        loss = np.minimum(self.remaining, self.area[:, None] * seconds * FLUX / SECTORS)
        self.remaining -= loss
        self.vapor += loss.sum()
        for p in self.marks:
            if p.water:
                loss = np.minimum(p.film, p.area() * seconds * FLUX / SECTORS)
                p.film -= loss
                self.vapor += loss.sum()

    def shader(self):
        data = np.zeros((LIMIT, 2, 4), "f")
        for row, p in zip(data, self.marks):
            row[0] = [*p.start, *p.end]
            row[1] = [p.top, p.radius, p.water / p.area(), p.total / p.area()]
        return data

    def texture(self):
        data = np.zeros((*MAP_SIZE[::-1], 2), "f")
        for j, p in enumerate(self.marks):
            data[j, :, 0] = p.film * SECTORS / p.area()
            data[j, :, 1] = p.mineral * SECTORS / p.area()
        data[LIMIT:, :, 0] = self.clean.reshape(-1, SECTORS)
        if self.pads is not None:
            data[LIMIT:, :, 1] = self.pads.trail.reshape(-1, SECTORS)
        return data

    def wipe(self, cloth):
        """Sample the deformed lower face in material coordinates at 50 Hz."""
        if not self.initial.any():
            return
        piece = cloth.piece
        prev = self.motion.get(piece.name)
        self.motion[piece.name] = piece.p.copy()
        lo = piece.p.min(0)
        hi = piece.p.max(0)
        for top, first in ((0.74, 0), (0.94, 2), (0.964, 4)):
            thickness = 0.0018 if top == 0.74 and piece.name == "napkin" else piece.skin
            if lo[2] > top + thickness + 0.00065 or hi[2] < top - 0.0005:
                continue

            def near(q, margin):
                return (
                    lo[0] - margin < q[0] < hi[0] + margin
                    and lo[1] - margin < q[1] < hi[1] + margin
                )

            fresh = [
                p
                for p in self.marks
                if abs(p.top - top) < 0.001 and near(p.start, 0.065)
            ]
            older = [
                j
                for j in range(first, min(first + 2, len(self.history)))
                if self.history[j, 3] and near(self.history[j], 0.121)
            ]
            if not fresh and not older:
                continue
            # Interpolate first, then test height. A lifted fold must leave
            # the part underneath it intact, even inside the cloth bounds.
            node = piece.p[cloth.indices]
            pos = np.einsum("ijk,ij->ik", node, cloth.weights)
            dz = pos[:, 2] - top
            ids = np.flatnonzero((dz >= -0.0005) & (dz <= thickness + 0.00065))
            if not ids.size:
                continue
            xy = pos[ids, :2]
            slide = np.zeros(len(ids))
            if prev is not None:
                old = np.einsum(
                    "ijk,ij->ik", prev[cloth.indices[ids]], cloth.weights[ids]
                )
                travel = np.linalg.norm(xy - old[:, :2], axis=1)
                moving = (old[:, 2] < top + thickness + 0.00065) & (travel < 0.035)
                slide = np.where(moving, np.maximum(0, travel - 0.00012), 0.0)
            damp = np.minimum(1.0, cloth.water.ravel()[ids] / cloth.capacity * 12)
            # Dry mineral haze takes repeated strokes, faster with damp yarns.
            scrub = slide * (11 + 56 * damp)
            for p in fresh:
                center = (p.start + p.end) * 0.5
                v = xy - center
                band = np.abs(np.linalg.norm(v, axis=1) - p.radius)
                close = np.flatnonzero(
                    band < 0.0043 + 0.5 * np.linalg.norm(p.end - p.start)
                )
                if not close.size:
                    continue
                # Nearest yarn at each point of the foot, including folds.
                delta = v[close, None, :] - p.radius * CIRCLE[None, :, :]
                d2 = np.einsum("ijk,ijk->ij", delta, delta)
                k = d2.argmin(axis=0)
                hit = np.flatnonzero(
                    d2[k, np.arange(SECTORS)]
                    < (0.0043 + 0.5 * np.linalg.norm(p.end - p.start)) ** 2
                )
                if not hit.size:
                    continue
                selected = close[k[hit]]
                cells = ids[selected]
                # Split the available pore space among all touching sectors.
                free = np.maximum(0, cloth.capacity - cloth.water.ravel()[cells])
                free /= np.bincount(cells)[cells]
                uptake = np.minimum(p.film[hit] * 0.42, free)
                if uptake.any():
                    np.add.at(cloth.water.ravel(), cells, uptake)
                    np.add.at(cloth.rinse.ravel(), cells, uptake)
                    cloth.active = True
                    self.absorbed += uptake.sum()
                    p.film[hit] -= uptake
                    p.mineral[hit] -= uptake * 0.91
                p.mineral[hit] = p.film[hit] + (p.mineral[hit] - p.film[hit]) * np.exp(
                    -scrub[selected]
                )
            if not scrub.any():
                continue
            for j in older:
                # Each history tile covers 24 cm, including nearby drips.
                uv = (xy - self.history[j, :2]) * (SECTORS / 0.24) + SECTORS / 2 - 0.5
                x, y = np.floor(uv).astype(int).T
                weight = np.zeros_like(self.clean[j])
                for i in (0, 1):
                    for k in (0, 1):
                        a, b = x + i, y + k
                        ok = (a >= 0) & (b >= 0) & (a < SECTORS) & (b < SECTORS)
                        amount = (
                            scrub * (1 - abs(uv[:, 0] - a)) * (1 - abs(uv[:, 1] - b))
                        )
                        np.add.at(weight, (b[ok], a[ok]), amount[ok])
                remaining = np.exp(-np.minimum(weight, 1.0))
                self.clean[j] *= remaining
                if self.pads is not None:
                    self.pads.trail[j] *= remaining

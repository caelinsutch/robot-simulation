"""Reduced free surface and ballistic outflow for the two open cups (SI)."""

import numpy as np

import block_water
import book_film
from drying import Drying
from mug_rinse import Rinse
from runoff import discharge, falling_mesh

DT = 0.02
UP = np.array([0.0, 0.0, 1.0])
ANGLE = np.arange(64) * np.pi / 32
CIRCLE = np.column_stack([np.cos(ANGLE), np.sin(ANGLE)])
# Integrate circular cross-sections of the tapered interior along its axis.
Z = np.linspace(0.25, 2.08, 97)
R = 0.87 + 0.04 * (Z - 0.25) / 1.83
WEIGHTS = R**2
WEIGHTS[[0, -1]] *= 0.5
WEIGHTS /= WEIGHTS.sum()
MAX_POOLS = 32


def is_rinse(name):
    return isinstance(name, tuple) and name[-1] == "rinse"


def unit(v):
    return v / max(1e-10, np.linalg.norm(v))


def fraction(level, axis):
    """Volume under a plane, as a fraction of the inside of the cup."""
    if abs(axis) > 0.999999:
        depth = np.clip(level * np.sign(axis) - 0.25, 0, 1.83)
        r = 0.87 + depth * 0.04 / 1.83
        fill = (
            depth
            * (0.87**2 + 0.87 * r + r * r)
            / (1.83 * (0.87**2 + 0.87 * 0.91 + 0.91**2))
        )
        return fill if axis > 0 else 1 - fill
    x = np.clip((level - Z * axis) / (R * np.sqrt(1 - axis**2)), -1, 1)
    return WEIGHTS @ (np.arccos(-x) + x * np.sqrt(1 - x * x)) / np.pi


def polygon(points, normal):
    center = points.mean(axis=0)
    x = unit(points[0] - center)
    y = np.cross(normal, x)
    angle = np.arctan2((points - center) @ y, (points - center) @ x)
    pts = points[angle.argsort()]
    v = np.zeros((len(pts), 3, 8), "f")
    v[:, 0, :3] = center
    v[:, 1, :3] = pts
    v[:, 2, :3] = np.roll(pts, -1, axis=0)
    v[:, :, 3:6] = normal
    v[:, 1:, 6] = 0.9
    return v.reshape(-1, 8)


# Normalized ring radii. Linear triangles integrate to their vertex mean.
RADII = np.array([0, 0.65, 0.79, 0.875, 0.93, 0.962, 0.984, 1.0])


def capillary_grid(radii=RADII):
    ids = np.arange(64)
    next_id = np.roll(ids, -1)
    faces = [np.stack((np.zeros(64, int), ids + 64, next_id + 64), axis=1)]
    for k in range(1, len(radii) - 1):
        a, b = ids + 64 * k, next_id + 64 * k
        faces.extend(
            [np.stack((a, a + 64, b), axis=1), np.stack((b, a + 64, b + 64), axis=1)]
        )
    return np.vstack(faces).ravel()


GRID = capillary_grid()
WAVE_RADII = np.r_[np.linspace(0, 0.42, 5), np.linspace(0.45, 1, 30)]
WAVE_GRID = capillary_grid(WAVE_RADII)


def meniscus(edge, normal, clearance, wave=None, mug=None):
    """Small-slope capillary rise with a compensating depression in the center."""
    radii, grid = (WAVE_RADII, WAVE_GRID) if wave else (RADII, GRID)
    center = edge.mean(axis=0)
    radial = edge - center
    radius = np.linalg.norm(radial, axis=1).mean()
    # Fade the rise as the free surface reaches the floor or crosses the lip.
    rise = min(0.00195, clearance * 0.44)
    profile = np.exp((radii - 1) * radius / 0.00272)
    # Area fraction for each annulus, with linear interpolation over triangles.
    a, b = radii[:-1], radii[1:]
    mean = (
        (b - a) * ((2 * a + b) * profile[:-1] + (a + 2 * b) * profile[1:])
    ).sum() / 3
    delta = (profile - mean) * rise
    slope = profile * rise / 0.00272
    rings = np.empty((len(radii), 64, 8), "f")
    rings[:, :, :3] = (
        center + radial * radii[:, None, None] + normal * delta[:, None, None]
    )
    tangent = radial / np.linalg.norm(radial, axis=1)[:, None]
    normals = normal - tangent * slope[:, None, None]
    rings[:, :, 3:6] = normals / np.linalg.norm(normals, axis=2, keepdims=True)
    rings[:, :, 6] = radii[:, None] * 0.9
    rings[:, :, 7] = 0
    if wave:
        wave.deform(rings, grid, normal, mug, clearance)
    return rings.reshape(-1, 8)[grid]


class Cup:
    def __init__(self, name, radius, d, serving=1.0):
        self.name = name
        self.displaced = 0.0
        self.block_water = None
        self.wave = None
        self.clear = 0.0
        self.rinse = Rinse()
        self.r = radius
        self.capacity = np.pi * 1.83 * radius**3 * (0.87**2 + 0.87 * 0.91 + 0.91**2) / 3
        self.initial = self.volume = self.capacity * fraction(1.73, 1.0) * serving
        self.vel = np.zeros(3)
        self.normal = UP.copy()
        self.rate = np.zeros(3)
        self.pos = d.body(name).xpos.copy()
        self.crest = None
        self.render_pose = d.body(name).xpos.copy()
        self.level = 1.73 if serving == 1 else self.solve_level(1.0)
        self.water = self.surface(d)

    def solve_level(self, cos, solid=None, previous=0.0):
        left, right = -2.4, 2.4
        for _ in range(22 if solid else 16):
            mid = (left + right) * 0.5
            occupied = solid.volume(mid) if solid else 0.0
            if fraction(mid, cos) * self.capacity < self.volume + self.displaced - previous + occupied:
                left = mid
            else:
                right = mid
        return (left + right) * 0.5

    def surface(self, d):
        if self.volume < 1e-9:
            return np.empty((0, 8), "f")
        body = d.body(self.name)
        rot = body.xmat.reshape(3, 3)
        center = body.xpos - self.r * 1.045 * rot[:, 2]
        low = np.c_[CIRCLE * 0.873, np.full(64, 0.25)]
        high = np.c_[CIRCLE * 0.913, np.full(64, 2.08)]
        a = np.vstack((low, high, low))
        b = np.vstack((np.roll(low, 1, 0), np.roll(high, 1, 0), high))
        n = rot.T @ self.normal
        da, db = a @ n - self.level, b @ n - self.level
        hit = (da < 0) != (db < 0)
        if hit.sum() < 3:
            return (
                polygon(high @ rot.T * self.r + center, rot[:, 2])
                if da.max() < 0
                else np.empty((0, 8), "f")
            )
        points = a[hit] + (b - a)[hit] * (da[hit] / (da - db)[hit])[:, None]
        world = points @ rot.T * self.r + center
        if hit[-64:].all():
            clearance = (
                min(points[:, 2].min() - 0.25, 2.08 - points[:, 2].max()) * self.r
            )
            return meniscus(world, self.normal, clearance, self.wave, body)
        face = polygon(world, self.normal)
        # The flooded portion of the opening also has an exposed surface.
        cap = high[high @ n <= self.level]
        if len(cap):
            rim = np.vstack((cap, points[points[:, 2] > 2.07999]))
            if len(rim) >= 3:
                sheet = polygon(rim @ rot.T * self.r + center, rot[:, 2])
                # Round the crest as the free surface turns over the lip.
                depth = np.maximum(
                    0, self.level * self.r - (sheet[:, :3] - center) @ self.normal
                )
                span = max(0.0001, depth.max())
                f = (depth / span)[:, None]
                sheet[:, :3] += rot[:, 2] * np.minimum(0.014, span * 0.56) * f * (2 - f)
                sheet[:, 3:6] = (1 - f) * self.normal + f * rot[:, 2]
                sheet[:, 6] = 0.66 * f[:, 0]
                face[
                    abs((face[:, :3] - center) @ rot[:, 2] - 2.08 * self.r) < 0.00001, 6
                ] = 0.0
                face = np.vstack((face, sheet))
        return face

    def step(self, d, emit):
        self.crest = None
        previous = self.block_water[0] if self.block_water else 0.0
        self.block_water = None
        if self.wave:
            self.wave.age += DT
            if self.wave.age >= 0.52:
                self.wave = None
        if self.volume <= 0:
            self.wave = None
            self.water = np.empty((0, 8), "f")
            # Keep the reference velocity current for an empty mug being
            # moved to the faucet before the first parcel arrives.
            pos = d.body(self.name).xpos.copy()
            self.vel = (pos - self.pos) / DT
            self.pos = pos
            return
        body = d.body(self.name)
        rot = body.xmat.reshape(3, 3)
        axis = rot[:, 2]
        vel = (body.xpos - self.pos) / DT
        acc = (vel - self.vel) / DT
        self.vel = vel
        self.pos = body.xpos.copy()
        # First slosh mode, damped toward the apparent up direction.
        target = unit(UP * 9.81 + np.clip(acc, -12, 12))
        self.rate += DT * (360 * (target - self.normal) - 12 * self.rate)
        self.normal = unit(self.normal + DT * self.rate)
        self.rate -= self.normal * (self.rate @ self.normal)
        cos = float(np.clip(self.normal @ axis, -1, 1))
        solid = block_water.section(self, d)
        if (
            cos > 0.9999999
            and np.linalg.norm(vel) < 1e-5
            and np.linalg.norm(body.xpos - self.render_pose) < 1e-6
            and abs(self.level - 1.73) < 0.00005
            and not self.wave
            and len(self.water) == len(GRID)
            and not solid
            and not self.displaced
            and self.volume == self.initial
            and axis[2] > 0.9999999
        ):
            return
        self.render_pose = body.xpos.copy()
        sin = np.sqrt(max(0, 1 - cos * cos))
        lip = 2.08 * cos - 0.91 * sin
        self.level = self.solve_level(cos, solid)
        head = (self.level - lip) * self.r
        if head > 0:
            # Integrate the positive hydraulic head around the submerged arc.
            heights = np.maximum(head - self.r * 0.91 * sin * (1 + CIRCLE[:, 0]), 0)
            flow = (
                0.42
                * np.sqrt(19.62)
                * 2
                * np.pi
                * self.r
                * 0.91
                * np.mean(heights**1.5)
            )
            excess = max(
                0,
                self.volume + self.displaced
                + (solid.volume(lip) if solid else 0.0)
                - self.capacity * fraction(lip, cos),
            )
            amount = min(excess, flow * DT, self.volume)
            if self.volume - amount < 1e-9:
                amount = self.volume
            if amount > 0:
                outward = unit(axis * cos - self.normal) if sin > 1e-6 else rot[:, 0]
                offset = (
                    self.r * (1.065 * axis + 0.966 * outward)
                    + min(0.012, 0.45 * head) * axis
                )
                # The stream narrows over the rolled lip. Its first ring
                # reaches into the surface before the ballistic trajectory.
                self.crest = (
                    body.xpos
                    + offset
                    - min(0.012, head * 0.65) * outward
                    - 0.003 * axis
                )
                omega = rot @ d.joint("free_" + self.name).qvel[3:]
                speed = np.sqrt(19.62 * head)
                emit(
                    body.xpos + offset,
                    vel
                    + np.cross(omega, offset)
                    + speed * (0.64 * outward + 0.22 * axis),
                    amount,
                    self.name,
                )
                self.volume -= amount
                self.level = self.solve_level(cos, solid)
        if solid and self.volume > 0:
            self.block_water = solid.moments(self.level)
            if self.block_water:
                self.displaced += self.block_water[0]
                change = self.block_water[0] - previous
                if (
                    change > 12e-6
                    and cos > 0.96
                    and (not self.wave or self.wave.age > 0.16
                         or change > 12e-6 + self.wave.strength * 72e-6)
                ):
                    self.wave = block_water.EntryWave(d, body, change)
        self.water = self.surface(d)
        self.water[:, 7] = -self.clear


class Tea:
    def __init__(self, d, napkin=None, serving=1.0, towel=None, tray_serving=None):
        from wicking import Wicking

        self.linens = {
            piece.name: Wicking(piece)
            for piece in (napkin, towel)
            if piece is not None and piece.enabled
        }
        from paper_wet import PaperWater

        self.paper = PaperWater(d)
        self.block_finish = block_water.Finish()
        self.entry_air = np.zeros((2, 4), "f")
        self.absorbents = (*self.linens.values(), self.paper)
        self.cloth = self.linens.get("napkin")
        self.pinch = None
        self.expressed = np.zeros(2)
        if tray_serving is None:
            tray_serving = serving
        if not (0 <= serving <= 1 and 0 <= tray_serving <= 1):
            raise ValueError("serving must be between 0 and 1")
        self.cups = [
            Cup("cup", 0.046, d, serving),
            Cup("counter_cup", 0.044, d, tray_serving),
        ]
        self.air = []
        self.pools = []
        self.clear_pools = []
        self.drained = 0.0
        self.drying = Drying()
        from steel_wipe import SteelWipe
        from tray_flow import TrayFlow

        self.tray = TrayFlow(d)
        self.boards = [book_film.Board(d, k, side) for k in range(2) for side in (1, -1)]
        self.steel = SteelWipe()
        self.feet = None
        from faucet import Faucet
        from spoonful import Spoonful

        self.spoon = Spoonful()
        self.tap = Faucet()
        self.time = 0.0
        self.impacts = {}
        self.lips = {}
        self.ripples = np.zeros((10, 4), "f")
        self.splash_rng = np.random.default_rng(819)
        self.streaks = {}

    def emit(self, p, v, amount, name):
        self.air.append((p, v, amount, name, self.time))

    def deposit(self, point, volume, clear=False):
        pools = self.clear_pools if clear else self.pools
        distances = [
            np.linalg.norm(p[:3] - point) if p[2] == point[2] else np.inf for p in pools
        ]
        if (
            distances
            and (min(distances) < 0.024 or len(distances) >= MAX_POOLS)
            and min(distances) < np.inf
        ):
            pool = pools[np.argmin(distances)]
            pool[:2] += (point[:2] - pool[:2]) * volume / (pool[3] + volume)
            pool[3] += volume
        else:
            # If the first spill at a new height needs a slot, coalesce
            # two existing footprints on the same surface without losing tea.
            if len(pools) >= MAX_POOLS:
                _, i, j = min(
                    (np.linalg.norm(a[:2] - b[:2]), i, j)
                    for i, a in enumerate(pools)
                    for j, b in enumerate(pools[:i])
                    if a[2] == b[2]
                )
                merged = pools.pop(i)
                retained = pools[j]
                retained[:2] += (
                    (merged[:2] - retained[:2]) * merged[3] / (retained[3] + merged[3])
                )
                retained[3] += merged[3]
            pool = np.r_[point, volume, 0.001]
            pools.append(pool)
        if clear:
            # The impact patch cannot be narrower than a hemispherical
            # bead of this volume. A deep, 1 mm-wide spike would dry slowly.
            pool[4] = max(pool[4], (pool[3] * 1.5 / np.pi) ** (1 / 3))
        return pool

    def dry(self, seconds):
        """Advance evaporation and linen recovery, holding positions fixed."""
        self.drying.preview(self, seconds)

    def step(self, d, *, evaporation=True, foot_dt=DT):
        from spoonful import catch, droplet

        self.tray.pose(d)
        for board in self.boards:
            board.pose(d)
        self.time += DT
        self.impacts.clear()
        self.ripples[:, 3] *= 0.81
        air = self.air
        self.air = []
        impact_slot = 2
        landings = {}
        for p, v, amount, name, t in air:
            q = p + v * DT - UP * (4.905 * DT**2)
            if droplet(name):
                amount = catch(self.cups, d, p, q, amount, name[1])
                if not amount:
                    continue
            clear = is_rinse(name)
            support = None
            for h in (0.964, 0.94, 0.761, 0.74, 0.0):
                if q[2] <= h < p[2]:
                    point = p + (q - p) * ((h - p[2]) / (q[2] - p[2]))
                    x, y = point[:2]
                    point[2] = h
                    if h == 0.964 and 1.74 < x < 2.72 and 2.28 < y < 2.80:
                        pass
                    elif h == 0.94 and -1.85 < x < 3.15 and 2.22 < y < 2.94:
                        if -0.09 < x < 0.55 and 2.34 < y < 2.72:
                            continue
                    elif (
                        h == 0.761
                        and -0.09 < x < 0.55
                        and 2.34 < y < 2.72
                        or h == 0.74
                        and 0.54 < x < 1.28
                        and abs(y) < 0.78
                    ):
                        pass
                    elif h != 0:
                        continue
                    support = point
                    break
            # Clip the ray at the first solid surface. A towel curling under
            # the worktop cannot intercept a stream through stone.
            end = q if support is None else support
            tray_hit = self.tray.crossing(p, end)
            if tray_hit is not None:
                end = tray_hit[0]
            book_hit = book_film.crossing(self.boards, p, end)
            if book_hit is not None:
                end = book_hit[1]
            hits = []
            for cloth in self.absorbents:
                hit = cloth.crossing(p, end)
                if hit is not None:
                    # A drop forms on the outside of the compressed weave.
                    # Ignore intersections with that same small patch until
                    # it detaches, but let another hanging fold intercept it.
                    if (
                        isinstance(name, tuple)
                        and name[0] == "squeeze"
                        and cloth is not self.paper
                        and name[1] == cloth.piece.name
                        and np.linalg.norm((hit[1] - name[2:4]) * cloth.span) < .010
                    ):
                        continue
                    hits.append((*hit, cloth))
            for distance, where, cloth in sorted(hits, key=lambda hit: hit[0]):
                point = p + distance * (end - p)
                self.impacts[name] = (point, v, amount, name, t)
                left = cloth.take(where, amount, clear=clear)
                if clear:
                    self.tap.absorbed += amount - left
                amount = left
                if amount <= 0:
                    break
            if amount <= 0:
                continue
            if book_hit is not None:
                board, point, xy = book_hit
                self.impacts[name] = (point, v, amount, name, t)
                # Co-moving tea and water share a single impact footprint.
                amounts = landings.setdefault((board, *xy), np.zeros(2))
                amounts[int(clear)] += amount
                continue
            if tray_hit is not None:
                self.impacts[name] = (end, v, amount, name, t)
                self.tray.deposit(tray_hit[1], amount, clear)
                continue
            if support is not None:
                point = support
                if h == 0.761:
                    self.impacts[name] = (point, v, amount, name, t)
                    if clear:
                        amount = self.tap.splash(point, amount)
                        if impact_slot < len(self.ripples):
                            self.ripples[impact_slot] = [*point, min(1.0, amount * 3e6)]
                            impact_slot += 1
                        self.tap.drained += self.tap.basin.deposit(point, amount, True)
                    else:
                        self.drained += self.tap.basin.deposit(point, amount, False)
                    continue
                if isinstance(name, tuple):
                    # A small fraction of hard floor impacts ejects spray.
                    # Subtract the bead before adding the rest to the puddle.
                    if (
                        h == 0
                        and v[2] < -3.0
                        and amount > 5e-8
                        and self.splash_rng.random() < 0.048
                    ):
                        angle = self.splash_rng.uniform(0, 2 * np.pi)
                        eject = self.splash_rng.uniform(0.48, 0.92)
                        spray = np.array(
                            [
                                np.cos(angle) * eject,
                                np.sin(angle) * eject,
                                self.splash_rng.uniform(0.33, 0.83),
                            ]
                        )
                        bead = min(3.0e-8, amount * 0.12)
                        amount -= bead
                        self.emit(
                            point + UP * 0.0015,
                            spray,
                            bead,
                            ("spray", 0, "rinse") if clear else "spray",
                        )
                    if impact_slot < len(self.ripples):
                        self.ripples[impact_slot] = [*point, min(1.0, amount * 5e6)]
                        impact_slot += 1
                elif name != "spray":
                    self.ripples[int(name == "cup")] = [
                        *point,
                        min(1.0, amount * 1e6),
                    ]
                self.impacts[name] = (point, v, amount, name, t)
                self.deposit(point, amount, clear=clear)
            else:
                if q[2] < 0:
                    if clear:
                        self.tap.drained += amount
                    else:
                        self.drained += amount
                else:
                    self.air.append((q, v - UP * (9.81 * DT), amount, name, t))
        for (board, x, y), amounts in landings.items():
            board.land((x, y), amounts)
        self.spoon.step(d, self)
        self.spoon.immersion.update(d, self.cups, self.spoon)
        self.spoon.film.step(d, self)
        for index, cup in enumerate(self.cups):
            cup.step(d, self.emit)
            if cup.wave and cup.wave.age == 0:
                self.entry_air[index] = [
                    *cup.wave.origin[:2], self.time + self.drying.skipped, cup.wave.strength
                ]
            elif cup.volume < 1e-9:
                self.entry_air[index] = 0
            if cup.clear:
                cup.rinse.soak(cup, d.body(cup.name).xmat.reshape(3, 3), DT)
        self.block_finish.update(d, self.cups)
        for board in self.boards:
            board.step(self, d)
        self.tap.absorbed += self.tray.mop(self.absorbents)
        for cloth in self.linens.values():
            if self.feet is not None:
                self.feet.wipe(cloth)
                self.steel.step(d, cloth)
            if self.clear_pools:
                self.tap.absorbed += cloth.mop(self.clear_pools, clear=True)
            cloth.wick(self.pools)
            if self.pinch is not None and self.pinch.piece is cloth.piece:
                cloth.squeeze(self, d)
        self.tap.absorbed += self.paper.mop(self.clear_pools, clear=True)
        self.paper.mop(self.pools)
        self.paper.wick()
        for pool in self.pools + self.clear_pools:
            self.drying.spread(pool)

        self.lips.clear()
        self.lips.update(self.tap.rim_jets)
        self.tap.rim_jets.clear()
        self.tap.dishes.pour(self)
        self.tray.flow(self, d, DT)
        for key, point, normal, amount in discharge(self.clear_pools, DT, self.time):
            key = (*key, "rinse")
            v = normal * 0.095 - UP * 0.16
            self.emit(point + 0.005 * normal - 0.005 * UP, v, amount, key)
            self.lips[key] = (point, v, amount, key, self.time)
        for key, point, normal, amount in discharge(self.pools, DT, self.time):
            # Start just beyond the rounded edge, carrying the normal component
            # of the film velocity. Subsequent flight uses the cup stream solver.
            phase = key[-1] * 3.2 + key[2] * 17.0
            speed = (
                0.065 + 0.041 * np.sin(phase) + 0.014 * np.sin(15.0 * self.time + phase)
            )
            v = normal * speed - UP * (0.17 + 0.022 * np.cos(phase + 9.0 * self.time))
            self.emit(point + normal * 0.005 - UP * 0.005, v, amount, key)
            # A thin wet trace stays on the rolled edge after the stream ends.
            width = min(0.018, np.sqrt(amount * 560.0))
            self.drying.edge_wet[key] = 1.0
            if key not in self.streaks or width > self.streaks[key][3]:
                self.streaks[key] = [*point, width]
                if len(self.streaks) > 32:
                    self.streaks.pop(next(iter(self.streaks)))
            self.lips[key] = (
                point - normal * 0.005 + UP * 0.00065,
                v,
                amount,
                key,
                self.time,
            )

        if self.feet is not None:
            self.feet.step(d, foot_dt)
        if self.tap.basin.active:
            self.tap.basin.clearances(d, self.cups)
        self.tap.basin.flow(self, DT)
        if evaporation:
            self.drying.advance(self, DT)

    def mesh(self):
        faces = [cup.water for cup in self.cups]
        faces.extend(self.tap.dishes.surface())
        if self.tray.active:
            faces.append(self.tray.mesh())
        if self.tap.flight or self.tap.spray or self.tap.basket.volume:
            faces.append(self.tap.mesh())
        for cup in self.cups:
            packets = [p for p in self.air if p[3] == cup.name]
            if packets and cup.name in self.impacts:
                packets.insert(0, self.impacts[cup.name])
            if packets and cup.crest is not None:
                _, v, amount, name, t = packets[-1]
                packets.append((cup.crest, v, amount, name, t))
            last = None
            for p, v, amount, _, t in packets:
                # Join adjacent parcels only within a continuous stream.
                direction = unit(v) if np.linalg.norm(v) > 1e-6 else -UP
                lateral = unit(
                    np.cross(direction, UP if abs(direction[2]) < 0.95 else [1, 0, 0])
                )
                normal = CIRCLE[::4] @ np.array([lateral, np.cross(direction, lateral)])
                radius = min(
                    0.016, np.sqrt(amount / (np.pi * DT * max(0.2, np.linalg.norm(v))))
                )
                # Flatten the emerging sheet, then narrow it in free fall.
                age = self.time - t
                spread = 1.0 + 1.25 * np.exp(-age * 46.0)
                tangent = normal @ lateral
                pts = p + radius * (
                    normal / spread + (spread - 1 / spread) * tangent[:, None] * lateral
                )
                ring = np.c_[
                    pts, normal, np.full(16, -1000 * radius / spread), np.ones(16)
                ]
                if (
                    last is not None
                    and t - last[0] < 0.021
                    and np.linalg.norm(p - last[1]) < 0.12
                ):
                    prev = last[2]
                    shift = np.argmax(prev[:, 3:6] @ normal[0])
                    prev = np.roll(prev, -shift, axis=0)
                    faces.append(
                        np.stack(
                            [
                                ring,
                                np.roll(ring, 1, 0),
                                prev,
                                prev,
                                np.roll(prev, 1, 0),
                                np.roll(ring, 1, 0),
                            ],
                            axis=1,
                        ).reshape(-1, 8)
                    )
                else:
                    faces.append(polygon(ring[:, :3], direction))
                last = t, p, ring
            if last is not None:
                faces.append(polygon(last[2][:, :3], -direction))
        from spoonful import droplet

        self.spoon.mesh(faces, self.air)
        jets = {}
        # The two constituents fly together. Render one stream per sector
        # and retain the separate masses for absorption and deposition.
        mixed = {}
        for p, v, amount, key, stamp in self.air:
            if isinstance(key, tuple) and key[0] in ("overflow", "tray", "squeeze", "book"):
                parts = mixed.setdefault((key[:-1], stamp), [p, v, 0.0, 0.0])
                parts[2] += amount
                if is_rinse(key):
                    parts[3] += amount
        dilution = {}
        for (key, stamp), (p, v, amount, rinse) in mixed.items():
            if key[0] == "squeeze":
                # Individual drops keep the mixture at their time of detachment.
                bead = falling_mesh([(p, v, amount, key, stamp)], None, None, DT)
                for segment in bead:
                    segment[:, 7] = 1 + .99 * rinse / amount
                faces.extend(bead)
                continue
            jets.setdefault(key, []).append((p, v, amount, key, stamp))
            dilution[key] = rinse / amount
        for packet in self.air:
            if droplet(packet[3]):
                continue
            if isinstance(packet[3], tuple):
                if packet[3][0] not in ("overflow", "tray", "squeeze", "book"):
                    jets.setdefault(packet[3], []).append(packet)
            elif packet[3] == "spray":
                faces.extend(falling_mesh([packet], None, None, DT))
        for key, packets in jets.items():
            impact = self.impacts.get(key)
            if key in dilution:
                hits = [
                    self.impacts[(*key, c)]
                    for c in ("tea", "rinse")
                    if (*key, c) in self.impacts
                ]
                if hits:
                    p, v, _, _, stamp = hits[0]
                    impact = (p, v, sum(hit[2] for hit in hits), key, stamp)
            stream = falling_mesh(packets, impact, self.lips.get(key), DT)
            if key in dilution:
                for segment in stream:
                    segment[:, 7] = 1 + 0.99 * dilution[key]
            if is_rinse(key):
                for segment in stream:
                    segment[:, 7] = -2.25
            faces.extend(stream)
        return np.ascontiguousarray(np.vstack(faces), "f")


def tip(d, bid, anchor, dx, dy):
    """Torque control for Shift-Option drag. Horizontal motion tips about world Y."""
    axis = d.xmat[bid].reshape(3, 3)[:, 2]
    angle = np.clip(dx * 0.009, -1.7, 1.7)
    goal = np.array([np.sin(angle), 0, np.cos(angle)])
    omega = d.cvel[bid, :3]
    d.xfrc_applied[bid, 3:] = np.clip(
        0.34 * np.cross(axis, goal) - 0.026 * omega, -0.19, 0.19
    )
    return anchor + [0, 0, np.clip(-dy * 0.001, 0, 0.35)]

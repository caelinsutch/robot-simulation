"""Kitchen tap. A 200 Hz free jet with a finite flight time and open drain."""

import mujoco as mj
import numpy as np

from dishwater import Dishwater
from runoff import BEAD
from sink_runoff import Basin
from steel_sink import DECK, BasketFilm

NOZZLE = np.array([0.23, 2.54, 1.126])
PIVOT = np.array([0.283, 2.81, 1.032])
TRAVEL = 1.06
DOWN = np.array([0.0, 0.0, -1.0])
DT = 0.005
RATE = 6e-3 / 60
SPEED = 0.91
ANGLES = np.arange(24) * np.pi / 12


class Faucet:
    def __init__(self, setting=0.0):
        self.setting = setting
        self.opening = 0.0
        self.time = 0.0
        self.flight = []
        self.emitted = self.drained = self.delivered = self.absorbed = 0.0
        self.jet_end = 0.766
        self.impact = 0.0
        self.caught = False
        self.basin = Basin()
        self.basket = BasketFilm()
        self.spray = []
        self.rim_jets = {}
        self.rng = np.random.default_rng(27239)
        self.force = 0.0
        self.body = 0
        self.dishes = Dishwater()

    @property
    def setting(self):
        return self._setting

    @setting.setter
    def setting(self, value):
        if not 0 <= float(value) <= 1:
            raise ValueError("Tap setting must be between 0 and 1")
        self._setting = float(value)
        self.driving = abs(self._setting - getattr(self, "opening", 0.0)) > 1e-5

    def drive(self, d):
        # A short, torque-limited turn for the keyboard shortcut. Once released
        # only the cartridge friction opposes a push from another body.
        if not self.driving:
            return
        hinge = d.joint("mixer")
        error = self._setting * TRAVEL - hinge.qpos[0]
        if abs(error) < 0.005:
            self.driving = False
            return
        hinge.qfrc_applied[0] += np.sign(error) * (
            0.085 + min(0.145, abs(error) * 1.35)
        )

    def target(self, m, d, tea):
        geom = np.empty(1, np.int32)
        distance = mj.mj_ray(m, d, NOZZLE, DOWN, None, 1, -1, geom)
        bottom = max(0.761, NOZZLE[2] - distance) if distance >= 0 else 0.761
        body = m.geom_bodyid[geom[0]] if distance >= 0 else 0
        # The compiled presentation includes the original drain bars.
        # A bare jet now meets the live sheet over the perforations.
        if body == 0 and bottom < 0.77:
            bottom = DECK + self.basket.depth
        receiver = None
        dish = self.dishes.ids.get(body)
        if dish in self.dishes.active and self.dishes.pool[dish].any():
            bottom = self.dishes.jet_level(dish, np.r_[NOZZLE[:2], bottom])
        for c in tea.cups:
            b = d.body(c.name)
            axis = b.xmat[2::3]
            if axis[2] < 0.98:
                continue
            rim = b.xpos + 1.035 * c.r * axis
            if (
                not bottom < rim[2] < NOZZLE[2]
                or np.linalg.norm(rim[:2] - NOZZLE[:2]) > 0.80 * c.r
            ):
                continue
            # Intersect the vertical stream with the moving free surface.
            center = b.xpos - 1.045 * c.r * axis
            h = center[2] + (
                c.level * c.r - c.normal[:2] @ (NOZZLE[:2] - center[:2])
            ) / max(0.3, c.normal[2])
            # The compiled mug still contains a presentation-only tea
            # disc. Use the live free surface inside the inner rim.
            bottom = max(b.xpos[2] - 0.795 * c.r, min(rim[2], h))
            receiver = c
            body = b.id
        # The pickable paper panels also stop mj_ray. Trace slightly past
        # their front face so the jet can reach the first wettable layer.
        if body in tea.paper.ids:
            bottom -= 0.0004
        for cloth in tea.absorbents:
            end = np.r_[NOZZLE[:2], bottom]
            hit = cloth.crossing(NOZZLE, end)
            if hit is not None:
                bottom = NOZZLE[2] - hit[0] * (NOZZLE[2] - bottom)
                receiver = (cloth, hit[1])
                body = 0
        self.caught = receiver is not None
        self.jet_end = bottom
        self.body = body
        return receiver

    def step(self, m, d, tea):
        self.dishes.hit = -1
        self.dishes.advance(d)
        actual = float(np.clip(d.joint("mixer").qpos[0] / TRAVEL, 0, 1))
        if actual < 0.009:
            actual = 0.0
        elif actual > 0.991:
            actual = 1.0
        if not self.driving:
            self._setting = actual
        if not (
            self.setting
            or self.opening
            or self.flight
            or self.spray
            or self.impact
            or self.basket.volume
            or self.basin.active
        ):
            return
        self.force = 0.0
        self.impact *= 0.69
        if self.impact < 0.001:
            self.impact = 0.0
        self.time += 0.02
        self.land_spray()
        if not (self.setting or self.opening or self.flight):
            self.drained += self.basket.advance(0.0)
            return
        receiver = self.target(m, d, tea)
        arrived = 0.0
        start = self.opening
        for i in range(1, 5):
            self.opening = actual if i == 4 else start + (actual - start) * i / 4
            if self.opening:
                amount = RATE * self.opening * DT
                self.emitted += amount
                self.flight.append((0.0, amount))
            live = []
            for age, volume in self.flight:
                age += DT
                if NOZZLE[2] - age * (SPEED + age * 4.905) > self.jet_end:
                    live.append((age, volume))
                else:
                    arrived += volume
            self.flight = live
        if not arrived:
            self.drained += self.basket.advance(0.0)
            return
        speed = np.sqrt(SPEED**2 + 19.62 * (NOZZLE[2] - self.jet_end))
        self.force = 1000 * arrived * speed / 0.02
        self.impact = min(1.0, arrived / (RATE * 0.02))
        if isinstance(receiver, tuple):
            cloth, uv = receiver
            left = cloth.take(uv, arrived, clear=True)
            self.absorbed += arrived - left
            arrived = left
        elif receiver is not None:
            c = receiver
            fill = min(arrived, max(0, c.capacity - c.volume))
            c.clear = (c.clear * c.volume + fill) / max(1e-16, c.volume + fill)
            c.volume += fill
            self.delivered += fill
            arrived -= fill
            if arrived:
                self.overflow(d, tea, c, arrived)
                arrived = 0.0
        else:
            point = np.r_[NOZZLE[:2], self.jet_end]
            for cup in tea.cups:
                body = d.body(cup.name)
                if self.body == body.id:
                    cup.rinse.strike(body, cup.r, point, arrived)
            arrived = self.dishes.rinse(m, d, self.body, point, arrived)
        point = np.r_[NOZZLE[:2], self.jet_end]
        if self.jet_end < 0.93 and not self.caught:
            arrived = self.splash(point, arrived)
        direct = not self.caught and self.body == 0 and self.jet_end < 0.77
        self.drained += self.basket.advance(arrived if direct else 0.0)
        if not direct:
            self.drained += self.basin.deposit(point, arrived, True)

    def overflow(self, d, tea, cup, amount):
        """Distribute excess incoming rinse over low points on a full rim."""
        body = d.body(cup.name)
        axes = body.xmat.reshape(3, 3)
        # Eight sectors follow the actual rim. Small lip variations break
        # the symmetry of a level mug. Use a weir law for relative discharge.
        # Mix before spilling. Only the fresh water retained in place of
        # displaced tea moves from the rinse ledger to the cup ledger.
        old = cup.clear
        cup.clear = (cup.volume * old + amount) / (cup.volume + amount)
        self.delivered += amount * (1 - cup.clear)
        theta = ANGLES[::3] + 0.19 * np.sin(ANGLES[::3] * 3 + 1.8)
        radial = np.c_[np.cos(theta), np.sin(theta)] @ axes[:, :2].T
        rim = body.xpos + cup.r * (1.043 * axes[:, 2] + 1.015 * radial)
        # Standing and traveling waves bias different spillways as the
        # stream excites the free surface. A tilted rim dominates both.
        heights = (
            rim[:, 2]
            + 0.00048 * np.sin(3 * theta + 0.7)
            + 0.0016 * np.sin(2 * theta + 5.3 * self.time)
            + 0.0009 * np.cos(theta - 8.7 * self.time)
        )
        head = (amount / (0.02 * 1.85 * 2 * np.pi * cup.r)) ** (2 / 3)
        weights = np.maximum(0, head - (heights - heights.min())) ** 1.5
        for i, volume in enumerate(amount * weights / weights.sum()):
            if volume:
                cup.rinse.stream(cup.r, theta[i], volume * cup.clear, -axes[2])
                key = ("overflow", cup.name, i, cup.r)
                velocity = 0.06 * radial[i] + 0.11 * DOWN
                for fraction, channel in ((cup.clear, "rinse"), (1 - cup.clear, "tea")):
                    if fraction:
                        tea.emit(rim[i], velocity, volume * fraction, (*key, channel))
                crest = body.xpos + cup.r * (1.056 * axes[:, 2] + 0.954 * radial[i])
                self.rim_jets[key] = (crest, velocity, volume, key, tea.time)

    @property
    def airborne(self):
        return sum(4 * np.pi * r**3 / 3 for _, _, r in self.spray)

    def land_spray(self):
        flying = []
        for p, v, r in self.spray:
            q = p + v * 0.02 + DOWN * 0.001962
            if q[2] <= 0.761 or not (-0.09 < q[0] < 0.55 and 2.34 < q[1] < 2.72):
                # The side walls guide intercepted spray to their foot.
                if q[2] <= 0.761:
                    q = p + (q - p) * np.clip((p[2] - 0.761) / (p[2] - q[2]), 0, 1)
                q[:2] = np.clip(q[:2], [-0.089, 2.341], [0.549, 2.719])
                self.drained += self.basin.deposit(q, 4 * np.pi * r**3 / 3, True)
            else:
                flying.append((q, v + DOWN * 0.1962, r))
        self.spray = flying

    def splash(self, point, arrived):
        remaining = arrived
        for _ in range(min(7, round(arrived / 3e-7))):
            a = self.rng.uniform(0, 2 * np.pi)
            u = np.array([np.cos(a), np.sin(a), 0.0])
            self.spray.append(
                (
                    point + 0.004 * u,
                    u * self.rng.uniform(0.16, 0.68)
                    - DOWN * self.rng.uniform(0.22, 1.05),
                    self.rng.uniform(0.00043, 0.00147),
                )
            )

            remaining -= 4 * np.pi * self.spray[-1][2] ** 3 / 3
        return remaining

    def apply(self, m, d):
        self.dishes.apply(m, d)
        if self.body and self.force:
            mj.mj_applyFT(
                m,
                d,
                DOWN * self.force,
                np.zeros(3),
                np.r_[NOZZLE[:2], self.jet_end],
                self.body,
                d.qfrc_applied,
            )

    def mesh(self):
        faces = []
        if self.basket.depth > 1e-5:
            faces.append(self.basket.surface(self.time, self.impact))
        if self.flight:
            packets = self.flight.copy()
            if self.opening:
                packets.append((0.0, RATE * self.opening * DT))
            age, volume = np.array(packets).T
            z = NOZZLE[2] - age * (SPEED + 4.905 * age)
            if self.impact and z[0] - self.jet_end < 0.021:
                z[0] = self.jet_end - 0.0004
            r = np.sqrt(volume / (np.pi * DT * (SPEED + age * 9.81)))
            phase = (age - self.time)[:, None]
            t = ANGLES[None, :]
            ripple = (
                0.047 * np.sin(t * 3 + phase * 162)
                + 0.038 * np.sin(t * 6 - phase * 247)
                + 0.066 * np.sin(t * 2 + phase * 309)
            )
            radius = r[:, None] * (1 + ripple)
            pos = np.stack(
                np.broadcast_arrays(radius * np.cos(t), radius * np.sin(t), z[:, None]),
                axis=-1,
            )
            pos[:, :, :2] += NOZZLE[:2]
            if len(pos) > 1:
                normal = np.cross(
                    np.roll(pos, -1, axis=1) - np.roll(pos, 1, axis=1),
                    np.gradient(pos, axis=0),
                )
                normal /= np.maximum(
                    1e-12, np.linalg.norm(normal, axis=2, keepdims=True)
                )
                ring = np.concatenate(
                    [
                        pos,
                        normal,
                        -1000 * radius[:, :, None],
                        np.full((*radius.shape, 1), -2.0),
                    ],
                    axis=-1,
                )
                other = np.roll(ring, -1, axis=1)
                valid = np.flatnonzero(-np.diff(age) < 0.0051)
                faces.append(
                    np.stack(
                        [
                            ring[valid],
                            other[valid],
                            ring[valid + 1],
                            ring[valid + 1],
                            other[valid],
                            other[valid + 1],
                        ],
                        axis=2,
                    ).reshape(-1, 8)
                )
        if self.spray:
            p, _v, r = zip(*self.spray)
            rad = np.asarray(r)[:, None, None]
            n = np.broadcast_to(BEAD, (len(p), *BEAD.shape))
            faces.append(
                np.concatenate(
                    [
                        np.array(p)[:, None, :] + rad * n,
                        n,
                        np.broadcast_to(-rad * 1000, n.shape[:2] + (1,)),
                        np.full(n.shape[:2] + (1,), -2.0),
                    ],
                    axis=-1,
                ).reshape(-1, 8)
            )
        return np.vstack(faces).astype("f") if faces else np.empty((0, 8), "f")

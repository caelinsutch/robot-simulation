"""Evaporative loss and the high-water marks of spilled tea, in SI units."""

import math

import numpy as np

from runoff import FILM

# Illustrative still-room flux, expressed as an equivalent water depth per second.
FLUX = 0.00024 / 3600
MAX_MARKS = 48


class Drying:
    def __init__(self):
        self.vapor = 0.0
        self.skipped = 0.0
        self.marks = []
        self.history = {}
        self.edge_wet = {}
        self.pressed = {}

    def press(self, pool):
        r = min(0.0032, math.sqrt(pool[3] / (math.pi * 0.000076)))
        if r > pool[4]:
            self.pressed[id(pool)] = pool
            pool[4] = r

    def spread(self, pool):
        # During evaporation the contact line lags the falling volume.
        # With no evaporation this reduces to the ordinary film model.
        lost = self.history.get(id(pool), (None, 0))[1]
        radius = math.sqrt(math.sqrt(pool[3] * (pool[3] + lost)) / (math.pi * FILM))
        if id(pool) in self.pressed:
            radius = max(
                radius, min(pool[4], math.sqrt(pool[3] / (math.pi * 0.000076)))
            )
        pool[4] += 0.17 * (radius - pool[4])

    def remember(self, pool):
        x, y, z, _, r = pool
        if r < 0.001:
            return
        # Keep the largest footprint as the pool contracts, including when a
        # towel draws liquid out of it. Nearby drips share one contact line.
        for i in range(len(self.marks) - 1, -1, -1):
            a, b, c, size = self.marks[i]
            if c == z and (a - x) ** 2 + (b - y) ** 2 < (0.34 * max(r, size)) ** 2:
                if r > size:
                    self.marks[i] = (x, y, z, r)
                return
        self.marks.append((x, y, z, r))
        if len(self.marks) > MAX_MARKS:
            self.marks.pop(min(range(len(self.marks)), key=lambda j: self.marks[j][3]))

    def advance(self, tea, seconds):
        tea.block_finish.dry(seconds)
        tea.tap.basin.dry(seconds)
        tea.tray.dry(seconds)
        for board in tea.boards:
            board.dry(seconds)
        tea.tap.dishes.dry(seconds)
        if tea.feet is not None:
            tea.feet.dry(seconds)
        depth = seconds * FLUX
        self.vapor += tea.spoon.film.dry(depth)
        history = {}
        for pool in tea.pools + tea.clear_pools:
            clear = any(q is pool for q in tea.clear_pools)
            if not clear:
                self.remember(pool)
            _, lost = self.history.get(id(pool), (pool, 0.0))
            volume = pool[3]
            # Integrate dV/dt = -flux * area, with area proportional to sqrt(V).
            # The ratio uses the actual footprint, even in the spreading phase.
            ratio = max(0.0, 1.0 - depth * math.pi * pool[4] ** 2 / (2 * volume))
            pool[3] = volume * ratio**2
            pool[4] *= math.sqrt(ratio)
            if pool[4] < 0.00025:
                pool[3] = 0.0
            delta = volume - pool[3]
            if clear:
                tea.tap.dishes.vapor += delta
            else:
                self.vapor += delta
            if pool[3] > 0:
                # Retain the pool so Python can't reuse a key on the next deposit.
                history[id(pool)] = (pool, lost + delta)
        self.history = history
        self.pressed = {key: p for key, p in self.pressed.items() if key in history}
        tea.clear_pools[:] = [p for p in tea.clear_pools if p[3] > 0]
        tea.pools[:] = [p for p in tea.pools if p[3] > 0]
        for cloth in tea.absorbents:
            self.vapor += cloth.dry(depth)
        for key in tea.streaks:
            self.edge_wet[key] = max(0.0, self.edge_wet.get(key, 1.0) - depth / 0.00012)
        if len(self.edge_wet) > 32:
            self.edge_wet = {k: self.edge_wet[k] for k in tea.streaks}

    def preview(self, tea, seconds):
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Drying time must be finite and nonnegative")
        if seconds:
            tea.tap.drained+=tea.tap.basket.advance(0.,seconds)
            tea.tap.basin.preview_flow(tea,seconds)
            self.advance(tea, seconds)
            self.skipped += seconds
            tea.ripples[:, 3] *= math.exp(-seconds * 10)

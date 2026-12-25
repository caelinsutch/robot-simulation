"""Rain on the outside face of the four window panes."""

import moderngl as gl
import numpy as np


class Shower:
    """Wind-driven drops in front of the window, in metres relative to the sill.

    x is distance out from the glass. Wrap the exterior volume at the far
    and upper boundaries, sampling glass crossings before recycling drops.
    """

    extent = np.array([4.0, 6.0, 6.0], "f")
    origin = np.array([0.0, -2.0, -2.2], "f")

    def __init__(self, layout, rate):
        self.rng = np.random.default_rng([layout, 4471])
        n = round(25500 * rate)
        self.particles = np.empty((n, 7), "f")
        self.xyz = self.particles[:, :3]
        self.velocity = self.particles[:, 3:6]
        self.radius = self.particles[:, 6]
        self.xyz[:] = self.origin + self.extent * self.rng.random((n, 3), dtype="f")
        self.phase = float(self.rng.uniform(0, 6.28))
        self.time = 0.0
        self.randomize(np.arange(n))
        self.wind()
        self.impacts = 0

    def randomize(self, ids):
        # Approximate fall speeds for a mix of small spray and heavy drops.
        u = self.rng.random(len(ids), dtype="f")
        radius = 0.37 + 1.58 * u**3
        self.radius[ids] = radius * 0.001
        self.velocity[ids, 2] = -(9.65 - 10.3 * np.exp(-1.2 * radius))

    def wind(self):
        phase = self.phase + self.time * 1.7
        self.velocity[:, 0] = -0.96 - 0.19 * np.sin(phase)
        self.velocity[:, 1] = (
            -0.92 + 0.38 * np.cos(phase * 0.71) + self.velocity[:, 2] * 0.063
        )

    def step(self):
        self.wind()
        self.xyz += 0.02 * self.velocity
        self.time += 0.02
        crossing = np.flatnonzero(self.xyz[:, 0] <= 0.0)
        hits = (
            self.xyz[crossing, 1:]
            - self.velocity[crossing, 1:]
            * (self.xyz[crossing, 0] / self.velocity[crossing, 0])[:, None]
        )
        y, z = hits.T
        pane = (
            (abs(y - 1) < 0.932)
            & (abs(y - 1) > 0.043)
            & (z > 0.054)
            & (z < 1.546)
            & ((z < 0.75) | (z > 0.846))
        )
        self.impacts += int(pane.sum())
        # Convert airborne spheres to hemispheres of equal volume.
        radii = self.radius[crossing[pane]] * (1000 * 2 ** (1 / 3))
        self.xyz[crossing, 0] += self.extent[0]
        for i in (1, 2):
            self.xyz[self.xyz[:, i] < self.origin[i], i] += self.extent[i]
        self.randomize(crossing)
        return hits[pane] * 1000, radii


class Rain:
    capacity = 40000

    def __init__(self, layout, rate, lib):
        self.lib = lib
        self.rng = np.random.default_rng([layout, 2718])
        self.drops = np.zeros((self.capacity, 7), "f")
        self.drained = np.zeros(1, "d")
        self.lost = 0.0
        self.count = 0
        self.tick = 0
        self.received = 0.0
        self.rate = rate
        self.air = Shower(layout, rate)
        if rate:
            self.seed()

    def seed(self):
        self.spawn(round(12500 * self.rate))
        for _ in range(12):
            self.step()

    def spawn(self, n):
        n = min(n, self.capacity - self.count)
        if n <= 0:
            return
        u = self.rng.random((n, 5), dtype="f")
        drops = self.drops[self.count : self.count + n]
        drops[:, 0] = 74 + 1750 * u[:, 0] + 101 * (u[:, 0] >= 0.5)
        drops[:, 1] = 64 + 1360 * u[:, 1] + 110 * (u[:, 1] >= 0.5)
        drops[:, 2] = 0.45 + 1.36 * u[:, 2] ** 3 + 1.27 * (u[:, 3] > 0.95)
        drops[:, 3] = 0
        drops[:, 4] = 2.0943951 * drops[:, 2] ** 3
        drops[:, 5] = u[:, 4] * 6.283185
        drops[:, 6] = 0
        self.received += drops[:, 4].sum(dtype=float)
        self.count += n

    def step(self):
        if self.rate:
            hits, radii = self.air.step()
            n = min(len(radii), self.capacity - self.count)
            fresh = self.drops[self.count : self.count + n]
            fresh.fill(0)
            fresh[:, :2] = hits[:n]
            fresh[:, 2] = radii[:n]
            fresh[:, 4] = 2.0943951 * radii[:n] ** 3
            fresh[:, 5] = self.rng.uniform(0, 2 * np.pi, n)
            self.received += fresh[:, 4].sum(dtype=float)
            self.count += n
        self.tick += 1
        if self.count:
            # Approximate loss to evaporation and unresolved thin film.
            # Update at 5 Hz. Radii below a map texel become subpixel mist.
            if self.tick % 10 == 0:
                active = self.drops[: self.count]
                before = active[:, 4].sum(dtype=float)
                radius = np.sqrt(np.maximum(0, active[:, 2] ** 2 - 0.004))
                active[:, 2] = radius
                active[:, 4] = 2.0943951 * radius**3
                keep = radius > 0.32
                self.count = int(keep.sum())
                self.drops[: self.count] = active[keep]
                self.lost += before - self.drops[: self.count, 4].sum(dtype=float)
            self.count = self.lib.rain_tick(
                self.count,
                self.capacity,
                self.drops.ctypes.data,
                self.drained.ctypes.data,
            )


class RainMap:
    def __init__(self, ctx, program):
        self.tex = ctx.texture((3200, 2560), 4)
        self.tex.repeat_x = self.tex.repeat_y = False
        self.fb = ctx.framebuffer([self.tex])
        self.buf = ctx.buffer(reserve=Rain.capacity * 28, dynamic=True)
        self.mesh = ctx.vertex_array(
            program("drop.vert", "drop.frag"),
            [(self.buf, "4f 4x 1f 4x /i", "bead", "phase")],
        )
        self.key = None
        self.ctx = ctx
        self.air = ctx.texture((1600, 1280), 1, dtype="f2")
        self.air.repeat_x = self.air.repeat_y = False
        self.sky = ctx.framebuffer([self.air])
        self.stream = ctx.buffer(reserve=25500 * 28, dynamic=True)
        self.fall = ctx.vertex_array(
            program("shower.vert", "shower.frag"),
            [(self.stream, "3f 3f 1f /i", "pos", "velocity", "radius")],
        )
        self.visible = True

    def project(self, eye, unit, focus=0.0):
        """Off-axis streaks as seen by the real or virtual pupil."""
        ctx = self.ctx
        target = ctx.fbo
        self.sky.use()
        self.sky.clear()
        n = len(self.key[0].air.particles)
        if self.visible and n:
            self.fall.program["eye"] = tuple(eye)
            self.fall.program["focus"] = focus
            ctx.disable(gl.DEPTH_TEST)
            ctx.enable(gl.BLEND)
            ctx.blend_func = gl.ONE, gl.ONE
            self.fall.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=n)
            ctx.disable(gl.BLEND)
            ctx.enable(gl.DEPTH_TEST)
        target.use()
        self.air.use(unit)

    def update(self, rain):
        if (rain, rain.tick) == self.key:
            return
        self.key = (rain, rain.tick)
        if rain.air.particles.size:
            self.stream.write(rain.air.particles)
        self.fb.use()
        self.fb.clear()
        if rain.count:
            self.buf.write(rain.drops[: rain.count])
            self.mesh.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=rain.count)
        self.tex.build_mipmaps(0, 5)

"""Small deflections of an 85 g/m² sheet clamped to the moving fridge door."""

from functools import lru_cache

import numpy as np

from appliances import JOINTS, X

WIDTH, HEIGHT = 0.102, 0.147
ROWS, COLS = 65, 97
PIN = 12  # End of the magnet footprint, measured from the torn edge.
N = 13
DY = HEIGHT * (ROWS - 1 - PIN) / (ROWS - 1) / N
DX = WIDTH / 3
DENSITY = 0.085
RIGIDITY = (
    0.00013  # Estimated flexural rigidity (N m), including cross-grain compliance.
)
SUBSTEPS = 5


@lru_cache(maxsize=4)
def operator(dt):
    # Three strips. The squared second differences give bending energy.
    # Fix displacement and slope at the magnet, leave the opposite end free.
    down = np.eye(N) - np.eye(N, k=-1)
    curvature = np.kron(down @ down / DY**2, np.eye(3))
    across = np.kron(np.eye(N), np.array([[1.0, -2.0, 1.0]]) / DX**2)
    twist = np.kron(down / DY, np.diff(np.eye(3), axis=0) / DX)
    bend = (
        (curvature.T @ curvature + across.T @ across + 2 * twist.T @ twist)
        * RIGIDITY
        / DENSITY
    )
    # Tension from the hanging weight below each section.
    tension = 9.81 * DY * np.arange(N, 0, -1)
    gravity = np.kron(down.T @ (tension[:, None] * down) / DY**2, np.eye(3))
    stiffness = bend + gravity
    damping = 9 * np.eye(3 * N) + 0.002 * bend
    implicit = np.linalg.inv(np.eye(3 * N) + dt * damping + dt * dt * stiffness)
    return implicit, stiffness


def placement(layout):
    rng = np.random.default_rng([layout, 8732])
    return (
        rng.uniform(0.194, 0.299),
        rng.uniform(1.37, 1.625),
        rng.uniform(-0.154, 0.154),
    )


class Flex:
    def __init__(self, layout):
        cx, _, angle = placement(layout)
        self.layout = layout
        self.c, self.s = np.cos(angle), np.sin(angle)
        u = np.arange(-1, 2) * DX
        z = HEIGHT * (0.5 - PIN / (ROWS - 1)) - DY * np.arange(1, N + 1)[:, None]
        self.arm = (
            X + cx - JOINTS["doorChillR"][0] + np.cos(angle) * u - np.sin(angle) * z
        ).ravel()
        self.offset = np.zeros(N * 3)
        self.velocity = np.zeros_like(self.offset)
        self.omega = 0.0
        self.version = 0

    def step(self, omega, dt):
        if abs(omega) < 1.0e-5 and not (
            self.omega or self.offset.any() or self.velocity.any()
        ):
            return
        alpha = (omega - self.omega) / dt
        h = dt / SUBSTEPS
        implicit, k = operator(h)
        q, v = self.offset, self.velocity
        for j in range(SUBSTEPS):
            w = self.omega + (j + 0.5) * h * alpha
            # Positive displacement points out of the refrigerator (-local Y).
            # Drag uses velocity through stationary air in the normal direction.
            relative = w * self.arm - v
            load = (
                alpha * self.arm
                + w * w * (0.009 + q)
                + 0.5 * 1.2 * 1.05 / DENSITY * relative * abs(relative)
            )
            v[:] = implicit @ (v + h * (load - k @ q))
            q += h * v
            # Unilateral stop at the steel. Leave 0.13 mm of stock clearance.
            contact = q < -0.00032
            q[contact] = -0.00032
            v[contact] = np.maximum(0.0, v[contact])
        self.omega = omega
        if abs(omega) < 1e-5 and abs(q).max() < 0.000002 and abs(v).max() < 0.0001:
            self.omega = 0.0
            q.fill(0.0)
            v.fill(0.0)
        self.version += 1

    def deform(self, verts):
        if not self.offset.any():
            return
        # Quadratic interpolation across the width with bounded end values.
        # A cubic B-spline along each strip smooths the simulated curvature.
        control = np.vstack([np.zeros((2, 3)), self.offset.reshape(N, 3)])
        control = np.vstack(
            [control, 2 * control[-1] - control[-2], 3 * control[-1] - 2 * control[-2]]
        )
        s = np.linspace(0, N, ROWS - PIN)
        i = s.astype(int)
        t = (s - i)[:, None]
        strips = (
            (1 - t) ** 3 * control[i]
            + (4 - 6 * t * t + 3 * t**3) * control[i + 1]
            + (1 + 3 * t + 3 * t * t - 3 * t**3) * control[i + 2]
            + t**3 * control[i + 3]
        ) / 6
        u = np.linspace(-1, 1, COLS)
        q = strips @ np.stack([0.5 * u * (u - 1), 1 - u * u, 0.5 * u * (u + 1)])
        q[0] = 0.0
        q = np.maximum(q, -0.00032)
        a = verts[: ROWS * COLS].reshape(ROWS, COLS, 8)
        p = a[PIN:, :, :3]
        # Alternate length constraints in the paper frame. Changing the
        # vertical projection alone can stretch a twisted corner sideways.
        x = self.c * p[:, :, 0] + self.s * p[:, :, 2]
        z = self.c * p[:, :, 2] - self.s * p[:, :, 0]
        y = p[:, :, 1]

        def square(field, axis):
            return np.diff(field, axis=axis) ** 2

        down = square(z, 0) + square(y, 0)
        across = square(x, 1) + square(y, 1)
        y -= q
        down -= square(y, 0)
        across -= square(y, 1)
        for _ in range(3):
            z[1:] = z[0] - np.cumsum(
                np.sqrt(np.maximum(0.0, down - square(x, 0))), axis=0
            )
            dx = np.sqrt(np.maximum(0.0, across - square(z, 1)))
            mid = x[:, COLS // 2].copy()
            x[:, 1:] = np.cumsum(dx, axis=1)
            x[:, 0] = 0.0
            x += (mid - x[:, COLS // 2])[:, None]
        p[1:, :, 0] = self.c * x[1:] - self.s * z[1:]
        p[1:, :, 2] = self.s * x[1:] + self.c * z[1:]
        n = np.cross(np.gradient(a[:, :, :3], axis=0), np.gradient(a[:, :, :3], axis=1))
        a[:, :, 3:6] = n / np.linalg.norm(n, axis=2, keepdims=True)

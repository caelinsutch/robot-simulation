"""Exposure of dried tea to rinse water, in the moving mug's frame."""

import numpy as np

WIDTH, HEIGHT = 128, 64
THETA = (np.arange(WIDTH) + 0.5) * 2 * np.pi / WIDTH
RADIAL = np.column_stack((np.cos(THETA), np.sin(THETA)))
Z = (np.arange(HEIGHT)[:, None] + 0.5) * 2.10 / HEIGHT - 1.045
RADIUS = 0.87 + 0.04 * (Z + 0.795) / 1.83


class Rinse:
    def __init__(self):
        # Fractions removed at the inner and outer wall, from foot to rim.
        self.cleaned = np.zeros((HEIGHT, WIDTH, 2), "f")
        self.version = 0

    def soak(self, cup, axes, dt):
        """Only the submerged well sees the diluted contents."""
        if not cup.clear or cup.volume <= 0:
            return
        n = axes.T @ cup.normal
        depth = cup.level - ((Z + 1.045) * n[2] + RADIUS * (RADIAL @ n[:2]))
        wet = np.clip(depth * cup.r / 0.0015, 0, 1) * (Z >= -0.795)
        inner = self.cleaned[:, :, 0]
        inner += (1 - inner) * wet * (-np.expm1(-dt * 1.7 * cup.clear**2))
        self.version += 1

    def stream(self, r, theta, amount, local_down, height=1.055):
        """A local strip of water follows gravity projected onto the wall.

        The amount is the clear portion of an already routed parcel. This
        changes only the optical residue and never subtracts water twice.
        """
        if amount <= 0:
            return
        downhill = -local_down[2]
        # Near horizontal or inverted, confine the wash to the impact patch.
        fall = np.maximum(0.0, height - Z)
        tangent = local_down[1] * np.cos(theta) - local_down[0] * np.sin(theta)
        center = theta + fall * tangent / max(0.35, downhill)
        distance = 2 * r * np.sin((THETA - center) * 0.5)
        spread = 0.005 + 0.002 * fall
        coverage = np.exp(-0.5 * (distance / spread) ** 2)
        limit = np.maximum(0.0, Z - height) if downhill > 0.35 else abs(Z - height)
        coverage *= np.exp(-0.5 * (limit * r / 0.004) ** 2)
        coverage[coverage < 1e-5] = 0
        outer = self.cleaned[:, :, 1]
        # Approximate 1/e removal per 5 mL at the centre of a rivulet.
        outer += (1 - outer) * (-np.expm1(-amount * coverage / 5e-6))
        self.version += 1

    def strike(self, body, r, point, amount):
        axes = body.xmat.reshape(3, 3)
        x, y, z = axes.T @ (point - body.xpos) / r
        if 0.90 <= np.hypot(x, y) <= 1.08 and -0.94 <= z <= 1.09:
            self.stream(r, np.arctan2(y, x), amount, -axes[2], z)

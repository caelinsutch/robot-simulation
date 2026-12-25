"""Directional shortening on the two sewn panels of a simulated pillow."""

import numpy as np


class CoverStrain:
    def __init__(self, piece):
        n = int(np.sqrt(len(piece.ids) // 2))
        panel = piece.ids.reshape(2, n, n)
        # Opposite neighbors span two solver edges. At a boundary take
        # a one-sided difference on that panel, never across the seam.
        x = np.arange(n)
        lo, hi = np.maximum(0, x - 1), np.minimum(n - 1, x + 1)
        self.a = np.stack(
            (
                panel[:, :, lo],
                panel[:, lo, :],
                panel[:, lo[:, None], lo],
                panel[:, hi[:, None], lo],
            ),
            axis=-1,
        )
        self.b = np.stack(
            (
                panel[:, :, hi],
                panel[:, hi, :],
                panel[:, hi[:, None], hi],
                panel[:, lo[:, None], hi],
            ),
            axis=-1,
        )
        self.inverse = 1 / np.maximum(self.span(piece.rest), 1e-7)
        self.ends = piece.panel_edges
        self.welt = piece.welt
        self.data = np.zeros((len(piece.vbo), 4), "f")
        self.count = len(piece.ids)

    def span(self, p):
        d = p[self.a] - p[self.b]
        return np.sqrt(np.einsum("...i,...i->...", d, d))

    def sample(self, p):
        # Average signed changes so adjacent stretched areas relax a fold.
        s = np.clip(1 - self.span(p) * self.inverse, -0.25, 0.45)
        for axis in (1, 2):
            q = np.moveaxis(s, axis, 0)
            q[1:-1] = 0.5 * q[1:-1] + 0.25 * (q[:-2] + q[2:])
        data = self.data
        data[: self.count] = s.reshape(-1, 4)
        i, j = self.ends.T
        data[self.count : self.welt.start] = 0.5 * (data[i] + data[j])
        data[self.welt.start :] = data[self.welt.source]
        return data

    def cut_gathers(self, piece):
        """Lay out tapered channels once in the cut panel, in metres."""
        uv = piece.vbo[: self.welt.start, 6:]
        half = 0.5 * np.ptp(uv, axis=0)
        panel = (uv - uv.min(0)) / half - 1
        self.channels = np.zeros((len(uv), 2), "f")
        rng = np.random.default_rng([510, int(piece.name[-1])])
        for axis in (0, 1):
            along = panel[:, axis] * 0.26
            for sign in (-1, 1):
                inward = 0.26 * (1 - sign * panel[:, 1 - axis])
                for seam in np.linspace(-0.23, 0.23, 9):
                    start = seam + rng.uniform(-0.017, 0.017)
                    length = rng.uniform(0.043, 0.112)
                    bend = rng.uniform(-0.55, 0.55)
                    x = along - start - bend * inward * (1 - 0.28 * inward / length)
                    x /= rng.uniform(0.006, 0.012) + 0.08 * inward
                    shape = 0.46 * np.exp(-0.54 * (x - 1.54) ** 2) - np.exp(-x * x)
                    fade = np.exp(-((inward / length) ** 2)) * np.clip(
                        inward / 0.021, 0, 1
                    )
                    self.channels[:, axis] += shape * fade * rng.uniform(0.53, 1.0)
        # Both faces meet at the same cord, even at the corners.
        rim = np.clip((1 - abs(panel).max(1)) / 0.063, 0, 1)
        self.channels *= (rim * rim * (3 - 2 * rim))[:, None]
        self.channels[rim < 1e-4] = 0
        self.panel_faces = piece.faces[: 4 * len(piece.tri)]
        self.normal = np.empty((len(uv), 3), "f")

    def gather(self, piece):
        """Use compression along the seam to deepen the folds across it."""
        panel = piece.vbo[: self.welt.start]
        strain = self.data[: len(panel), :2]
        amount = np.clip(0.00125 + 0.025 * strain, 0, 0.003)
        depth = np.clip((amount * self.channels).sum(1), -0.0026, 0.0015)
        panel[:, :3] += depth[:, None] * panel[:, 3:6]
        vertices = np.ascontiguousarray(panel[:, :3])
        piece.lib.normals(
            len(panel),
            vertices.ctypes.data,
            self.normal.ctypes.data,
            len(self.panel_faces),
            self.panel_faces.ctypes.data,
        )
        # Preserve the shared rim normal, which also orients the cord.
        weight = np.clip(abs(self.channels).sum(1) * 2, 0, 1)[:, None]
        n = panel[:, 3:6]
        updated = n + weight * (self.normal - n)
        updated /= np.maximum(np.linalg.norm(updated, axis=1, keepdims=True), 1e-9)
        np.copyto(n, updated, where=weight > 0)

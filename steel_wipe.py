"""Door-relative wiping of residual grease on the refrigerator."""

import numpy as np

from appliances import JOINTS, X

SIZE = (320, 800)
PITCH = 0.0032
OFFSETS = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3)), axis=-1).reshape(
    -1, 2
)


class SteelWipe:
    def __init__(self):
        self.left = np.ones(SIZE[::-1], "f")
        self.last = {}
        self.version = 0

    def step(self, d, cloth):
        piece = cloth.piece
        # Both hinges sweep toward the front of the room.
        if piece.p[:, 0].min() > -1.74 or piece.p[:, 1].max() < 1.22:
            self.last.pop(piece.name, None)
            return
        nodes = piece.p[cloth.indices]
        world = np.einsum("ijk,ij->ik", nodes, cloth.weights)
        previous = self.last.get(piece.name, {})
        current = self.last[piece.name] = {}
        for index, (name, pivot) in enumerate(JOINTS.items()):
            b = d.body(name)
            local = (world - b.xpos) @ b.xmat.reshape(3, 3) + pivot
            local[:, 0] -= X
            current[name] = local
            if name not in previous:
                continue
            old = previous[name]
            ice = name == "drawerIce"
            side = np.sign(pivot[0] - X)
            for pull in (False, True):

                def surface(points, pull=pull, ice=ice, side=side):
                    x, y, z = points.T
                    if not pull:
                        inside = (abs(x - 0.205 * side) < (0.405 if ice else 0.200)) & (
                            abs(z - (0.379 if ice else 1.333))
                            < (0.267 if ice else 0.676)
                        )
                        return x, z, 2.123 - y, inside
                    # Rounded rails unwrap by angle, with a periodic seam at the back.
                    u = x if ice else z - 1.195
                    a = z - 0.565 if ice else x - side * 0.055
                    b = (2.062 if ice else 2.061) - y
                    return (
                        u,
                        np.arctan2(a, b) * 0.014,
                        np.hypot(a, b) - 0.014,
                        abs(u) < (0.318 if ice else 0.355),
                    )

                u, v, gap, inside = surface(local)
                near = inside & (gap >= -0.0006) & (gap <= piece.skin + 0.0013)
                if not near.any():
                    continue
                u0, v0, gap0, inside0 = surface(old)
                dv = v - v0
                if pull:
                    period = 2 * np.pi * 0.014
                    dv = (dv + period / 2) % period - period / 2
                travel = np.hypot(u - u0, dv)
                hit = (
                    near
                    & inside0
                    & (gap0 >= -0.0006)
                    & (gap0 <= piece.skin + 0.0013)
                    & (travel > 0.00015)
                    & (travel < 0.035)
                )
                if not hit.any():
                    continue
                damp = np.minimum(1.0, cloth.water.ravel()[hit] / cloth.capacity * 12)
                # Subdivide fast strokes to avoid gaps between 50 Hz samples.
                steps = int(np.ceil(travel[hit].max() / PITCH))
                for t in (np.arange(steps) + 0.5) / steps:
                    col = 160 + (u0[hit] + t * (u[hit] - u0[hit])) / PITCH
                    row = v0[hit] + t * dv[hit]
                    if pull:
                        row = 16 + row * 32 / period
                    else:
                        row = row / PITCH
                    self.stamp(
                        col,
                        row,
                        travel[hit] * (13 + 24 * damp) / steps,
                        index if pull else None,
                    )

    def stamp(self, col, row, strength, rail):
        pos = np.stack((col, row), axis=-1)[:, None, :]
        cells = np.floor(pos).astype(int) + OFFSETS
        dist2 = np.sum((cells + 0.5 - pos) ** 2, axis=2)
        weight = np.maximum(0.0, 1.0 - dist2 / 4) * strength[:, None]
        x, y = cells.transpose(2, 0, 1)
        if rail is not None:
            y = 648 + 48 * rail + y % 32
        lo, hi = y.min(), y.max() + 1
        left = self.left[lo:hi]
        # A fold can bring several threads to the same pixel. Use the strongest contact.
        work = np.zeros_like(left)
        np.maximum.at(work, (y - lo, x), weight)
        left *= np.exp(-work)
        self.version += 1

    def texture(self):
        for i in range(3):
            start = 648 + 48 * i
            self.left[start - 1] = self.left[start + 31]
            self.left[start + 32] = self.left[start]
        return self.left

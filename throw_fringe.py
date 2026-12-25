"""Tied warp ends driven by the moving front selvedge of the throw."""

import numpy as np


def unit(a):
    return a / np.maximum(1e-10, np.linalg.norm(a, axis=-1, keepdims=True))


def support(p):
    x, y = p[..., 0], p[..., 1]
    carpet = (abs(x + 1.55) < 0.95) & (abs(y + 0.24) < 1.58)
    return 0.010 * carpet


class Fringe:
    # One flexible centreline per knot. The four plies twist together
    # near the knot and splay apart towards their cut ends.
    plies = 4
    sides = 5
    rings = 8

    def __init__(self, n, lib, tri):
        self.lib = lib
        self.tri = tri
        rng = np.random.default_rng(8156)
        self.n = n
        self.count = 2 * (n - 1)
        self.length = rng.uniform(0.039, 0.055, (self.count, 1))
        self.spans = (self.length / (self.rings - 1)).astype("f")
        self.bias = rng.normal(0.0, 0.16, (self.count, 1))
        self.twist = rng.uniform(0, 2 * np.pi, (self.count, 1, 1))
        self.flare = rng.uniform(0.0014, 0.0045, (self.count, self.plies, 1))
        self.trim = rng.uniform(0.0, 0.006, (self.count, self.plies, 1))
        self.shade = rng.uniform(0.55, 1.0, (self.count, self.plies, 1, 1))
        s = np.linspace(0, 1, self.rings)
        self.phase = (
            self.twist
            + np.arange(self.plies)[None, :, None] * np.pi / 2
            + 6 * s
            - 1.9 * s * s
        )
        self.spread = (
            0.00145 + self.flare * s**2 + 0.0014 * np.exp(-(((s - 0.14) / 0.125) ** 2))
        )
        self.radius = np.array(
            [0.0016, 0.0021, 0.00145, 0.00125, 0.00113, 0.001, 0.00088, 0.00061]
        )
        # Enclose the four splayed yarns, including their cut ends.
        self.clearance = np.ascontiguousarray(
            (self.radius + np.hypot(self.spread, self.trim * s**3)).max(axis=1), "f"
        )
        self.p = None

    def attach(self, vbo, faces):
        self.start = len(vbo)
        shape = (self.count, self.plies, self.rings, self.sides)
        idx = np.arange(np.prod(shape), dtype="i").reshape(shape) + self.start
        a = idx[:, :, :-1].ravel()
        b = np.roll(idx, -1, axis=3)[:, :, :-1].ravel()
        c, d = a + self.sides, b + self.sides
        tip = idx[:, :, -1].reshape(-1, self.sides)
        caps = np.vstack([tip[:, [0, j, j + 1]] for j in range(1, self.sides - 1)])
        self.data = np.zeros((*shape, 8), "f")
        self.data[..., 6] = 2 + self.shade
        self.data[..., 7] = np.linspace(0, 1, self.rings)[:, None]
        return np.vstack([vbo, self.data.reshape(-1, 8)]), np.vstack(
            [faces, np.c_[a, b, c], np.c_[b, d, c], caps]
        )

    def edge(self, cloth):
        grid = cloth.reshape(self.n, self.n, 3)
        # Exactly match the renderer's Catmull-Rom midpoint positions.
        row = grid[:, -1]
        ext = np.pad(row, ((1, 1), (0, 0)), mode="edge")
        mid = (9 * (row[1:] + row[:-1]) - ext[:-3] - ext[3:]) / 16
        edge = np.empty((self.count + 1, 3))
        edge[::2], edge[1::2] = row, mid
        return (edge[:-1] + edge[1:]) * 0.5, unit(np.diff(edge, axis=0))

    def reset(self, cloth):
        root, along = self.edge(cloth)
        self.out = unit(np.c_[np.ones(self.count), self.bias, np.zeros(self.count)])
        start = unit(np.array([0.21, 0.0, -1.0]) + self.bias * along)
        self.p = np.empty((self.count, self.rings, 3))
        self.p[:, 0] = root
        for k in range(1, self.rings):
            self.p[:, k] = self.project(self.p[:, k - 1], start)
        self.prev = self.p.copy()

    def project(self, a, delta):
        # Project to the intersection of an inextensible link and the
        # supporting plane. Preserve length when an end lands on the rug.
        length = self.length / (self.rings - 1)
        d = unit(delta) * length
        zmin = support(a + d)[:, None] + 0.003
        low = d[:, 2:3] + a[:, 2:3] < zmin
        dz = np.clip(zmin - a[:, 2:3], -length, length)
        slide = d[:, :2] + 0.00027 * self.out[:, :2]
        flat = unit(slide) * np.sqrt(np.maximum(0.0, length**2 - dz**2))
        return a + np.where(low, np.c_[flat, dz], d)

    def resolve(self, future, cloth, boxes=None, extent=None, planes=None):
        points = np.ascontiguousarray(future, "f")
        old = np.ascontiguousarray(self.p, "f")
        cloth = np.ascontiguousarray(cloth, "f")
        active = None
        if boxes is not None:
            lo = points.min(axis=(0, 1)) - 0.01
            hi = points.max(axis=(0, 1)) + 0.01
            active = boxes[
                ((boxes[:, :3] + extent >= lo) & (boxes[:, :3] - extent <= hi)).all(
                    axis=1
                )
            ]
        self.lib.fringe_contact(
            points.shape[0] * self.rings,
            self.rings,
            points.ctypes.data,
            old.ctypes.data,
            self.spans.ctypes.data,
            self.clearance.ctypes.data,
            self.n,
            len(self.tri),
            self.tri.ctypes.data,
            cloth.ctypes.data,
            len(active) if active is not None else 0,
            active.ctypes.data if active is not None else None,
            planes.ctypes.data if planes is not None else None,
        )
        future[:] = points

    def advance(self, cloth, boxes=None, extent=None, planes=None):
        root, along = self.edge(cloth)
        # The tied first link follows the hem, limiting back-folds into
        # the cloth. The remaining links can swing on either side.
        grid = cloth.reshape(self.n, self.n, 3)
        last = grid[:, -1] - grid[:, -2]
        outward = np.repeat(last[:-1] + last[1:], 2, axis=0)
        outward = unit(outward - along * np.sum(outward * along, axis=1, keepdims=True))
        if self.p is None:
            self.reset(cloth)
        old = self.p[:, 0].copy()
        for j in range(3):
            vel = (self.p - self.prev) * 0.946
            contact = self.p[..., 2] < support(self.p) + 0.0032
            vel[contact] *= 0.44
            future = self.p + vel
            future[:, :, 2] -= 9.81 * (0.02 / 3) ** 2
            future[:, 0] = old + (root - old) * ((j + 1) / 3)
            for k in range(1, self.rings):
                d = future[:, k] - future[:, k - 1]
                if k == 1:
                    d = unit(d)
                    d += outward * np.maximum(
                        0.0, 0.43 - np.sum(d * outward, axis=1, keepdims=True)
                    )
                else:
                    last_axis = unit(future[:, k - 1] - future[:, k - 2])
                    d = unit(d) + 0.16 * last_axis
                    d += last_axis * np.maximum(
                        0.0, 0.22 - np.sum(d * last_axis, axis=1, keepdims=True)
                    )
                future[:, k] = self.project(future[:, k - 1], d)
            self.resolve(future, cloth, boxes, extent, planes)
            self.prev, self.p = self.p, future

    def draw(self, cloth):
        if self.p is None:
            self.reset(cloth)
        _, along = self.edge(cloth)
        axis = unit(np.gradient(self.p, axis=1))
        # Parallel transport the cross-section so plies follow bends without
        # swapping sides when a tail touches the carpet.
        side = np.empty_like(axis)
        for k in range(self.rings):
            t = axis[:, k]
            side[:, k] = along = unit(
                along - t * np.sum(along * t, axis=1, keepdims=True)
            )
        other = np.cross(axis, side)
        s = np.linspace(0, 1, self.rings)
        spread, phase = self.spread, self.phase
        shift = side[:, None] * np.cos(phase[..., None]) + other[:, None] * np.sin(
            phase[..., None]
        )
        path = (
            self.p[:, None]
            + shift * spread[..., None]
            - axis[:, None] * (self.trim * s**3)[..., None]
        )
        path[:, :, 0] = self.p[:, None, 0]
        path[..., 2] = np.maximum(path[..., 2], support(path) + 0.0013)
        step = np.arange(self.sides) * 2 * np.pi / self.sides
        normal = side[:, None, :, None] * np.cos(step[:, None]) + other[
            :, None, :, None
        ] * np.sin(step[:, None])
        self.data[..., :3] = path[..., None, :] + normal * self.radius[:, None, None]
        xyz = self.data[..., :3]
        xyz[..., 2] = np.maximum(xyz[..., 2], support(xyz) + 0.00024)
        self.data[..., 3:6] = normal
        return self.data.reshape(-1, 8)

"""Track small, loose crust fragments without loading the robot contact solver."""

import mujoco as mj
import numpy as np


class Fragments:
    def __init__(self, env):
        mesh = env.crumbs.reshape(-1, 30, 8)
        self.lib = env.fabrics.items["napkin"].lib
        self.state = np.zeros((len(mesh), 9), "f")
        self.compression = np.zeros((len(mesh), 3), "f")
        self.state[:, :3] = mesh[:, -1, :3]
        self.local = mesh.copy()
        self.local[:, :, :3] -= self.state[:, None, :3]
        self.state[:, 6] = np.linalg.norm(self.local[:, :15:3, :2], axis=2).mean(1)
        self.state[:, 7] = self.local[:, :, 2].max(1)
        # The bowl touches near its centre. A second patch under the
        # handle end leaves room for small flakes beneath the raised neck.
        self.steel = np.array([[-0.046, 0, 0], [0.056, 0, 0.00075], [0.064, 0, 0]])
        self.feet = np.zeros((7 + len(self.steel), 8), "f")
        self.ids = [
            env.m.body(n).id
            for n in ("cup", "counter_cup", *(f"plate{i}" for i in range(5)))
        ]
        self.offset = np.array([0.046 * 1.04, 0.044 * 1.04, *([0.0069] * 5)])[:, None]
        self.feet[:7, 6] = [0.046 * 0.802, 0.044 * 0.802, *([0.0533] * 5)]
        self.feet[7:, 6] = [0.007, 0.006, 0.007]
        self.feet[:, 7] = 0.0002
        self.sheets = [
            c for n in ("napkin", "towel") if (c := env.fabrics.items[n]).enabled
        ]
        self.nodes = np.zeros((sum(len(c.p) for c in self.sheets), 8), "f")
        m = env.m
        bodies = m.geom_bodyid[env.fabrics.pinch.tips.ravel()]
        shapes = [
            mj.mjtGeom.mjGEOM_BOX,
            mj.mjtGeom.mjGEOM_SPHERE,
            mj.mjtGeom.mjGEOM_CAPSULE,
        ]
        self.pads = np.flatnonzero(
            np.isin(m.geom_bodyid, bodies)
            & (m.geom_contype != 0)
            & np.isin(m.geom_type, shapes)
        )
        self.jaws = np.zeros((len(self.pads), 28), "f")
        self.jaws[:, 24:27] = m.geom_size[self.pads]
        assert len(bodies) in (2, 4)
        self.jaws[:, 27] = (m.geom_bodyid[self.pads, None] == bodies).argmax(1)
        self.poses(env.d)
        self.history = {}

    def poses(self, d):
        self.jaws[:, :12] = self.jaws[:, 12:24]
        self.jaws[:, 12:15] = d.geom_xpos[self.pads]
        self.jaws[:, 15:24] = (
            d.geom_xmat[self.pads].reshape(-1, 3, 3).transpose(0, 2, 1).reshape(-1, 9)
        )
        self.feet[:, :3] = self.feet[:, 3:6]
        self.feet[:7, 3:6] = d.xpos[self.ids] - self.offset * d.xmat[self.ids, 2::3]
        b = d.body("teaspoon")
        self.feet[7:, 3:6] = self.steel @ b.xmat.reshape(3, 3).T + b.xpos
        self.nodes[:, :3] = self.nodes[:, 3:6]
        start = 0
        for c in self.sheets:
            nodes = self.nodes[start : start + len(c.p)]
            nodes[:, 3:6] = c.p
            nodes[:, 6] = 0.011 if c.name == "napkin" else 0.009
            nodes[:, 7] = c.skin
            start += len(c.p)

    def render_mesh(self):
        """Subdivide once per layout. Adjacent faces share the same broken edges."""
        if not hasattr(self, "crust"):
            # A unit direction and tint identify a point independently of its
            # incident triangle. Warp radially so the shell remains closed.
            p = self.local[:, :, :3].reshape(len(self.local), 10, 3, 3).astype(float)
            center = self.state[:, None, None, 7] * 0.36
            seed = self.local[:, 0, 6, None, None]
            for level in range(2):
                mid = (p + np.roll(p, -1, axis=2)) * 0.5
                q = mid.copy()
                q[..., 2] -= center
                phase = (q @ [3.1, 6.7, 5.9]) / self.state[
                    :, None, None, 6
                ] + seed * 173
                noise = np.sin(phase * (level + 1)) * np.cos(phase * 3.92)
                mid += q * (noise * (0.29 if level == 0 else 0.18))[..., None]
                mid[..., 2] = np.clip(mid[..., 2], 0, self.state[:, None, None, 7])
                a, b, c = p.transpose(2, 0, 1, 3)
                u, v, w = mid.transpose(2, 0, 1, 3)
                p = np.stack([a, u, w, u, b, v, w, v, c, u, v, w], axis=2).reshape(
                    len(p), -1, 3, 3
                )
            a, b, c = p.transpose(2, 0, 1, 3)
            normal = np.cross(b - a, c - a)
            normal /= np.linalg.norm(normal, axis=2, keepdims=True)
            tint = seed + 0.19 * np.sin(
                (p @ [5.9, 9.3, 4.5]) / self.state[:, None, None, 6] + seed * 42
            )
            tint += 0.21 * (p[..., 2] / self.state[:, None, None, 7] - 0.5)
            self.crust = np.zeros((*p.shape[:3], 8), "f")
            self.crust[..., :3] = p
            self.crust[..., 3:6] = normal[:, :, None, :]
            self.crust[..., 6] = np.clip(tint, 0, 1)
        mesh = self.crust.copy()
        for i in np.flatnonzero(self.compression.any(1)):
            # Fit each side of the irregular shell to the estimated gap.
            strain = np.linalg.norm(self.compression[i])
            axis = self.compression[i] / strain
            xyz = mesh[i, ..., :3]
            along = xyz @ axis
            half = self.state[i, 6] * (1 - strain)
            xyz += (
                (np.where(along > 0, half / along.max(), -half / along.min()) - 1)
                * along
            )[..., None] * axis
            a, b, c = xyz.transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            mesh[i, ..., 3:6] = (
                normals / np.linalg.norm(normals, axis=1, keepdims=True)
            )[:, None, :]
        mesh[..., :3] += self.state[:, None, None, :3]
        mesh[..., 7] = self.state[:, None, None, 8]
        return mesh.reshape(-1, 8)

    def step(self, env):
        self.poses(env.d)
        pools = env.tea.pools + env.tea.clear_pools
        film = np.empty((len(pools), 5), "f")
        for i, p in enumerate(pools):
            film[i, :3] = p[:3]
            film[i, 3:] = p[4], p[4] - self.history.get(id(p), (None, 0))[1]
        self.history = {id(p): (p, p[4]) for p in pools}
        old = self.state.copy()
        strain = self.compression.copy()
        self.lib.sweep_crumbs(
            len(old),
            self.state.ctypes.data,
            len(self.feet),
            self.feet.ctypes.data,
            len(self.nodes),
            self.nodes.ctypes.data,
            len(film),
            film.ctypes.data,
            len(self.jaws),
            self.jaws.ctypes.data,
            self.compression.ctypes.data,
        )
        if np.array_equal(old, self.state) and np.array_equal(strain, self.compression):
            return
        mesh = self.local.copy()
        mesh[:, :, :3] += self.state[:, None, :3]
        mesh[:, :, 7] = self.state[:, None, 8]
        env.crumbs = mesh.reshape(-1, 8)

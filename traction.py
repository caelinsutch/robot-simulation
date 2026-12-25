"""Position-dependent sliding friction for ceramic feet on the work surfaces."""

from xml.etree.ElementTree import SubElement

import numpy as np

# Foot geometry follows ceramic_contact.install. Center radius, bottom
# height and radial band width are in metres in each body's own frame.
WARE = {
    "cup": (6, 0.771 * 0.046, -1.04 * 0.046, 0.062 * 0.046),
    "counter_cup": (6, 0.771 * 0.044, -1.04 * 0.044, 0.062 * 0.044),
    **{f"plate{i}": (8, 0.0518, -0.0069, 0.003) for i in range(5)},
}
TOPS = (
    "worktop",
    "counter_left",
    "counter_right",
    "counter_front",
    "counter_back",
    "cooktop",
)


def install(room, contact):
    """Split support pairs so that grip and stack friction stay independent."""
    for name, (n, *_) in WARE.items():
        for j in range(n):
            label = f"{name}_foot_{j}"
            geom = room.find(f".//geom[@name='{label}']")
            mu, twist, roll = geom.get("friction").split()
            for surface in TOPS:
                SubElement(
                    contact,
                    "pair",
                    name=f"{surface}_{label}",
                    geom1=surface,
                    geom2=label,
                    condim="3",
                    friction=f"{mu} {mu} {twist} {roll} {roll}",
                    solref=geom.get("solref"),
                    solimp=geom.get("solimp"),
                )


def depth(xy, top, marks, pools):
    """Approximate film thickness in metres at world XY sample positions."""
    h = np.zeros(len(xy))
    for x, y, z, v, r in pools:
        if abs(z - top) > 0.001 or r <= 0 or v <= 0:
            continue
        d2 = (xy[:, 0] - x) ** 2 + (xy[:, 1] - y) ** 2
        h += np.maximum(0, 1 - d2 / r**2) * (2 * v / (np.pi * r * r))
    for p in marks:
        if abs(p.top - top) > 0.001 or not p.water:
            continue
        # Distance to the annulus swept along the segment, matching
        # rinsedFoot in patina.glsl. A wiped sector contributes no water.
        a = xy - p.start
        hit = np.flatnonzero((abs(a[:, 0]) < 0.063) & (abs(a[:, 1]) < 0.063))
        if not hit.size:
            continue
        a = a[hit]
        step = p.end - p.start
        b = a - step
        q = a - np.clip(a @ step / max(step @ step, 1e-12), 0, 1)[:, None] * step
        d = np.maximum(
            np.linalg.norm(q, axis=1) - p.radius,
            p.radius - np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)),
        )
        arc = np.arctan2(a[:, 1] + b[:, 1], a[:, 0] + b[:, 0]) * (
            len(p.film) / (2 * np.pi)
        )
        left = np.floor(arc).astype(int)
        water = p.film[left] + (arc - left) * (p.film[left + 1] - p.film[left])
        h[hit] += water * (len(p.film) / p.area()) * np.clip((0.002 - d) / 0.001, 0, 1)
    return h


class Traction:
    """Integrate across each foot section before stepping the contact solver."""

    def __init__(self, m):
        self.m = m
        pairs = []
        points = []
        bodies = []
        for name, (count, r, z, width) in WARE.items():
            for j in range(count):
                pairs.append([m.pair(f"{s}_{name}_foot_{j}").id for s in TOPS])
                bodies.append(m.body(name).id)
                angle = 2 * np.pi * (j + np.linspace(-0.45, 0.45, 9)) / count
                rr = np.array([r - width * 0.32, r + width * 0.32])[:, None]
                points.append(
                    np.stack(
                        np.broadcast_arrays(rr * np.cos(angle), rr * np.sin(angle), z),
                        -1,
                    ).reshape(-1, 3)
                )
        self.pairs = np.array(pairs)
        self.local = np.array(points)
        self.bodies = np.array(bodies)
        self.ware = np.unique(self.bodies)
        self.dry = m.pair_friction[self.pairs, 0].copy()
        # Sample ceramic moisture at the same locations as the surface film.
        from footprints import SECTORS

        pts = self.local[:12].reshape(2, -1, 3)
        arc = np.arctan2(pts[:, :, 1], pts[:, :, 0]) * (SECTORS / (2 * np.pi))
        self.left = np.floor(arc).astype(int)
        self.blend = arc - self.left
        self.base = np.zeros(self.local.shape[:2])
        self.restore()

    def restore(self):
        self.m.pair_friction[self.pairs, :2] = self.dry[..., None]

    def sync(self, d, tea):
        f = tea.feet
        if f is None:
            self.restore()
            return
        # Independent of the amount of tea in the mug. A damp ceramic
        # foot carries moisture away from the print it initially made.
        h = f.remaining * f.remaining.shape[1] / f.area[:, None]
        left = np.take_along_axis(h, self.left, 1)
        right = np.take_along_axis(h, self.left + 1, 1)
        self.base[:12] = (left + self.blend * (right - left)).reshape(
            self.base[:12].shape
        )
        marks = [p for p in f.marks if p.water]
        pools = tea.pools + tea.clear_pools
        if not self.base.any() and not marks and not pools:
            self.restore()
            return
        axis = d.xmat[self.bodies].reshape(-1, 3, 3)
        world = (
            np.einsum("ijk,ilk->ilj", axis, self.local) + d.xpos[self.bodies, None, :]
        )
        mu = self.dry.copy()
        # Illustrative lubricated limits for sealed walnut and smooth stone.
        for z, columns, limit in (
            (0.74, slice(0, 1), 0.32),
            (0.94, slice(1, 5), 0.275),
            (0.964, slice(5, 6), 0.23),
        ):
            touching = (abs(world[:, :, 2] - z) < 0.004) & (axis[:, 2, 2:3] > 0.97)
            if not touching.any():
                continue
            film = np.zeros(touching.shape)
            film[touching] = depth(world[touching, :2], z, marks, pools)
            film += self.base
            coverage = np.where(touching, 1 - np.exp(-film / 0.000043), 0)
            share = coverage.sum(axis=1) / np.maximum(1, touching.sum(axis=1))
            mu[:, columns] += (limit - mu[:, columns]) * share[:, None]
        self.m.pair_friction[self.pairs, :2] = mu[..., None]
        return True

    def moving(self, d):
        # Skip repeated sampling for settled ware. Free-joint velocities
        # are current even immediately after the integration stage.
        q = d.qvel[
            self.m.jnt_dofadr[self.m.body_jntadr[self.ware], None] + np.arange(6)
        ]
        return np.max(abs(q[:, :3])) > 0.01 or np.max(abs(q[:, 3:])) > 0.2

"""Area shadows and diffuse return through the entry. Geometry in metres."""

from functools import lru_cache

import numpy as np

GLOBE = np.array([4.13, 0.89, 2.368])
POWER = np.array([1.55, 1.01, 0.57])
# The 960-wide depth atlas already holds the rug and kitchen shadow tiles.
ROW = 3220
SIZE = 960
HEIGHT = ROW + SIZE + 2 * 320
NEAR, FAR = 0.112, 4.95
# The six emitters sit just in front of the frame and baseboard.
SOURCES = np.array(
    [[4.71, 0.495 + 0.79 * i, (j + 0.5) * 2.5 / 3] for j in range(3) for i in range(2)]
)


@lru_cache
def return_power():
    """Integrate the globe over a diffuse enclosure with an open doorway.

    Divide the print wall into six groups. Each output already includes
    the reflected cosine integral and area / pi for one group.
    """
    points, normals, areas, albedos, labels = [], [], [], [], []
    lower = np.array([3.55, 0.10, 0.0])
    upper = np.array([4.79, 1.68, 2.5])
    for axis in range(3):
        for side in (-1, 1):
            lo, hi = lower.copy(), upper.copy()
            dims = [j for j in range(3) if j != axis]
            counts = np.array([6, 8, 12])
            counts[axis] = 1
            step = (hi - lo) / counts
            normal = np.zeros(3)
            normal[axis] = -side
            for ijk in np.ndindex(tuple(counts)):
                p = lo + (np.array(ijk) + 0.5) * step
                p[axis] = (hi if side == 1 else lo)[axis]
                _, y, z = p
                label = -1
                color = [0.42, 0.489, 0.432]
                if axis == 0 and side < 0 and abs(y - 0.89) < 0.482 and z < 2.15:
                    continue
                if axis == 0 and side > 0:
                    label = (ijk[2] // 4) * 2 + ijk[1] // 4
                    if abs(y - 0.89) < 0.34 and abs(z - 1.39) < 0.446:
                        color = (
                            [0.28, 0.33, 0.26]
                            if abs(y - 0.89) < 0.239 and abs(z - 1.39) < 0.326
                            else [0.82, 0.728, 0.567]
                        )
                if axis == 2:
                    color = [0.336, 0.296, 0.229] if side < 0 else [0.72, 0.71, 0.63]
                points.append(p)
                normals.append(normal)
                albedos.append(color)
                areas.append(step[dims].prod())
                labels.append(label)
    p, n, area, rho = (
        np.array(points),
        np.array(normals),
        np.array(areas),
        np.array(albedos),
    )
    ray = GLOBE - p
    d2 = (ray * ray).sum(1)
    direct = (
        POWER * (np.maximum(0, (ray * n).sum(1)) / (np.sqrt(d2) * (0.42 + d2)))[:, None]
    )
    # Reciprocal form factors between inward facing patches. Bound close
    # corner coupling and leave the missing solid angle at the doorway open.
    delta = p[None, :, :] - p[:, None, :]
    cos = np.maximum(0, np.einsum("ijk,ik->ij", delta, n))
    r2 = np.sum(delta**2, axis=2)
    exchange = cos * cos.T / (np.pi * r2**2 + area[:, None] * area[None, :] * 0.25)
    exchange /= max(1, (exchange @ area).max())
    outgoing = direct * rho
    for _ in range(6):
        outgoing = rho * (direct + exchange @ (area[:, None] * outgoing))
    return np.array(
        [
            np.sum(
                outgoing[np.array(labels) == i] * area[np.array(labels) == i, None],
                axis=0,
            )
            / np.pi
            for i in range(6)
        ],
        "f",
    )


class LandingLight:
    def __init__(self, r, projection, matrix):
        self.tiles = []
        self.frames = []
        positions = np.vstack([GLOBE, SOURCES])
        for i, p in enumerate(positions):
            if i == 0:
                f = np.array([-1.0, 0.0, -1.0]) / np.sqrt(2)
                slope = 1.38
                tile = (0, ROW, SIZE, SIZE)
            else:
                f = np.array([-1.0, 0.0, 0.0])
                slope = 1.64
                tile = ((i - 1) % 3 * 320, ROW + SIZE + (i - 1) // 3 * 320, 320, 320)
            right = np.array([0.0, 1.0, 0.0])
            up = np.cross(right, f)
            vp, _ = projection(p, right, up, f, slope, 1.0, NEAR, FAR)
            self.frames.append(matrix(vp))
            self.tiles.append(tile)
        self.power = return_power()
        self.positions = positions
        for prog in (r.surface, r.transfer.patch):
            self.bind(prog)

    def bind(self, prog):
        prog["hallVP"].write(b"".join(self.frames))
        prog["hallSources"].write(self.positions.astype("f").tobytes())
        prog["hallTiles"].write(np.array(self.tiles, "i").tobytes())
        prog["hallRange"].value = (NEAR, FAR)
        prog["hallPower"].write(self.power.tobytes())

    def update(self, r, poses):
        # Receiver and caster volumes. Always include the composite landing
        # and the door, whose render batches extend beyond their proxies.
        m, d = r.env.m, r.env.d
        if float(d.joint("entry").qpos[0]) <= 0.003:
            return
        basis = d.geom_xmat.reshape(-1, 3, 3)
        center = d.geom_xpos + np.einsum("ijk,ik->ij", basis, m.geom_aabb[:, :3])
        radius = np.einsum("ijk,ik->ij", abs(basis), m.geom_aabb[:, 3:])
        hi, lo = center + radius, center - radius
        keep = (
            (hi[:, 0] > 0.85) & (hi[:, 1] > -1.6) & (lo[:, 1] < 3.0) & (lo[:, 2] < 2.56)
        )
        active = []
        for i, _, mesh, *_ in r.draws:
            if i in r.fabrics:
                if not r.fabrics[i][0].enabled:
                    continue
            elif i not in r.entry_parts and not keep[i]:
                continue
            active.append((i, mesh))
        r.depth["pad"] = -1
        for tile, vp in zip(self.tiles, self.frames, strict=True):
            r.ctx.viewport = tile
            r.depth["vp"].write(vp)
            for i, mesh in active:
                r.depth["model"].write(poses[i])
                mesh.render()

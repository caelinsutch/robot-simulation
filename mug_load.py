"""Quasi-static liquid mass properties in the moving ceramic frame."""

import mujoco as mj
import numpy as np

NODES, WEIGHTS = np.polynomial.legendre.leggauss(20)
EYE = np.eye(3)


def inertia(cov):
    return np.trace(cov) * EYE - cov


def moments(level, n, radius):
    """Centroid and covariance of the submerged frustum in body coordinates."""
    c = n[2]
    s = np.linalg.norm(n[:2])
    # Split at both tangencies so even a nearly horizontal plane cuts cleanly.
    slope = 0.04 / 1.83
    bounds = [0.25, 2.08]
    for sign in (-1, 1):
        denom = c + sign * s * slope
        if abs(denom) > 1e-12:
            z = (level - sign * s * (0.87 - 0.25 * slope)) / denom
            if 0.25 < z < 2.08:
                bounds.append(z)
    bounds.sort()
    dz = np.diff(bounds)[:, None] * 0.5
    z = (np.array(bounds[:-1])[:, None] + dz * (1 + NODES)).ravel()
    r = 0.87 + slope * (z - 0.25)
    w = (dz * WEIGHTS).ravel() * r * r
    # x points along the horizontal component of the plane normal.
    u = np.clip((level - z * c) / (max(s, 1e-14) * r), -1, 1)
    b = np.sqrt(1 - u * u)
    a = np.arccos(-u)
    area = a + u * b
    mx = -2 / 3 * b**3 * r
    xx = 0.25 * (a + u * b * (2 * u * u - 1))
    z -= 1.045
    volume = w @ area
    if volume < 1e-14:
        return np.array([0, 0, -0.795 if c >= 0 else 1.035]) * radius, np.zeros((3, 3))
    mean = np.array([w @ mx, 0, w @ (area * z)]) / volume
    xz = w @ (mx * z)
    second = (
        np.array(
            [
                [w @ (xx * r * r), 0, xz],
                [0, w @ ((area - xx) * r * r) / 3, 0],
                [xz, 0, w @ (area * z * z)],
            ]
        )
        / volume
    )
    x, y = n[:2] / s if s > 1e-14 else (1, 0)
    rot = radius * np.array([[x, -y, 0], [y, x, 0], [0, 0, 1]])
    return rot @ mean, rot @ (second - np.outer(mean, mean)) @ rot.T


class MugLoads:
    def __init__(self, m):
        self.model = m
        self.scratch = mj.MjData(m)
        self.dry = {}
        self.previous = {}
        self.bounds = {}
        for name in ("cup", "counter_cup"):
            i = m.body(name).id
            start = m.body_bvhadr[i]
            nodes = slice(start, start + m.body_bvhnum[i])
            self.bounds[i] = (nodes, m.bvh_aabb[nodes].copy())
            self.dry[name] = (
                m.body_mass[i],
                m.body_ipos[i].copy(),
                m.body_inertia[i].copy(),
                m.body_iquat[i].copy(),
            )

    def sync(self, d, cups):
        m = self.model
        changed = False
        for cup in cups:
            i = m.body(cup.name).id
            normal = d.xmat[i].reshape(3, 3).T @ cup.normal
            water = 1000 * cup.volume
            last, plane, immersed = self.previous.get(i, (-1, normal, False))
            if (
                not immersed
                and cup.block_water is None
                and water == last
                and (not water or np.linalg.norm(normal - plane) < 1e-4)
            ):
                continue
            self.previous[i] = water, normal, cup.block_water is not None
            changed = True
            dry, center, principal, quat = self.dry[cup.name]
            total = dry + water
            m.body_mass[i] = total
            nodes, dry_bounds = self.bounds[i]
            if not water:
                m.bvh_aabb[nodes] = dry_bounds
                m.body_ipos[i], m.body_inertia[i], m.body_iquat[i] = (
                    center,
                    principal,
                    quat,
                )
                continue
            com, cov = moments(cup.level, normal, cup.r)
            if cup.block_water is not None:
                # Subtract the solid from the filled frustum in raw moments.
                # Keep the actual liquid mass when it briefly crests the rim.
                volume, pos, second = cup.block_water
                ratio = volume / cup.volume
                raw = cov + np.outer(com, com)
                shifted = com + ratio * (com - pos)
                corrected = raw + ratio * (raw - second) - np.outer(shifted, shifted)
                # Very shallow puddles can be below the quadrature resolution.
                if np.linalg.eigvalsh(corrected).min() >= 0:
                    com, cov = shifted, corrected
            delta = com - center
            m.body_ipos[i] = center + water / total * delta
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, quat)
            rot = rot.reshape(3, 3)
            # Parallel axis terms for the pair, about their combined center.
            tensor = (rot * principal) @ rot.T + water * inertia(
                cov + dry / total * np.outer(delta, delta)
            )
            values, axes = np.linalg.eigh(tensor)
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            m.body_inertia[i] = values
            mj.mju_mat2Quat(m.body_iquat[i], axes.ravel())
            # MuJoCo stores each body's collision tree in its inertial
            # frame. Re-express the original boxes in the new axes, always
            # starting from dry bounds so repeated tilts never inflate them.
            change = rot.T @ axes
            bounds = m.bvh_aabb[nodes]
            bounds[:, :3] = (
                dry_bounds[:, :3] @ change + (center - m.body_ipos[i]) @ axes
            )
            bounds[:, 3:] = dry_bounds[:, 3:] @ np.abs(change)
        if changed:
            # Rebuild subtree weights and solver constants without resetting live poses.
            mj.mj_setConst(m, self.scratch)
            mj.mj_forward(m, d)

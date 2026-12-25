"""One profile for the block renderer and the MuJoCo convex hull."""

import numpy as np

HALF = np.full(3, 0.025)
ROUNDING = 0.00125


def rounded_block(half=HALF, radius=ROUNDING):
    """Sample a box swept by a sphere, preserving all six support planes."""
    vertices = []
    triangles = []

    def steps(size):
        inner = size - radius
        edge = inner + np.linspace(0.0, radius, 6)
        return np.r_[-edge[::-1], edge]

    for axis in range(3):
        j, k = (axis + 1) % 3, (axis + 2) % 3
        x, y = np.meshgrid(steps(half[j]), steps(half[k]))
        for sign in (-1, 1):
            p = np.empty((x.size, 3))
            p[:, axis] = sign * half[axis]
            p[:, j], p[:, k] = x.ravel(), y.ravel()
            core = np.clip(p, -half + radius, half - radius)
            normal = p - core
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            grid = np.arange(x.size).reshape(x.shape)[:-1, :-1].reshape(-1, 1)
            w = x.shape[1]
            f = (grid + [0, 1, w + 1, 0, w + 1, w]).reshape(-1, 3)
            triangles.append((f if sign > 0 else f[:, ::-1]) + len(vertices) * len(p))
            vertices.append(np.c_[core + normal * radius, normal, p[:, [j, k]]])
    return np.vstack(vertices), np.vstack(triangles)

"""Deforming bias-covered cord sewn through a pillow's shared edge."""

import numpy as np

SIDES = 10
angle = np.arange(SIDES) * (2 * np.pi / SIDES)
COS = np.cos(angle).astype("f")[None, :, None]
SIN = np.sin(angle).astype("f")[None, :, None]


def unit(v):
    return v / np.maximum(1e-10, np.linalg.norm(v, axis=1, keepdims=True))


class Welt:
    def __init__(self, piece):
        self.start = len(piece.vbo)
        self.radius = 0.00105 if piece.name == "pillow3" else 0.00215
        self.offset = 0.26
        self.projection = self.radius * (1 + self.offset)
        n = int(np.sqrt(len(piece.ids) // 2))
        grid = np.arange(n * n).reshape(n, n)
        boundary = np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]
        edge = {
            tuple(pair): i + len(piece.ids) for i, pair in enumerate(piece.panel_edges)
        }
        mid = [
            edge[tuple(sorted(pair))] for pair in zip(boundary, np.roll(boundary, -1))
        ]
        self.path = np.column_stack((boundary, mid)).ravel()
        # Carry the edge dye onto the bias strip. The extra U tile selects
        # the cord shader without altering the underlying panel texture.
        self.source = np.repeat(self.path, SIDES)
        trim = np.zeros((len(self.source), 8), "f")
        uv = piece.vbo[self.path, 6:]
        center = 0.5 * (uv.max(0) + uv.min(0))
        trim[:, 6:] = (
            uv[:, None, :] + (center - uv)[:, None, :] * (0.016 + 0.011 * SIN)
        ).reshape(-1, 2)
        trim[:, 6] += 1
        piece.vbo = np.vstack([piece.vbo, trim])
        a = np.arange(len(trim), dtype="i").reshape(-1, SIDES) + self.start
        b = np.roll(a, -1, axis=0)
        c = np.roll(b, -1, axis=1)
        d = np.roll(a, -1, axis=1)
        face = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
        piece.faces = np.vstack([piece.faces, face])

    def update(self, vbo):
        # Work directly on the same Hermite edge as the panels. Project
        # the smoothed cover normal perpendicular to the tangent to prevent
        # accumulated frame twist when the pillow is spun or inverted.
        rim = vbo[self.path]
        p = rim[:, :3]
        prev = np.roll(p, 1, axis=0)
        following = np.roll(p, -1, axis=0)
        forward, back = unit(following - p), unit(p - prev)
        tangent = unit(forward + back)
        n = rim[:, 3:6]
        n = n + 0.5 * (np.roll(n, 1, axis=0) + np.roll(n, -1, axis=0))
        lateral = unit(np.cross(n, tangent))
        outward = np.cross(tangent, lateral)
        # Cinch the bead on sharp corners. Leave part of the diameter
        # embedded so the strip remains joined under a tight pinch.
        bend = np.linalg.norm(forward - back, axis=1)
        span = np.minimum(
            np.linalg.norm(p - prev, axis=1), np.linalg.norm(following - p, axis=1)
        )
        radius = np.minimum(self.radius, 0.72 * span / np.maximum(0.01, bend))
        normal = outward[:, None, :] * COS + lateral[:, None, :] * SIN
        target = vbo[self.start :].reshape(-1, SIDES, 8)
        target[:, :, :3] = p[:, None, :] + radius[:, None, None] * (
            normal + self.offset * outward[:, None, :]
        )
        target[:, :, 3:6] = normal

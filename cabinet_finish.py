"""Machined pulls and routed drawer faces in the articulated body's frame."""

from functools import lru_cache

import mujoco as mj
import numpy as np

from joinery import parts
from tableware import grid


def combine(pieces):
    vertices, faces = [], []
    offset = 0
    for v, f in pieces:
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.vstack(vertices), np.vstack(faces)


def turning(profile, axis, offset, segments=32):
    """Lathe section in mm. Preserve a continuous circumferential brush coordinate."""
    t = np.arange(segments) * (2 * np.pi / segments)
    r, z = np.asarray(profile).T[:, :, None] * 0.001
    p = np.stack(np.broadcast_arrays(r * np.cos(t), r * np.sin(t), z), axis=-1)
    # Split the UV seam after computing the periodic normals.
    uv = np.stack(np.broadcast_arrays(z, t / (2 * np.pi)), axis=-1)
    v, f = grid(p, uv)
    seam = (f % segments).max(1) == segments - 1
    extra = np.arange(0, len(v), segments)
    f = np.where(seam[:, None] & (f % segments == 0), len(v) + f // segments, f)
    copy = v[extra].copy()
    copy[:, 7] = 1
    v = np.vstack([v, copy])
    for start in (0, 3):
        v[:, start : start + 3] = np.roll(v[:, start : start + 3], axis - 2, axis=1)
    v[:, :3] += offset
    # Cap normals point along the machining axis.
    for row, sign in [(0, -1), (len(profile) - 1, 1)]:
        ids = np.r_[row * segments + np.arange(segments), len(profile) * segments + row]
        v[ids, 3:6] = 0
        v[ids, 3 + axis] = sign
    # Each pole has coincident vertices so its cap can share the UV seam.
    a, b, c = v[f, :3].transpose(1, 0, 2)
    return v, f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-13]


@lru_cache
def hardware(owner):
    centers, stock = parts()
    pieces = []
    for name, mat, pos, size in stock:
        if name != owner or mat != "brass":
            continue
        offset = np.subtract(pos, centers[name])
        axis = np.argmax(size)
        length = size[axis] * 1000
        if axis == 1:
            # Central spindle, neck and foot rosette against the face.
            start = -length + 5
            end = 30 if owner.startswith("drawer") else 19
            section = [
                (0, start),
                (6.7, start),
                (6.7, start + 4),
                (6, start + 5),
                (6, end - 8),
                (6.4, end - 7),
                (7.8, end - 6),
                (7.8, end - 5),
                (7.2, end - 4.7),
                (7.2, end - 4.3),
                (9.6, end - 4),
                (11, end - 3),
                (11.2, end - 2),
                (11.2, end),
                (0, end),
            ]
        else:
            # Rolled ends, thin turned grooves and a central textured grip.
            end = [
                (0, length),
                (6.9, length),
                (7.8, length - 0.25),
                (8.6, length - 0.94),
                (8.9, length - 1.8),
                (8.9, length - 4.1),
                (8.45, length - 4.45),
                (8.45, length - 5),
                (8.9, length - 5.4),
                (8.9, length - 8),
                (8.47, length - 8.6),
                (8.47, length - 27),
                (8, length - 27.4),
                (8, length - 28),
                (8.45, length - 28.4),
            ]
            section = [(r, -z) for r, z in end] + end[::-1]
        v, f = turning(section, axis, offset)
        if axis == 1:
            v[:, 6] += 2
        else:
            v[:, 6] /= (length - 29) * 0.001
        pieces.append((v, f))
    return combine(pieces)


@lru_cache
def front(upper=False):
    # Successive loops go from the back through the eased edge, narrow
    # surrounding frame and sloping bevel into the recessed field.
    profile = (
        np.array(
            [
                (5, -19),
                (2.4, -19),
                (0.8, -18.5),
                (0.15, -17.7),
                (0, -16.6),
                (0, 16.1),
                (0.25, 17.3),
                (0.91, 18.24),
                (1.9, 18.83),
                (3, 19),
                (6, 19),
                (27, 19),
                (29, 19),
                (30, 18.8),
                (30.7, 18.1),
                (31, 17),
                (31, 15.7),
                (32, 15),
                (34.8, 13.3),
                (35.4, 12.5),
                (36, 12.1),
                (37, 12),
                (40, 12),
            ]
        )
        * 0.001
    )
    a, b = 0.301, 0.128
    if upper:
        a, b = 0.277, 0.444
        profile[:, 0] += np.where(profile[:, 0] > 0.01, 0.042, 0)
        profile[:, 1] -= 0.007 * np.sign(profile[:, 1])
    inset, depth = profile.T[:, :, None]
    t = np.concatenate([np.linspace(0, np.pi / 2, 6) + k * np.pi / 2 for k in range(4)])
    sx = np.repeat([1, -1, -1, 1], 6)
    sz = np.repeat([1, 1, -1, -1], 6)
    radius = np.where(inset < 0.01, 0.004, 0.005)
    x = (a - inset - radius) * sx + radius * np.cos(t)
    z = (b - inset - radius) * sz + radius * np.sin(t)
    xyz = np.stack(np.broadcast_arrays(x, -depth, z), axis=-1)
    v, f = grid(xyz, xyz[:, :, [0, 2]])
    # Back and centre fields share boundary vertices with the routed profile.
    for row, sign in [(0, 1), (len(profile) - 1, -1)]:
        idx = np.arange(len(t)) + row * len(t)
        v[idx, 3:6] = [0, sign, 0]
        cap = np.column_stack([np.full(len(t) - 2, idx[0]), idx[1:-1], idx[2:]])
        f = np.vstack([f, cap[:, ::-1] if sign == 1 else cap])
    if upper:
        # Split at the front edge of the return. Unwrap the thickness
        # into the back veneer so the edge samples a full strip of wood.
        split = 5 * len(t)
        rear = f.min(axis=1) < split
        f[rear] = np.where(f[rear] >= split, f[rear] + len(v) - split, f[rear])
        v = np.vstack([v, v[split : split + len(t)]])
        ids = np.unique(f[rear])
        v[ids, 6:8] += v[ids, 3:6:2] * (0.012 - v[ids, 1:2])
        v[ids, 7] += 2
    return v, f


def mesh(m, i, owner, material):
    vertices, f = (
        hardware(owner) if material == "brass" else front(material == "apt_oak")
    )
    v = vertices.copy()
    if material == "apt_oak":
        index = int(owner[-1])
        v[:, 0] += 0.277 * (-1 if index % 2 else 1)
        # Encode the cut number outside the local half-width.
        v[:, 6] += index
    q = np.empty(9)
    mj.mju_quat2Mat(q, m.geom_quat[i])
    rot = q.reshape(3, 3)
    v[:, :3] = (v[:, :3] - m.geom_pos[i]) @ rot
    v[:, 3:6] = v[:, 3:6] @ rot
    return v.astype("f"), f.astype("i")

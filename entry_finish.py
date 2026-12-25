"""Finish carpentry on the two cutaway walls and the entry door."""

import mujoco as mj
import numpy as np

from cabinet_finish import combine, turning
from tableware import grid, unit


def layout(door):
    # The wall normal and rail widths are shared by geometry and contacts.
    if door:
        for a, b in ((0.15, 0.8), (0.93, 1.15), (1.28, 2.03)):
            yield True, 3.396, 0.89, (a + b) / 2, 0.367, (b - a) / 2 + 0.015
        return
    for east, start, end, count in (
        (False, -3.43, 3.45, 6),
        (True, -2.95, 0.34, 3),
        (True, 1.44, 2.93, 2),
    ):
        width = (end - start) / count
        for index in range(count):
            yield (
                east,
                3.45 if east else -2.95,
                start + (index + 0.5) * width,
                0.552,
                width / 2 - 0.06,
                0.314,
            )


def contacts(w, collider, leaf, hinge):
    for door in (False, True):
        for idx, (east, wall, u, z, w2, h2) in enumerate(layout(door)):
            for side in (-1, 1):
                for vertical in (False, True):
                    x = wall - 0.0085 if east else wall + 0.0085
                    y = u + (w2 - 0.011) * side if vertical else u
                    center = (x, y, z if vertical else z + (h2 - 0.011) * side)
                    half = (
                        0.0085,
                        0.011 if vertical else w2 - 0.022,
                        h2 if vertical else 0.011,
                    )
                    if not east:
                        center = (center[1], center[0], center[2])
                        half = (half[1], half[0], half[2])
                    name = f"molding_{int(door)}_{idx}_{side}_{int(vertical)}"
                    if door:
                        collider(
                            leaf,
                            "box",
                            np.subtract(center, hinge),
                            half,
                            mass=0,
                            group="2",
                            rgba=".12 .23 .17 1",
                            priority="1",
                            name=name,
                        )
                    else:
                        collider(w, "box", center, half, priority="1", name=name)


def panels(door=False):
    # From outside to inside, (offset, projection) in mm. Form a small
    # bead, quirk and ovolo, running each section through the four mitres.
    section = (
        np.array(
            [
                (0, -1),
                (0, 6),
                (0.4, 7.4),
                (1.5, 8.5),
                (2.8, 8.8),
                (4, 8.3),
                (5, 7),
                (5.6, 6.8),
                (6.1, 7.3),
                (6.1, 11),
                (6.7, 12),
                (7.6, 12.4),
                (9.6, 12.4),
                (10.4, 12.9),
                (11.3, 14.9),
                (12.6, 16.2),
                (14.2, 16.9),
                (16, 17),
                (17.4, 16.2),
                (18.5, 14.7),
                (18.9, 12.2),
                (19.5, 11.6),
                (20.7, 11.6),
                (21.6, 11.1),
                (22, 10),
                (22, -1),
            ]
        )
        * 0.001
    )
    corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
    shapes = []
    for east, wall, u0, z0, w2, h2 in layout(door):
        points = corners[None, :, :] * (np.array([w2, h2]) - section[:, None, :1]) + [
            u0,
            z0,
        ]
        u, z = points.transpose(2, 0, 1)
        depth = section[:, 1, None]
        world = (wall - depth, u, z) if east else (u, wall + depth, z)
        xyz = np.stack(np.broadcast_arrays(*world), axis=-1)
        for k in range(4):
            rail = xyz[:, [k, (k + 1) % 4]]
            along = rail[:, 1] - rail[:, 0]
            cross = unit(np.cross(along[:-1], np.diff(rail.mean(axis=1), axis=0)))
            normals = unit(np.vstack([cross[0], cross[:-1] + cross[1:], cross[-1]]))
            st = np.stack(
                np.broadcast_arrays(section[:, :1], np.array([0.0, 1.0])), axis=-1
            )
            verts = np.concatenate(
                [rail, np.repeat(normals[:, None], 2, axis=1), st], axis=-1
            )
            faces = 2 * np.arange(len(section) - 1)[:, None] + [0, 1, 3, 0, 3, 2]
            shapes.append((verts.reshape(-1, 8), faces.reshape(-1, 3)))
    return combine(shapes)


def lever(moving=None):
    # Stamped plate with rolled shoulders, two countersunk screws and
    # separate spindle, key escutcheon and tapered handle.
    a = np.arange(96) * np.pi / 48
    r, x = np.array(
        [
            (0, -2),
            (0.94, -2),
            (0.98, -1),
            (1, 0),
            (1, 2.4),
            (0.987, 3.2),
            (0.941, 3.9),
            (0.895, 4),
            (0.885, 4.4),
            (0.84, 5),
            (0.78, 5.2),
            (0, 5.2),
        ]
    ).T[:, :, None]
    shaped = np.sign([np.cos(a), np.sin(a)]) * np.abs([np.cos(a), np.sin(a)]) ** 0.43
    pos = np.stack(
        np.broadcast_arrays(0.024 * r * shaped[0], 0.088 * r * shaped[1], x * 0.001),
        axis=-1,
    )
    plate, faces = grid(pos, np.zeros_like(pos[:, :, :2]), True)
    # Local +Z points into the room (-X).
    for j in (0, 3):
        plate[:, j : j + 3] = plate[:, j : j + 3][:, [2, 0, 1]] * [-1, 1, -1]
    plate[:, :3] += [3.396, 0.488, 1.02]
    pieces = [(plate, faces)]
    for z in [1.092, 0.948]:
        pieces.append(
            turning(
                [(0, -1.6), (1.9, -1.45), (3, -0.95), (3.5, -0.4), (3.5, 0), (0, 0)],
                0,
                [3.391, 0.488, z],
            )
        )
    pieces.append(
        turning(
            [(0, -2), (9.7, -2), (10.5, -1.6), (11, -0.7), (11, 0), (0, 0)],
            0,
            [3.391, 0.488, 0.983],
        )
    )
    pieces.append(
        turning(
            [
                (0, -13),
                (5, -12.6),
                (8.5, -11.7),
                (11, -9),
                (12.6, -6),
                (13.2, -3),
                (13.2, 5),
                (12.6, 7),
                (10, 10),
                (9.4, 13),
                (9.4, 36),
                (10.4, 38),
                (13, 39),
                (14, 40),
                (14, 42),
                (13, 43),
                (13, 44),
                (16, 44.4),
                (17, 45.3),
                (17.1, 48),
                (0, 48),
            ],
            0,
            [3.344, 0.488, 1.061],
            64,
        )
    )
    pieces.append(
        turning(
            [
                (0, 3),
                (8, 4),
                (9.4, 8),
                (9.4, 13),
                (10.3, 14),
                (10.8, 15),
                (10.8, 17),
                (10.2, 18),
                (9.9, 19),
                (9.9, 20),
                (10.8, 21),
                (11, 24),
                (10.7, 44),
                (9.8, 91),
                (9.7, 106),
                (10.4, 110),
                (10.4, 112),
                (9.5, 113),
                (9.5, 114),
                (10.4, 115),
                (10.4, 117),
                (10, 119),
                (8.4, 121),
                (6, 122),
                (0, 122.5),
            ],
            1,
            [3.344, 0.488, 1.061],
            64,
        )
    )
    return combine(pieces if moving is None else pieces[-2:] if moving else pieces[:-2])


def opening(path, material):
    """Remove the baked leaf and wall before compiling MuJoCo's picking BVH."""
    with path.open("rb") as stream:
        nv, nn, nt, nf = np.fromfile(stream, "i", 4)
        assert nn == 0 and nv == nt
        xyz = np.fromfile(stream, "f", 3 * nv).reshape(-1, 3)
        uv = np.fromfile(stream, "f", 2 * nt).reshape(-1, 2)
        faces = np.fromfile(stream, "i", 3 * nf).reshape(-1, 3)
    x, y, z = xyz.T
    if material == "apt_sage":
        inside = (x > 3.377) & (x < 3.434) & (y > 0.41) & (y < 1.37) & (z < 2.146)
    elif material == "apt_cream":
        inside = x > 3.449
    else:
        inside = (
            (x > 3.30)
            & (x < 3.403)
            & (y > 0.454)
            & (y < 0.62)
            & (z > 0.92)
            & (z < 1.12)
        )
        if material == "ink":
            inside |= (x > 3.415) & (y > 0.407) & (y < 1.373) & (z < 2.151)
    ids, idx = np.unique(faces[~inside[faces].all(axis=1)], return_inverse=True)
    return {
        "vertex": " ".join(map(str, xyz[ids].ravel())),
        "texcoord": " ".join(map(str, uv[ids].ravel())),
        "face": " ".join(map(str, idx.ravel())),
    }


def refit(m, i, v, f):
    r = np.empty(9)
    mj.mju_quat2Mat(r, m.geom_quat[i])
    rot = r.reshape(3, 3)
    x, y, z = (v[:, :3] @ rot.T + m.geom_pos[i]).T
    inside = ((x > 3.43) | (y < -2.932)) & (z > 0.23) & (z < 0.87)
    f = f.reshape(-1, 3)
    remove = inside[f].all(axis=1)
    new, faces = panels()
    new[:, :3] = (new[:, :3] - m.geom_pos[i]) @ rot
    new[:, 3:6] = new[:, 3:6] @ rot
    return combine([(v, f[~remove]), (new, faces)])

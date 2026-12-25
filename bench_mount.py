"""Visible fasteners and local visibility for the two fixed arm mounts."""

import itertools

import mujoco as mj
import numpy as np

from arms import BASE_OFFSET, FILES
from robot_finish import LIVE, parts

TARGET = {"so101": "base_so101_v2", "piper": "base_link"}
SPAN = 0.52


def bores(robot):
    # Measured in the source link frame, in mm. The two SO-101 rows
    # have different spacing and a 90 degree countersink.
    rows = (
        ((-13.865, 31.75), (55.876, 27.776))
        if robot == "so101"
        else ((-40.0, 35.0), (30.0, 35.0))
    )
    return [(x, s * y) for x, y in rows for s in (-1, 1)]


def hardware(robot):
    # Each pair of rings has its own normals to keep the tool recess sharp.
    n = 48
    angle = np.arange(n) * 2 * np.pi / n
    radial = np.column_stack([np.cos(angle), np.sin(angle)])
    corner = np.cos((angle % (np.pi / 3)) - np.pi / 6)
    vertices = []
    if robot == "so101":
        seat = 15.1
        head = [
            (2.0, -2.8),
            (4.52, -0.28),
            (4.52, -0.09),
            (4.39, 0.04),
            (-1.72, 0.04),
            (-1.5, -0.18),
            (-1.5, -1.91),
            (0, -1.91),
        ]
    else:
        seat = 4.0
        head = [
            (2.46, 0),
            (2.46, 0.86),
            (4.02, 0.86),
            (4.26, 1.12),
            (4.26, 5.42),
            (3.92, 5.8),
            (-2.21, 5.8),
            (-2.0, 5.57),
            (-2.0, 3.19),
            (0.0, 3.19),
        ]
    washer = [
        (2.64, 0.02),
        (4.68, 0.02),
        (4.85, 0.16),
        (4.85, 0.71),
        (4.7, 0.86),
        (2.64, 0.86),
    ]
    for index, (x, y) in enumerate(bores(robot)):
        a = index * 1.843 + 0.12
        rotation = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])

        def ring(radius, z, rotation=rotation, x=x, y=y):
            r = radius if radius >= 0 else -radius / corner[:, None]
            return (
                np.column_stack(
                    [(r * radial) @ rotation + [x, y], np.full(n, seat + z)]
                )
                * 0.001
            )

        for profile in [washer, head] if robot == "piper" else [head]:
            for i, (a, b) in enumerate(itertools.pairwise(profile)):
                lo, hi = ring(*a), ring(*b)
                strip = np.stack(
                    [
                        lo,
                        np.roll(lo, -1, axis=0),
                        np.roll(hi, -1, axis=0),
                        lo,
                        np.roll(hi, -1, axis=0),
                        hi,
                    ],
                    axis=1,
                )
                triangles = strip.reshape(-1, 3, 3)
                normals = np.cross(
                    triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                )
                keep = np.linalg.norm(normals, axis=1) > 1e-13
                xyz = triangles[keep].reshape(-1, 3)
                norm = normals[keep]
                norm = np.repeat(
                    norm / np.linalg.norm(norm, axis=1)[:, None], 3, axis=0
                )
                # Darken the inside of the socket and the underside of the washer.
                ao = (
                    0.16
                    if b[0] <= 0 and a[0] < 0 and i >= len(profile) - 3
                    else 0.55
                    if i == 0
                    else 0.94
                )
                finish = -102 if profile is washer else -101
                vertices.append(
                    np.c_[xyz, norm, np.tile([ao, finish, 0], (len(xyz), 1))]
                )
    return np.vstack(vertices).astype("f")


def attach(m, i, robot, vertices, faces):
    if m.mesh(m.geom_dataid[i]).name != TARGET.get(robot):
        return vertices, faces
    v = hardware(robot)
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, m.geom_quat[i])
    v[:, :3] = (v[:, :3] - m.geom_pos[i]) @ rot.reshape(3, 3)
    v[:, 3:6] = v[:, 3:6] @ rot.reshape(3, 3)
    extra = len(vertices) + np.arange(len(v), dtype="i").reshape(-1, 3)
    return np.vstack([vertices, v]), np.vstack([faces, extra])


def bake(robot):
    from PIL import Image

    from floor_visibility import trace

    m = mj.MjModel.from_xml_path(str(FILES[robot]))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    base = m.geom_bodyid[next(i for i, name in parts(m) if name == TARGET[robot])]
    tris = [hardware(robot)[:, :3].reshape(-1, 3, 3)]
    for i, _ in parts(m):
        if m.geom_bodyid[i] != base:
            continue
        j = m.geom_dataid[i]
        a, b = m.mesh_vertadr[j], m.mesh_faceadr[j]
        p = (
            m.mesh_vert[a : a + m.mesh_vertnum[j]] @ d.geom_xmat[i].reshape(3, 3).T
            + d.geom_xpos[i]
        )
        tris.append(p[m.mesh_face[b : b + m.mesh_facenum[j]]])
    mesh = np.concatenate(tris).astype("f")
    mesh[:, :, 2] += BASE_OFFSET[robot]
    assert abs(mesh[:, :, 2].min()) < 1e-6
    (field,) = trace(mesh, (SPAN, SPAN), [0], samples=384)
    Image.fromarray(np.rint(field * 255).astype("uint8")).save(
        LIVE / f"{robot}_mount.png"
    )


if __name__ == "__main__":
    for name in FILES:
        bake(name)

"""Live brass mixer, in metres except for the lathe profiles in mm."""

import mujoco as mj
import numpy as np

from cabinet_finish import combine, turning
from faucet import NOZZLE
from tableware import grid

# Negative material tags distinguish the tap from other baked brass.
BRASS, SEAL, INDEX, SCREEN, PIPE, GRIP = range(-10, -16, -1)


def turned(center, axis, profile, kind=BRASS):
    v, f = turning(profile, axis, center, segments=80)
    v[:, 7] = v[:, 6]
    v[:, 6] = kind
    return v, f


def neck():
    # Orient the section with the tangent of the bend. Arc length is
    # continuous from the swivel through the bend down to the nozzle.
    bend = np.linspace(0.0, np.pi, 97)
    a = np.r_[0.0, bend, np.pi]
    center = np.column_stack(
        [np.full(len(a), 0.23), 2.675 + 0.135 * np.cos(a), 1.195 + 0.135 * np.sin(a)]
    )
    center[[0, -1], 2] = [1.084, 1.178]
    t = np.arange(64) * np.pi / 32
    radial = np.stack(
        np.broadcast_arrays(
            np.cos(t), np.cos(a[:, None]) * np.sin(t), np.sin(a[:, None]) * np.sin(t)
        ),
        axis=-1,
    )
    path = np.r_[0.0, 0.111 + 0.135 * bend, 0.128 + 0.135 * np.pi]
    uv = np.empty((*radial.shape[:2], 2))
    uv[:, :, 0] = PIPE
    uv[:, :, 1] = path[:, None]
    v, f = grid(center[:, None] + 0.015 * radial, uv)
    v[:, 3:6] = radial.reshape(-1, 3)
    return v, f


def fixture():
    base = [0.23, 2.81, 0.94]
    return combine(
        [
            neck(),
            turned(base, 2, [(0, 0), (41, 0), (41, 0.8), (40, 1.2), (0, 1.2)], SEAL),
            turned(
                base,
                2,
                [
                    (0, 0.9),
                    (40, 0.9),
                    (41, 1),
                    (41.6, 1.6),
                    (41.6, 3.4),
                    (41.3, 4.1),
                    (40.5, 4.6),
                    (32, 5.4),
                    (30, 6),
                    (29, 7),
                    (28.4, 8.6),
                    (28.4, 10),
                    (28.4, 123),
                    (28.4, 125),
                    (28.2, 126),
                    (27.6, 126.5),
                    (26, 126.5),
                    (26, 128),
                    (27.7, 128),
                    (28, 128.3),
                    (28, 131),
                    (27.7, 132),
                    (27, 132.4),
                    (19, 133),
                    (17.6, 133.5),
                    (17, 134.5),
                    (17, 144),
                    (16.8, 145),
                    (16.4, 145.3),
                    (0, 145.3),
                ],
            ),
            turned(
                base, 2, [(0, 126.6), (27.4, 126.6), (27.4, 127.9), (0, 127.9)], SEAL
            ),
            turned(
                [0.23, 2.81, 1.032],
                0,
                [
                    (0, 17),
                    (20.7, 17),
                    (20.7, 18),
                    (20.7, 30),
                    (20.4, 31.4),
                    (19.5, 32.1),
                    (16.2, 33.5),
                    (15.8, 35),
                    (15.8, 43),
                    (0, 43),
                ],
            ),
            turned(
                [0.23, 2.81, 1.032], 0, [(0, 39), (17, 39), (17, 40.9), (0, 40.9)], SEAL
            ),
            turned(
                NOZZLE,
                2,
                [
                    (0, 1.6),
                    (11, 1.6),
                    (11, 0.1),
                    (11.5, -0.2),
                    (18, -0.2),
                    (18.9, 0.1),
                    (19.6, 1),
                    (19.6, 2),
                    (19.6, 6),
                    (19.4, 6.5),
                    (18.5, 7),
                    (18.5, 8),
                    (19.5, 8),
                    (20, 8.5),
                    (20, 10),
                    (20, 52),
                    (20, 54),
                    (19.7, 55.3),
                    (18.9, 56),
                    (16.2, 56.6),
                    (15.7, 57),
                    (15.7, 60),
                    (15.4, 60.3),
                    (0, 60.3),
                ],
            ),
            turned(NOZZLE, 2, [(0, 7.1), (19.2, 7.1), (19.2, 7.9), (0, 7.9)], SEAL),
            turned(NOZZLE, 2, [(0, 0.35), (11, 0.35), (11, 0.8), (0, 0.8)], SCREEN),
        ]
    )


def handle(m, i):
    # Use the capsule's local frame. MuJoCo supplies the same transform
    # to the visible handle, all shadow passes and physical contacts.
    v, f = combine(
        [
            turned(
                [-0.053, 0, 0],
                0,
                [
                    (0, 41),
                    (18, 41),
                    (19.5, 41.3),
                    (20, 42),
                    (20, 43),
                    (20, 59),
                    (20, 60),
                    (19.8, 61.3),
                    (19, 62),
                    (17, 62.5),
                    (6, 62.5),
                    (5.6, 62.1),
                    (0, 62.1),
                ],
            ),
            turned(
                [-0.053, 0, 0],
                0,
                [(0, 62.15), (5.4, 62.15), (5.4, 62.6), (5, 62.9), (0, 62.9)],
                INDEX,
            ),
            turned(
                [0, 0, 0],
                2,
                [
                    (0, 16),
                    (7, 16),
                    (7, 21),
                    (6.6, 22),
                    (5.4, 23.5),
                    (5, 25),
                    (5, 27),
                    (5, 91),
                    (4.9, 93),
                    (4.4, 94.4),
                    (3, 95.4),
                    (0, 95.8),
                ],
                GRIP,
            ),
        ]
    )
    v[:, :3] -= m.geom_pos[i]
    return v, f


def refit(m, i, v, f):
    """Replace the baked spout in the shared brass batch."""
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, m.geom_quat[i])
    rot = rotation.reshape(3, 3)
    x, y, z = (v[:, :3] @ rot.T + m.geom_pos[i]).T
    inside = (abs(x - 0.23) < 0.017) & (y > 2.52) & (y < 2.83) & (z > 0.935)
    f = f.reshape(-1, 3)
    remove = inside[f].all(axis=1)
    if not remove.any():
        return v, f
    keep = f[~remove]
    pipe, faces = fixture()
    pipe[:, :3] = (pipe[:, :3] - m.geom_pos[i]) @ rot
    pipe[:, 3:6] = pipe[:, 3:6] @ rot
    return combine([(v, keep), (pipe, faces)])

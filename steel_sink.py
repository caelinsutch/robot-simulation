"""Pressed sink and removable-style strainer for the live kitchen.

Profiles are in mm relative to the centre of the drain at basin height.
The basket is fixed in this scene.
"""

import mujoco as mj
import numpy as np

from cabinet_finish import combine
from sink_runoff import CENTER
from tableware import grid, unit

ORIGIN = np.r_[CENTER, 0.761]
BOWL, FLANGE, BASKET, WELL, SEAL, CAP = range(6)
SLOTS = 18


def shell(rows, kind):
    p = np.array(rows) * 0.001 + ORIGIN
    uv = np.zeros((*p.shape[:2], 2))
    uv[:, :, 0] = kind
    return grid(p, uv)


def contour(w, d, r, z):
    """Rounded rectangle with tangent points on both sides of each corner."""
    points = []
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        arc = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 25)
        corner = np.c_[sx * (w - r) + r * np.cos(arc), sy * (d - r) + r * np.sin(arc)]
        points.extend(corner)
        end = corner[-1].copy()
        end[i % 2] *= -1
        points.extend(np.linspace(corner[-1], end, 33)[1:-1])
    return np.c_[points, np.full(len(points), z)]


def pressing():
    # Roll the outer flange onto the worktop, then draw the wall down
    # with the same draft as the existing 51 mrad contact planes.
    profile = [
        (359, 225, 59, 178.8),
        (360, 226, 60, 179.5),
        (360, 226, 60, 180.2),
        (359.8, 225.8, 59.8, 180.8),
        (359, 225, 59, 181.4),
        (355, 223, 57, 182.8),
        (353, 222, 56, 183.3),
        (351, 221, 55, 183.5),
        (331, 201, 54, 183.5),
        (328, 198, 53, 183.4),
    ]
    for a in np.linspace(0, np.pi / 2 - 0.051, 14)[1:]:
        step = 8 * np.sin(a)
        profile.append((328 - step, 198 - step, 53 - step, 175.4 + 8 * np.cos(a)))
    profile.append((319.5, 189.5, 44.5, 166))
    # The lower cove and the flat deck meet with a horizontal tangent.
    for a in np.linspace(0.051, np.pi / 2, 17):
        step = 17 * np.cos(a)
        profile.append((295 + step, 165 + step, 29 + step, 17 * (1 - np.sin(a))))
    return [contour(*row) for row in profile]


def bowl():
    loops = pressing()
    inner = loops[-1]
    loops.extend([inner * [0.96, 0.96, 1], unit(inner) * 49])
    v, f = shell(loops, BOWL)
    v[-2 * len(inner) :, 3:6] = [0, 0, 1]
    return v, f


def lathe(kind, profile):
    theta = np.arange(180) * 2 * np.pi / 180
    v, f = shell(
        [
            np.c_[r * np.cos(theta), r * np.sin(theta), np.full_like(theta, z)]
            for r, z in profile
        ],
        kind,
    )
    if kind in (CAP, WELL):
        # Close the axis without duplicating a degenerate ring of poles.
        center = np.r_[
            ORIGIN + [0, 0, 0.001 * profile[-1][1]], 0.0, 0.0, 1.0, kind, 0.0
        ]
        idx = np.arange(len(v) - len(theta), len(v))
        fan = np.c_[idx, np.roll(idx, -1), np.full(len(idx), len(v))]
        return np.vstack([v, center]), np.vstack([f, fan])
    return v, f


def slots():
    # Each perforation has a rolled lip and a 1.5 mm through-wall.
    # Map a rounded rectangle onto a wedge of the circular annulus.
    parts = []
    for k in range(SLOTS):
        rows = []
        for w, d, r, z in [
            (np.pi * 24 / SLOTS, 11, 0.0, 1.5),
            (3.48, 9.95, 2.5, 1.5),
            (3.1, 9.6, 2.25, 1.5),
            (2.8, 9.3, 1.95, 1.4),
            (2.6, 9.1, 1.75, 1.15),
            (2.5, 9, 1.65, 0.85),
            (2.5, 9, 1.65, 0),
        ]:
            # Parameterise by polar angle from the centre of the hole.
            # Use a shared direction set with exact outer wedge corners.
            angles = np.linspace(0, np.pi / 2, 11)
            x = (w - r) + r * np.cos(angles)
            y = (d - r) + r * np.sin(angles)
            if r == 0:
                x[:6] = w
                y[:6] = np.array([0, 4, 7.7, 9.3, 10.3, d])
                x[5:] = np.array([w, 3.25, 2.45, 1.6, 0.8, 0])
                y[5:] = d
            else:
                x = np.r_[w, w, x[::2], (w - r) * 0.667, (w - r) * 0.333, 0.0]
                y = np.r_[0.0, (d - r) / 2, y[::2], d, d, d]
            x = np.r_[x[:-1], -x[:0:-1], -x[:-1], x[:0:-1]]
            y = np.r_[y[:-1], y[:0:-1], -y[:-1], -y[:0:-1]]
            theta = k * 2 * np.pi / SLOTS + x / 24
            radius = 24 + y
            rows.append(
                np.c_[
                    radius * np.cos(theta),
                    radius * np.sin(theta),
                    np.full(len(theta), z),
                ]
            )
        v, f = shell(rows, BASKET)
        # Increasing azimuth then radius reverses winding.
        v[:, 3:6] *= -1
        v[:80, 3:6] = [0, 0, 1]
        parts.append((v, f[:, ::-1]))
    return combine(parts)


def fixture():
    return combine(
        [
            bowl(),
            lathe(SEAL, [(54.4, -1), (54.4, 0.12), (53.1, 0.14), (53.1, -1)]),
            lathe(
                FLANGE,
                [
                    (54, -0.3),
                    (54, 0.2),
                    (53.6, 0.64),
                    (52, 1.2),
                    (50.5, 1.4),
                    (46, 1.6),
                    (45, 1.5),
                    (44, 1.1),
                    (43.3, 1.2),
                    (42.7, 1.6),
                    (41.5, 1.75),
                    (40, 1.7),
                    (39, 1.35),
                    (38, 0),
                    (37, -3),
                    (37, -8),
                ],
            ),
            lathe(
                WELL,
                [
                    (37.1, -7),
                    (37, -15),
                    (35, -19),
                    (31, -21),
                    (25, -22),
                    (24, -35),
                    (0.1, -36),
                ],
            ),
            lathe(
                BASKET,
                [
                    (36.7, -8),
                    (36.7, 0.6),
                    (36.5, 1.1),
                    (36, 1.5),
                    (35.4, 1.5),
                    (34.94, 1.5),
                ],
            ),
            slots(),
            lathe(
                BASKET,
                [
                    (13.06, 1.5),
                    (12, 1.5),
                    (10.5, 1.6),
                    (10, 2),
                    (9, 2),
                    (8.8, 1),
                    (8, 1),
                ],
            ),
            lathe(
                CAP,
                [
                    (9, -1),
                    (9, 2.3),
                    (8.8, 3.4),
                    (8.2, 4.2),
                    (7.5, 4.6),
                    (6, 4.9),
                    (0.03, 5),
                ],
            ),
        ]
    )


def mesh(m, i):
    v, f = fixture()
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, m.geom_quat[i])
    rot = rotation.reshape(3, 3)
    v[:, :3] = (v[:, :3] - m.geom_pos[i]) @ rot
    v[:, 3:6] = v[:, 3:6] @ rot
    return v, f


def remove_disc(m, i, v, f):
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, m.geom_quat[i])
    local = v[:, :3] @ rotation.reshape(3, 3).T + m.geom_pos[i] - ORIGIN
    inside = (np.linalg.norm(local[:, :2], axis=1) < 0.047) & (abs(local[:, 2]) < 0.005)
    f = f.reshape(-1, 3)
    return v, f[~inside[f].all(axis=1)]


# The polar map has unit mean Jacobian over the slot symmetric about
# r=24 mm. Subtract the corner cutouts from its 5 by 18 mm throat.
OPEN_AREA = SLOTS * (5 * 18 - (4 - np.pi) * 1.65**2) * 1e-6
FILM_AREA = np.pi * (0.036**2 - 0.009**2)
DISCHARGE = 0.62 * OPEN_AREA * np.sqrt(2 * 9.81 / FILM_AREA)
DECK = ORIGIN[2] + 0.0015
THETA = np.arange(90) * 2 * np.pi / 90
RADII = np.linspace(0.036, 0.009, 19)[:, None]
XY = np.stack([RADII * np.cos(THETA), RADII * np.sin(THETA)], axis=-1)
REACH = np.linalg.norm(XY - [0.0, 0.01], axis=-1)


def quadrature():
    # Each vertex contributes one third of the projected area of its
    # adjacent triangles to the integral of the linear height field.
    v, f = grid(np.dstack([XY, np.zeros_like(REACH)]), XY)
    a, b, c = v[f, :3].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)[:, 2] * 0.5
    return np.bincount(f.ravel(), weights=np.repeat(area / 3, 3)).reshape(REACH.shape)


WEIGHTS = quadrature()


class BasketFilm:
    """Water held between impact and discharge through the open strainer."""

    def __init__(self):
        self.volume = 0.0

    @property
    def depth(self):
        return self.volume / FILM_AREA

    def advance(self, amount, seconds=0.02):
        # Exact solution of dV/dt = -k sqrt(V) between incoming pulses.
        # Split inflow into 2 ms midpoint samples during a running jet.
        total = self.volume + amount
        if not total:
            return 0.0
        steps = 10 if amount else 1
        drop = DISCHARGE * seconds / (2 * steps)
        for _ in range(steps):
            self.volume = max(
                0.0, np.sqrt(self.volume + amount / (2 * steps)) - drop
            ) ** 2 + amount / (2 * steps)
        return total - self.volume

    def surface(self, time, impact):
        # Rescale the local hydraulic mound and outgoing ripples to the
        # stored volume. Render the sheet only over the perforated annulus.
        wave = np.sin(678 * REACH - 71 * time + 0.33 * np.sin(THETA * 7 + time * 37))
        pulse = np.exp(-REACH * 69)
        profile = 1.0 + impact * (
            3.2 * np.exp(-((REACH / 0.005) ** 2)) + 0.67 * wave * pulse
        )
        profile *= 1.0 - 0.21 * np.cos(THETA * SLOTS) * np.exp(
            -(((RADII - 0.024) / 0.008) ** 4)
        )
        h = self.volume * profile / np.sum(profile * WEIGHTS)
        pos = np.dstack([XY + CENTER, DECK + h])
        uv = np.stack([-1000 * h, np.full_like(h, -2.42)], axis=-1)
        v, f = grid(pos, uv)
        return v[f.ravel()]

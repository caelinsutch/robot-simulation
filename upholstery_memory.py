"""Delayed spring recovery and contact impressions in the sofa pile."""

import mujoco as mj
import numpy as np

from furnishing import CENTERS, COLS, FOAM_COUNT, ROWS

# Parallel Maxwell branches. Relaxation times in s, stiffness in N/m per cell.
MODULI = np.array([61.0, 14.0])
TIMES = np.array([0.145, 1.35])
RELAXED = 440.0
H, W = 64, 80
CENTRES = np.array(CENTERS)


def blanket_support(points, compression, grab=-1, mass=0.82, skin=0.0075):
    """Approximate static reactions along strips running down to the fringe.

    Grounded hem nodes carry their own mass. Hanging nodes pull down on
    the last seat contact along their strip. Share folds between supports
    by material distance, so adjacent layers cannot shortcut across space.
    """
    n = int(np.sqrt(len(points)))
    x, y, z = points.T
    panel = np.clip(np.rint((y + 1.14) / 0.89).astype(int), 0, 2)
    lateral = y - CENTRES[panel]
    col = np.clip(np.floor((lateral + 0.44) / 0.176).astype(int), 0, 4)
    row = np.clip(np.floor((x + 2.95) / 0.175).astype(int), 0, 3)
    ids = panel * 20 + row * 5 + col
    gap = z - (0.55 - compression[ids] + skin)
    seat = (
        (x >= -2.95 - skin)
        & (x <= -2.25 + skin)
        & (abs(lateral) <= 0.44 + skin)
        & (abs(gap) <= 0.004)
    )
    anchors = seat.copy()
    if grab >= 0:
        anchors[grab] = True
        seat[grab] = False
    anchors = anchors.reshape(n, n)
    index = np.arange(n)
    left = np.maximum.accumulate(np.where(anchors, index, -1), axis=1)
    right = np.minimum.accumulate(np.where(anchors, index, n)[:, ::-1], axis=1)[:, ::-1]
    left = np.where(left < 0, right, left)
    right = np.where(right == n, left, right)
    weight = (index - left) / np.maximum(right - left, 1)
    share = (z > 0.01 + skin + 0.001).reshape(n, n) * (mass * 9.81 / len(points))
    # A raised pleat can have no direct support along its entire length.
    # Transfer its weight across the weave to the nearest supported strip.
    supported = index[anchors.any(axis=1)]
    if len(supported) and len(supported) < n:
        missing = index[~anchors.any(axis=1)]
        nearest = supported[abs(missing[:, None] - supported).argmin(axis=1)]
        np.add.at(share, nearest, share[missing])
        share[missing] = 0
    offsets = index[:, None] * n

    def distribute(dest, fraction):
        active = dest < n
        return np.bincount(
            (offsets + dest)[active], (share * fraction)[active], minlength=len(points)
        )

    force = distribute(left, 1 - weight) + distribute(right, weight)
    cells = np.bincount(ids[seat], force[seat], minlength=60)
    return cells, (panel[seat], points[seat], force[seat])


class UpholsteryMemory:
    def __init__(self, m):
        self.m = m
        first = m.joint("seat0_0_0").id
        joints = np.arange(first, first + FOAM_COUNT)
        self.dofs = m.jnt_dofadr[joints]
        self.positions = m.jnt_qposadr[joints]
        # MuJoCo integrates the instantaneous restoring force at every substep.
        m.jnt_stiffness[joints] = RELAXED + MODULI.sum()
        self.panel = np.full(m.nbody, -1, int)
        self.panel[m.jnt_bodyid[joints]] = np.arange(FOAM_COUNT) // (COLS * ROWS)
        self.history = np.zeros((2, FOAM_COUNT))
        self.nap = np.zeros((6, H, W), "f")
        self.load = np.zeros_like(self.nap)
        self.impulse = np.zeros(6)
        self.touch = None

    def reset(self):
        self.touch = None
        self.history.fill(0)
        self.nap.fill(0)
        self.load.fill(0)

    def press(self, d, panel, point, load=40.0):
        """Spread a viewer press with the same bilinear weights as the cover."""
        back = panel >= 3
        s = (point[1] - CENTRES[panel % 3]) / 0.88 + 0.5
        t = (point[2] - 0.55) / 0.52 if back else (point[0] + 2.95) / 0.70
        if not (0 <= s <= 1 and 0 <= t <= 1):
            return
        x, y = np.clip([s * COLS - 0.5, t * ROWS - 0.5], 0, [COLS - 1, ROWS - 1])
        cols = np.maximum(0.0, 1.0 - abs(np.arange(COLS) - x))
        rows = np.maximum(0.0, 1.0 - abs(np.arange(ROWS) - y))
        ids = self.dofs.reshape(6, ROWS, COLS)[panel]
        d.qfrc_applied[ids] += load * np.outer(rows, cols)
        self.touch = (panel, point, load)

    def apply(self, d):
        d.qfrc_applied[self.dofs] += MODULI @ self.history

    def advance(self, d, throw, dt, support=None):
        displacement = d.qpos[self.positions]
        self.history += (-np.expm1(-dt / TIMES))[:, None] * (
            displacement - self.history
        )
        self.load.fill(0)
        c = d.contact
        labels = self.panel[self.m.geom_bodyid[c.geom]]
        rows, side = np.nonzero(labels >= 0)
        active = c.efc_address[rows] >= 0
        rows = rows[active]
        pad = labels[rows, side[active]]
        points = c.pos[rows]
        force = np.empty(len(rows))
        for j, i in enumerate(rows):
            mj.mj_contactForce(self.m, d, int(i), self.impulse)
            force[j] = max(0.0, self.impulse[0])
        # Carry the same blanket load used by the spring solver to the nap.
        if support is None:
            _, support = blanket_support(throw, displacement[:60])
        panels, contacts, reactions = support
        pad = np.r_[pad, panels]
        points = np.vstack([points, contacts])
        force = np.r_[force, reactions]
        if self.touch is not None:
            panel, point, load = self.touch
            pad = np.r_[pad, panel]
            points = np.vstack([points, point])
            force = np.r_[force, load]
            self.touch = None
        s = (points[:, 1] - CENTRES[pad % 3]) / 0.88 + 0.5
        t = np.where(pad < 3, (points[:, 0] + 2.95) / 0.7, (points[:, 2] - 0.55) / 0.52)
        ix = np.clip(s * W - 0.5, 0, W - 1.001)
        iy = np.clip(t * H - 0.5, 0, H - 1.001)
        x0 = ix.astype(int)
        y0 = iy.astype(int)
        for dx in (0, 1):
            for dy in (0, 1):
                weight = (1 - abs(ix - x0 - dx)) * (1 - abs(iy - y0 - dy))
                np.add.at(self.load, (pad, y0 + dy, x0 + dx), weight * force)
        # Approximate the distribution of a point load through the cover.
        # Keep opposite sides of piping independent.
        for _ in range(3):
            for axis in (1, 2):
                a = np.moveaxis(self.load, axis, 0)
                b = np.pad(a, ((2, 2), (0, 0), (0, 0)), mode="edge")
                a[:] = (b[:-4] + b[1:-3] + b[2:-2] + b[3:-1] + b[4:]) * 0.2
        self.nap *= np.exp(-dt / 15.0)
        self.nap += (1 - self.nap) * (-np.expm1(-5.0 * dt * self.load))

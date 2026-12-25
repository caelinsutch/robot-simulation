"""Surface water and soluble residue on the five turned dinner plates."""

import mujoco as mj
import numpy as np

from drying import FLUX

SIZE = 96
SPAN = 0.23
AREA = (SPAN / SIZE) ** 2
axis = ((np.arange(SIZE) + 0.5) / SIZE - 0.5) * SPAN
X, Y = np.meshgrid(axis, axis)
R = np.hypot(X, Y)
FACE = R <= 0.111
# A thin pinned film with small variations in the wetting of the glaze.
rng = np.random.default_rng(4082)
CAP = FACE * (0.00009 + 0.00015 * rng.uniform(size=(5, SIZE, SIZE)))


# Inside profile of tableware.dish, in metres. Use the lowest lip
# as the overflow boundary, with a small allowance for its uneven firing.
RADII = np.array([0, 72, 78, 84, 91, 100, 106, 109.8]) * 0.001
HEIGHTS = np.array([6.9, 6.9, 7.23, 8.45, 10.55, 14.05, 15.88, 16.55]) * 0.001
BED = np.interp(R, RADII, HEIGHTS)
INSIDE = R <= RADII[-1]
theta = np.arange(128) * 2 * np.pi / 128
DIR = np.stack((np.cos(theta), np.sin(theta)), axis=1)


DX = SPAN / SIZE
BORDER = INSIDE & ~(
    np.roll(INSIDE, 1, 0)
    & np.roll(INSIDE, -1, 0)
    & np.roll(INSIDE, 1, 1)
    & np.roll(INSIDE, -1, 1)
)
OUTLET = np.where(INSIDE, -1, -2).astype(np.int32)
OUTLET[BORDER] = (
    np.rint(np.arctan2(Y[BORDER], X[BORDER]) * 128 / (2 * np.pi)).astype(int) % 128
)
base = np.arange(SIZE * SIZE).reshape(SIZE, SIZE)[:-1, :-1].ravel()
TRI = (base[:, None] + np.array([0, 1, SIZE, SIZE, 1, SIZE + 1])).reshape(-1, 3)


class Dishwater:
    def __init__(self):
        self.depth = np.zeros_like(CAP)
        self.pool = np.zeros_like(CAP)
        self.poses = {}
        self.speed = np.zeros((5, 2, SIZE, SIZE))
        self.arcs = np.zeros((5, len(DIR)))
        self.last_velocity = {}
        self.lib = None
        self.cleaned = np.zeros_like(CAP)
        self.vapor = 0.0
        self.active = set()
        self.outflow = np.zeros(5)
        self.velocities = {}
        self.ids = {}
        self.hit = -1

    @property
    def volume(self):
        return (self.depth.sum() + self.pool.sum()) * AREA

    def rinse(self, m, d, body, point, amount):
        """Store intercepted flow. Only water missing the plate goes directly to drain."""
        if not self.ids:
            self.ids = {m.body(f"plate{i}").id: i for i in range(5)}
        if body not in self.ids:
            return amount
        i = self.ids[body]
        rot = d.xmat[body].reshape(3, 3)
        local = (point - d.xpos[body]) @ rot
        if local[2] < 0.004 or rot[2, 2] <= 0 or np.linalg.norm(local[:2]) > 0.112:
            return amount
        self.hit = i
        self.active.add(i)
        dx, dy = X - local[0], Y - local[1]
        r2 = dx * dx + dy * dy
        # A concentrated impact and radial sheet, biased to the downhill side.
        downhill = -(rot[2, 0] * dx + rot[2, 1] * dy)
        sheet = np.exp(-r2 / 0.0023 + 26 * downhill)
        flux = (0.82 * sheet + 15 * np.exp(-r2 / 0.00011)) * FACE
        dose = flux * (amount / (flux.sum() * AREA))
        # Fresh water loosens the stain. Rinsing progressively exposes
        # clean glaze even after the liquid itself has evaporated.
        self.cleaned[i] += (1.0 - self.cleaned[i]) * (-np.expm1(-dose / 0.0045))
        retained = np.minimum(dose, np.maximum(0.0, CAP[i] - self.depth[i]))
        self.depth[i] += retained
        extra = max(0.0, amount - retained.sum() * AREA)
        # Spread the incoming jet over its impact patch. Existing water
        # keeps its momentum and the resulting mound propagates outwards.
        patch = np.exp(-r2 / 0.0014) * INSIDE
        self.pool[i] += patch * (extra / (AREA * patch.sum()))
        self.pose(d, body, i)
        return 0.0

    def pose(self, d, b, i):
        rot = d.xmat[b].reshape(3, 3)
        self.poses[i] = (rot.copy(), d.xpos[b].copy())
        self.velocities[i] = d.body(b).cvel.copy(), d.xipos[b].copy()

    def jet_level(self, i, point):
        rot, pos = self.poses[i]
        local = (point - pos) @ rot
        # The ray has already hit the plate. Follow it back up through
        # the local depth field, including lateral shift on a tipped dish.
        if rot[2, 2] < 0.4:
            return point[2]
        rise = 0.0
        for _ in range(3):
            uv = (local[:2] + rise * rot[2, :2]) / DX + (SIZE - 1) * 0.5
            x, y = np.floor(uv).astype(int)
            if not (0 <= x < SIZE - 1 and 0 <= y < SIZE - 1):
                return point[2]
            fx, fy = uv - [x, y]
            h = self.pool[i, y : y + 2, x : x + 2]
            if not h.any():
                return point[2]
            height = h + BED[y : y + 2, x : x + 2]
            rise = (np.array([1 - fy, fy]) @ height @ [1 - fx, fx] - local[2]) / rot[
                2, 2
            ]
        return point[2] + max(0.0, rise)

    def surface(self):
        for i in self.active:
            depth = self.pool[i]
            if depth.max() < 0.00005:
                continue
            rot, pos = self.poses[i]
            # Draw the computed height field. Sink dry vertices just below
            # the glaze so depth testing clips the moving shoreline.
            wet = depth > 0.000012
            # A thin meniscus turns the reflection at the contact line.
            # Keep it out of the depth budget and smooth the dry edge.
            rise = 0.00062 * np.exp(-depth / 0.00072)
            h = BED + np.where(wet, depth + rise, -0.0006)
            pts = np.stack([X, Y, h], axis=-1).reshape(-1, 3)
            normals = np.ones_like(pts)
            for k in (0, 1):
                ahead = np.roll(wet, -1, k)
                behind = np.roll(wet, 1, k)
                slope = np.where(ahead, np.roll(h, -1, k), h) - np.where(
                    behind, np.roll(h, 1, k), h
                )
                normals[:, 1 - k] = (-slope / (DX * (1 + (ahead & behind)))).ravel()
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            faces = TRI[wet.ravel()[TRI].any(1)]
            verts = np.empty((pts.shape[0], 8), "f")
            verts[:, :3] = pts @ rot.T + pos
            verts[:, 3:6] = normals @ rot.T
            verts[:, 6] = i + 1
            verts[:, 7] = -3.0 - depth.ravel() * 1000
            yield verts[faces.ravel()]

    def advance(self, d):
        """Integrate shallow waves and accumulate discharge around the rim."""
        for b, i in self.ids.items():
            if i not in self.active:
                continue
            self.pose(d, b, i)
            rot, _ = self.poses[i]
            v, _ = self.velocities[i]
            accel = (v[3:] - self.last_velocity.get(i, v[3:])) / 0.02
            self.last_velocity[i] = v[3:].copy()
            if self.pool[i].any():
                if rot[2, 2] <= 0.08:
                    self.outflow[i] += self.pool[i].sum() * AREA
                    self.pool[i].fill(0)
                    self.speed[i].fill(0)
                else:
                    if self.lib is None:
                        from textiles import library

                        self.lib = library()
                    # Gravity and translational acceleration in plate axes.
                    gx, gy, gz = (np.clip(accel, -20.0, 20.0) + [0.0, 0.0, 9.81]) @ rot
                    gz = max(0.6, gz)
                    potential = gx * X + gy * Y + gz * BED
                    flow = np.zeros(len(DIR))
                    self.lib.slosh(
                        SIZE,
                        DX,
                        0.02,
                        gz,
                        BED.ctypes.data,
                        potential.ctypes.data,
                        OUTLET.ctypes.data,
                        self.pool[i].ctypes.data,
                        self.speed[i].ctypes.data,
                        flow.ctypes.data,
                    )
                    self.arcs[i] += flow
                    self.outflow[i] += flow.sum()
            z = rot[2, 2]
            if z > 0.993:
                continue
            loss = np.maximum(0.0, self.depth[i] - 0.000032) * min(1.0, 2 * (1 - z))
            self.depth[i] -= loss
            self.outflow[i] += loss.sum() * AREA

    def pour(self, tea):
        """Split the outgoing sheet across the low arcs of the moving lip."""
        for i in np.flatnonzero(self.outflow):
            amount = self.outflow[i]
            self.outflow[i] = 0.0
            rot, pos = self.poses[i]
            motion, com = self.velocities[i]
            # Firing irregularity matches the turned dish mesh. Integrate
            # flux over each arc rather than emitting at a single point.
            phase = i * 1.73
            lip = 0.01655 + 0.00051 * (
                np.sin(3 * theta + phase) + 0.48 * np.cos(5 * theta - phase)
            )
            points = np.c_[DIR * 0.110, lip] @ rot.T + pos
            z = points[:, 2]
            head = np.clip(0.00045 + amount**0.5 * 0.85, 0.00045, 0.006)
            flux = np.maximum(0.0, head - (z - z.min())) ** 1.5
            # Disturb the contact line where the draining sheet breaks into
            # rivulets. Normalize after perturbing so volume cannot change.
            flux *= (
                1.0
                + 0.34 * np.sin(9 * theta + phase + tea.time * 15)
                + 0.19 * np.cos(13 * theta - tea.time * 26)
            )
            # Use the solver's measured outlets for the moving pool.
            # Only the residual glaze film follows the low-point estimate.
            flux *= max(0.0, amount - self.arcs[i].sum()) / flux.sum()
            flux += self.arcs[i]
            self.arcs[i].fill(0)
            flux /= flux.sum()
            # Group nearby streams at fixed material positions.
            for k, sector in enumerate(flux.reshape(16, 8)):
                share = sector.sum()
                if share <= 0:
                    continue
                ix = slice(8 * k, 8 * k + 8)
                normal = (sector @ DIR[ix]) / share
                normal = rot[:, :2] @ (normal / np.linalg.norm(normal))
                rim = sector @ points[ix] / share
                velocity = motion[3:] + np.cross(motion[:3], rim - com)
                # Each moving finger follows its own exit speed, with
                # a small tangential component where the sheet narrows.
                pulse = k * 4.53 + tea.time * 19.0
                speed = np.sqrt(19.62 * head)
                velocity += speed * (
                    (1 + 0.17 * np.sin(pulse)) * normal
                    + 0.16 * np.cos(pulse * 0.78) * np.cross(rot[:, 2], normal)
                )
                velocity[2] -= 0.09
                key = ("plate", int(abs(normal[1]) > abs(normal[0])), i, k, "rinse")
                tea.emit(rim + 0.0025 * normal, velocity, amount * share, key)
                tea.lips[key] = (rim, velocity, amount * share, key, tea.time)

    def dry(self, seconds):
        for i in tuple(self.active):
            evaporated = np.minimum(self.pool[i], FLUX * seconds)
            self.pool[i] -= evaporated
            self.vapor += evaporated.sum() * AREA
            if not self.pool[i].any():
                self.speed[i].fill(0)
            loss = np.minimum(
                self.depth[i], np.maximum(0.0, FLUX * seconds - evaporated)
            )
            self.depth[i] -= loss
            self.vapor += loss.sum() * AREA
            if not self.depth[i].any() and not self.pool[i].any():
                self.active.remove(i)
                self.last_velocity.pop(i, None)

    def apply(self, m, d):
        for b, i in self.ids.items():
            if i not in self.active:
                continue
            film = self.depth[i] + self.pool[i]
            total = film.sum()
            if not total:
                continue
            center = np.array(
                [
                    (X * film).sum() / total,
                    (Y * film).sum() / total,
                    ((BED + 0.5 * film) * film).sum() / total,
                ]
            )
            point = d.xpos[b] + d.xmat[b].reshape(3, 3) @ center
            mj.mj_applyFT(
                m,
                d,
                m.opt.gravity * (1000 * AREA * total),
                np.zeros(3),
                point,
                b,
                d.qfrc_applied,
            )

    def texture(self):
        return np.stack((self.cleaned, self.depth), axis=-1).astype("f")

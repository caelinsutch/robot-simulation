"""Small open paraboloid cut by a gravity-level plane, in SI units."""

import numpy as np

from immersion import Coating, Immersion, underside
from runoff import falling_mesh
from tea import CIRCLE, DT, GRID, RADII, UP

# Fit inside the rolled edge of the steel bowl. In normalized coordinates
# the floor rises as depth * (x*x+y*y). Tilting adds a linear term, so
# completing the square gives the shifted circular footprint exactly.
CENTER = np.array([-0.047, 0, 0.00138])
AXES = np.array([0.022, 0.0145])
DEPTH = 0.00675
FULL = np.pi * np.prod(AXES) * DEPTH / 2


def section(up):
    slope = up[:2] * AXES
    direction = -slope / max(1e-12, np.linalg.norm(slope))
    if np.linalg.norm(direction) < 0.5:
        direction = np.array([-1.0, 0.0])
    offset = min(1.0, np.linalg.norm(slope) / (2 * DEPTH * up[2])) if up[2] > 0 else 1.0
    return direction, offset, FULL * (1 - offset) ** 4


def inside(cup, d, p):
    b = d.body(cup.name)
    local = (p - b.xpos) @ b.xmat.reshape(3, 3) / cup.r
    return (
        -0.795 <= local[2] <= 1.035
        and local[:2] @ local[:2] < (0.87 + 0.04 * (local[2] + 0.795) / 1.83) ** 2
    )


def droplet(name):
    return isinstance(name, tuple) and name[0] == "teaspoon"


def catch(cups, d, p, q, amount, clear):
    for c in cups:
        b = d.body(c.name)
        axis = b.xmat[2::3]
        a = (p - b.xpos) @ axis - c.r * 1.035
        z = (q - b.xpos) @ axis - c.r * 1.035
        if a >= 0 > z and inside(c, d, p + (q - p) * (a / (a - z)) - 0.0001 * axis):
            fill = min(amount, max(0, c.capacity - c.volume))
            c.clear = (c.volume * c.clear + fill * clear) / max(1e-16, c.volume + fill)
            c.volume += fill
            c.rate += 0.26 * (q - p) / max(0.001, np.linalg.norm(q - p))
            return amount - fill
    return amount


class Spoonful:
    def __init__(self):
        self.volume = self.clear = 0.0
        self.water = None
        self.com = CENTER.copy()
        self.immersion = Immersion()
        self.film = Coating()
        self.normal = UP.copy()
        self.velocity = None
        self.rate = np.zeros(3)
        self.wake = np.zeros(4, "f")

    def weight(self, m, d):
        self.immersion.apply(m, d)
        film = self.film.amount.sum()
        if self.volume or film:
            import mujoco as mj

            b = d.body("teaspoon")
            centroid = (self.volume * self.com + self.film.amount @ underside()) / (
                self.volume + film
            )
            pt = b.xpos + b.xmat.reshape(3, 3) @ centroid
            mj.mj_applyFT(
                m,
                d,
                -9810 * (self.volume + film) * UP,
                np.zeros(3),
                pt,
                b.id,
                d.qfrc_applied,
            )

    def slosh(self, d, rot):
        # Follow the bowl, including motion about a wrist or handle pivot.
        v = d.joint("free_teaspoon").qvel
        vel = v[:3] + rot @ np.cross(v[3:], CENTER)
        acc = (vel - self.velocity) / DT if self.velocity is not None else np.zeros(3)
        self.velocity = vel
        if not self.volume:
            self.normal[:] = UP
            self.rate[:] = 0
            return
        apparent = UP * 9.81 + np.clip(acc, -15, 15)
        target = apparent / max(1.0e-8, np.linalg.norm(apparent))
        # Damped lowest lateral mode in a shallow curved basin. Integrate
        # with shorter steps than the 50 Hz exchange with the mug.
        for _ in range(4):
            self.rate += (DT / 4) * (640 * (target - self.normal) - 19 * self.rate)
            self.normal += self.rate * (DT / 4)
            self.normal /= np.linalg.norm(self.normal)
            self.rate -= self.normal * (self.normal @ self.rate)

    def step(self, d, tea):
        self.water = None
        self.wake[3] *= 0.88
        b = d.body("teaspoon")
        rot = b.xmat.reshape(3, 3)
        self.slosh(d, rot)
        center = b.xpos + rot @ CENTER
        nearby = [
            c for c in tea.cups if np.linalg.norm(d.body(c.name).xpos - center) < 0.095
        ]
        if not nearby and not self.volume:
            return
        local_up = rot.T @ self.normal
        direction, offset, capacity = section(local_up)
        lip = center + rot @ np.r_[direction * AXES, DEPTH]
        # The low lip must actually enter the liquid. A handle passing
        # over a cup or a dry bowl touching its outside cannot collect tea.
        for c in nearby:
            cup = d.body(c.name)
            base = cup.xpos - c.r * 1.045 * cup.xmat[2::3]
            head = c.level * c.r - (lip - base) @ c.normal
            if head <= 0 or not inside(c, d, lip) or not inside(c, d, center):
                continue
            delta = np.clip(capacity - self.volume, -(c.capacity - c.volume), c.volume)
            flux = DT * 0.52 * 0.023 * np.sqrt(19.62) * head**1.5
            delta = float(np.clip(delta, -flux, flux))
            if delta > 0:
                self.clear = (self.volume * self.clear + delta * c.clear) / (
                    self.volume + delta
                )
            elif delta < 0:
                c.clear = (c.volume * c.clear - delta * self.clear) / (c.volume - delta)
            c.volume -= delta
            self.volume += delta
            if delta:
                self.wake[:] = [*lip, max(self.wake[3], min(1.0, abs(delta) * 1e7))]
                c.rate += np.clip((lip - cup.xpos) * delta * 4e6, -0.25, 0.25)
            break
        if self.volume > capacity:
            amount = self.volume - capacity
            self.volume = capacity
            if self.volume < 1e-11:
                amount += self.volume
                self.volume = 0.0
            if not any(inside(c, d, lip) and self.return_to(c, amount) for c in nearby):
                qv = d.joint("free_teaspoon").qvel
                velocity = qv[:3] + np.cross(rot @ qv[3:], lip - b.xpos)
                tea.emit(lip, velocity - 0.04 * UP, amount, ("teaspoon", self.clear))
        if self.volume < 1e-12:
            return
        radius = (self.volume / FULL) ** 0.25
        shift = direction * offset
        self.com = CENTER + np.r_[shift * AXES, DEPTH * (offset**2 + 2 * radius**2 / 3)]
        xy = shift + radius * CIRCLE
        # Follow the accelerated plane. Tilt shading normals at the wall to
        # model the small capillary rise. The steel below the layer is
        # visible through the tea, so pass local depth in mm to the shader.
        rim = np.c_[xy * AXES, DEPTH * np.sum(xy**2, axis=1)] @ rot.T + center
        depth = DEPTH * radius**2 * local_up[2]
        v = np.zeros((len(RADII), 64, 8), "f")
        radial = rim - rim.mean(0)
        v[:, :, :3] = rim.mean(0) + radial * RADII[:, None, None]
        normal = self.normal - 0.34 * min(1.0, depth / 0.001) * RADII[
            :, None, None
        ] ** 7 * radial / np.maximum(1e-10, np.linalg.norm(radial, axis=1)[:, None])
        v[:, :, 3:6] = normal / np.linalg.norm(normal, axis=2, keepdims=True)
        v[:, :, 6] = -0.01 - 1000 * depth * (1 - RADII[:, None] ** 2)
        v[:, :, 7] = 2 + self.clear
        self.water = v.reshape(-1, 8)[GRID]

    def return_to(self, c, amount):
        if c.volume + amount > c.capacity:
            return False
        c.clear = (c.volume * c.clear + amount * self.clear) / (c.volume + amount)
        c.volume += amount
        return True

    def mesh(self, faces, air):
        if self.water is not None:
            faces.append(self.water)
        for packet in air:
            if droplet(packet[3]):
                for face in falling_mesh([packet], None, None, DT):
                    if packet[3][1]:
                        face[:, 7] = -packet[3][1]
                    faces.append(face)

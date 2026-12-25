"""Sliding contact with old cup marks. Amounts are optical coverage, not liquid."""

import mujoco as mj
import numpy as np


class PadResidue:
    def __init__(self, m, tips, tops, history, clean):
        self.model = m
        self.tops = tops
        self.history = history
        self.clean = clean
        self.trail = np.zeros_like(clean)
        # A tip landmark alone misses the neighbouring nail and pad
        # primitives when the wrist rolls onto an edge.
        fingers = m.geom_bodyid[np.ravel(tips)]
        self.pad = np.isin(m.geom_bodyid, fingers) & (m.geom_contype != 0)
        self.tips = np.ravel(tips)
        self.carried = {}
        self.last = {}
        self.pitch = 0.24 / clean.shape[-1]
        self.axis = (np.arange(clean.shape[-1]) + 0.5) * self.pitch - 0.12
        r = np.hypot(self.axis[:, None], self.axis)
        self.source = np.exp(
            -0.5 * ((r[None] - history[:, 2, None, None]) / 0.0024) ** 2
        )
        self.source *= history[:, 3, None, None]
        self.enabled = bool(history[:, 3].any())

    def nearby(self, d):
        if not self.enabled:
            return False
        # Include the finger length and the next control interval's travel.
        delta = d.geom_xpos[self.tips, None, :2] - self.history[None, :, :2]
        return bool(np.any(np.max(abs(delta), axis=2) < 0.26))

    def step(self, d, dt):
        if not self.enabled:
            return
        contacts = d.contact
        a, b = contacts.geom.T
        hit = (self.pad[a] & (self.tops[b] > 0)) | (self.pad[b] & (self.tops[a] > 0))
        active = set()
        for row in np.flatnonzero(
            hit & (contacts.efc_address >= 0) & (np.abs(contacts.frame[:, 2]) > 0.98)
        ):
            tip, surface = contacts.geom[row]
            if not self.pad[tip]:
                tip, surface = surface, tip
            top = self.tops[surface]
            if min(abs(top - 0.74), abs(top - 0.94)) > 0.001:
                continue
            wrench = np.empty(6)
            mj.mj_contactForce(self.model, d, int(row), wrench)
            if wrench[0] <= 0.01:
                continue
            p = contacts.pos[row]
            body = self.model.geom_bodyid[tip]
            # MuJoCo cvel is expressed about the tree centre of mass.
            v = d.cvel[body]
            velocity = v[3:] + np.cross(
                v[:3], p - d.subtree_com[self.model.body_rootid[body]]
            )
            move = velocity[:2] * dt
            # Box contacts can lie centimetres apart. Keep the film on
            # each corner in its own local frame even as the wrist turns.
            corner = ()
            if self.model.geom_type[tip] == mj.mjtGeom.mjGEOM_BOX:
                local = d.geom_xmat[tip].reshape(3, 3).T @ (p - d.geom_xpos[tip])
                corner = tuple(local > 0)
            elif self.model.geom_type[tip] == mj.mjtGeom.mjGEOM_CAPSULE:
                corner = (np.dot(p - d.geom_xpos[tip], d.geom_xmat[tip, 2::3]) > 0,)
            first = 0 if top < 0.8 else 2
            for j in (first, first + 1):
                xy = p[:2] - self.history[j, :2]
                if self.history[j, 3] <= 0 or np.linalg.norm(xy) > 0.104:
                    continue
                key = (tip, j, corner)
                active.add(key)
                self.last[key] = (d.time, d.geom_xpos[tip].copy())
                distance = np.linalg.norm(move)
                if 0.002 * dt < distance <= 1.2 * dt:
                    self.stroke(key, xy, move, wrench[0], distance)
        # A lightly loaded jaw can chatter across several physics samples.
        # Keep residue through brief gaps, without depositing during flight.
        for key in self.carried.keys() - active:
            when, pos = self.last[key]
            delta = d.geom_xpos[key[0]] - pos
            if (
                d.time - when > 0.032
                or abs(delta[2]) > 0.001
                or delta @ delta > 0.009**2
            ):
                del self.carried[key]
                del self.last[key]

    def stroke(self, key, xy, move, force, distance):
        tip, j, _ = key
        # Split long steps to keep the track continuous. The patch widens
        # with load and stays bounded by the width of the tip.
        pressure = force / (force + 0.65)
        sigma = min(
            0.0021 + 0.0017 * pressure, max(0.0018, self.model.geom_size[tip, 0] * 0.72)
        )
        count = int(np.ceil(distance / (0.5 * self.pitch)))
        ds = distance / count
        pickup = -np.expm1(-ds * 125 * pressure)
        release = -np.expm1(-ds * 78)
        carried = self.carried.get(key, 0.0)
        for i in range(count):
            x, y = xy - move * ((count - i - 0.5) / count)
            if x * x + y * y > 0.104**2:
                continue
            ix, iy = np.searchsorted(self.axis, [x, y])
            cells = np.s_[iy - 4 : iy + 4, ix - 4 : ix + 4]
            r2 = (self.axis[cells[0], None] - y) ** 2 + (
                self.axis[None, cells[1]] - x
            ) ** 2
            patch = np.exp(-0.5 * r2 / sigma**2)
            clean = self.clean[j][cells]
            trail = self.trail[j][cells]
            removed = pickup * patch
            lifted = np.sum((clean * self.source[j][cells] + trail) * removed)
            clean *= 1 - removed
            trail *= 1 - removed
            trail += carried * release * patch / patch.sum()
            carried = carried * (1 - release) + lifted
        self.carried[key] = carried

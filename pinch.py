"""A friction-limited contact constraint at opposing gripper surfaces."""

import mujoco as mj
import numpy as np


def cover_candidates(piece, mid, reach):
    """Interior projections, three edge projections and vertices near a pinch."""
    tri = piece.tri
    points = piece.p[tri].astype(float)
    near = ((points.min(1) <= mid + reach) & (points.max(1) >= mid - reach)).all(1)
    if not near.any():
        return None
    points = points[near]
    tri = tri[near]
    # A nondegenerate triangle has one orthogonal projection in its plane.
    a, b, c = points.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    denom = (normal * normal).sum(1)
    uvw = np.stack(
        [
            (np.cross(s - mid, t - mid) * normal).sum(1)
            for s, t in ((b, c), (c, a), (a, b))
        ],
        1,
    ) / np.maximum(denom[:, None], 1e-22)
    valid = (denom > 1e-22) & (uvw >= 0).all(1)
    edges = np.roll(points, -1, axis=1) - points
    t = np.clip(
        ((mid - points) * edges).sum(2) / np.maximum((edges * edges).sum(2), 1e-18),
        0,
        1,
    )
    eye = np.eye(3)
    weights = eye * (1 - t[:, :, None]) + np.roll(eye, -1, axis=0) * t[:, :, None]
    bary = np.vstack([uvw[valid], weights.reshape(-1, 3), np.tile(eye, (len(tri), 1))])
    ids = np.vstack([tri[valid], np.repeat(tri, 3, axis=0), np.repeat(tri, 3, axis=0)])
    return np.einsum("ij,ijk->ik", bary, piece.p[ids]), ids, bary


class Pinch:
    cover_stiffness = 82.0
    extension_limit = 0.029

    @staticmethod
    def friction_limit(pressure):
        return 2 * 0.78 * pressure + 0.04

    def __init__(self, m):
        self.m = m
        self.robot_end = m.geom_bodyid[m.geom("block").id]
        if mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "chassis_base") >= 0:
            self.kind = "s1"
            self.tips = np.array([
                [m.geom(f"astribot_gripper_{side}_geom_{jaw}112").id for jaw in "LR"]
                for side in ("right", "left")
            ])
            self.reset()
            return
        self.kind = "taku"
        if mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "fixed_jaw_sph_tip1") >= 0:
            self.kind = "so101"
            self.tips = np.array(
                [[m.geom(s + "_jaw_sph_tip1").id for s in ("fixed", "moving")]]
            )
        elif mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "link7") >= 0 and m.nu == 7:
            self.kind = "piper"
            self.tips = np.array(
                [
                    [
                        next(
                            i
                            for i in range(m.ngeom)
                            if m.geom_bodyid[i] == m.body(name).id
                            and m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX
                            and m.geom_contype[i]
                        )
                        for name in ("link7", "link8")
                    ]
                ]
            )
        else:
            self.tips = np.array(
                [
                    [
                        m.geom(f"{side}_gripper_{jaw}_collision_nail_tip").id
                        for jaw in ("front", "rear")
                    ]
                    for side in ("right", "left")
                ]
            )
        self.reset()

    def reset(self):
        self.piece = None
        self.hand = None
        self.last = np.full(len(self.tips), np.nan)
        self.force = np.zeros(self.m.nv)
        self.load = 0.0
        self.support = 0.0
        self.contact_z = 0.0
        self.slip = False
        self.blocked = False

    def release(self, slip=False):
        self.piece.grab = -1
        self.piece.patch = None
        self.piece = None
        self.force[:] = 0
        self.load = 0.0
        self.slip = slip
        self.blocked = True

    @staticmethod
    def contact_skin(piece):
        # The compressed folded cover has two layers plus the seam allowance.
        return 0.004 if piece.body else piece.skin

    def compression(self, piece, ids, gap):
        radius = 0 if self.kind in ("piper","s1") else self.m.geom_size[ids[0], 0]
        thickness = 2 * self.contact_skin(piece) + (
            0.002 if self.kind == "taku" else 2 * radius
        )
        pressure = np.clip(390 * (thickness - gap), 0, 6)
        return thickness, pressure

    def points(self, d):
        tips = d.geom_xpos[self.tips]
        if self.kind == "s1":
            frame = d.geom_xmat[self.tips].reshape(2,2,3,3)
            tips += frame[:,:,:,2]*.018 + frame[:,:,:,0]*np.array([-.005,.005])[None,:,None]
        if self.kind == "piper":
            # Opposing distal pad edges, in the link6 frame.
            distal = d.body("link6").xmat.reshape(3, 3)[:, 2]
            tips += distal * 0.015
            tips += (
                np.array([1, -1])[None, :, None]
                * 0.0025
                * d.body("link6").xmat.reshape(3, 3)[:, 1]
            )
        return tips

    def tip_distance(self, d, ids, tips, samples):
        """Larger signed distance to the two jaw surfaces, in metres."""
        delta = samples[:, None, :] - tips
        if self.kind in ("piper","s1"):
            local = np.einsum(
                "ijk,jkl->ijl",
                samples[:, None, :] - d.geom_xpos[ids],
                d.geom_xmat[ids].reshape(2, 3, 3),
            )
            error = np.linalg.norm(
                np.maximum(abs(local) - self.m.geom_size[ids], 0), axis=2
            ).max(1)
        else:
            direction = d.geom_xmat[ids].reshape(2, 3, 3)[:, :, 2]
            along = np.einsum("ijk,jk->ij", delta, direction)
            along = np.clip(along, -self.m.geom_size[ids, 1], self.m.geom_size[ids, 1])
            distance = np.linalg.norm(delta - along[:, :, None] * direction, axis=2)
            error = (distance - self.m.geom_size[ids, 0]).max(1)
        return error

    def update(self, d, items):
        tips = self.points(d)
        axis = tips[:, 1] - tips[:, 0]
        gap = np.linalg.norm(axis, axis=1)
        opening = gap > self.last + 0.0001
        closing = gap < self.last - 0.00001
        self.last = gap
        if self.blocked:
            if gap[self.hand] > 0.035:
                self.blocked = False
            else:
                return
        for hand in range(len(tips)):
            if self.piece is not None and self.hand != hand:
                continue
            mid = tips[hand].mean(0)
            if self.piece is not None:
                piece = self.piece
                self.tightest = min(self.tightest, d.ctrl[-1])
                if (
                    gap[hand] > self.contact_skin(piece) * 2 + 0.003
                    or piece.grab < 0
                    or (
                        self.kind not in ("taku", "s1")
                        and opening[hand]
                        and (not piece.body or d.ctrl[-1] > self.tightest + 0.0001)
                        and gap[hand]
                        > (
                            0.006
                            if piece.body
                            else self.contact_skin(piece) * 2 - 0.0006
                        )
                        and d.ctrl[-1] > (-0.15 if self.kind == "so101" else 0.001)
                    )
                ):
                    self.release()
                    return
                piece.target[:] = (
                    mid + d.geom_xmat[self.tips[hand, 0]].reshape(3, 3) @ self.offset
                )
                return
            if not closing[hand] or gap[hand] > 0.024:
                continue
            for piece in items.values():
                if not piece.enabled or piece.grab >= 0:
                    continue
                # Require the fabric between the jaws and within both tip capsules.
                if gap[hand] > 2 * (self.contact_skin(piece) + 0.001):
                    continue
                if np.any(abs(piece.p[0] - mid) > 2.0):
                    continue
                ids = self.tips[hand]
                samples = piece.p
                continuous = piece.body or piece.hemmed
                if continuous:
                    reach = (
                        self.contact_skin(piece)
                        + 0.001
                        + gap[hand] * 0.5
                        + 2 * np.linalg.norm(self.m.geom_size[ids], axis=1).max()
                    )
                    candidates = cover_candidates(piece, mid, reach)
                    if candidates is None:
                        continue
                    samples, triangles, bary = candidates
                error = self.tip_distance(d, ids, tips[hand], samples)
                node = int(error.argmin())
                if error[node] > self.contact_skin(piece) + 0.001:
                    continue
                frame = d.geom_xmat[ids[0]].reshape(3, 3)
                offset = np.zeros(3)
                if self.kind in ("piper","s1"):
                    offset = (samples[node] - mid) @ frame
                    offset[2] = 0
                if continuous:
                    vertices = triangles[node].copy()
                    weights = bary[node].astype(np.float32)
                # An approaching jaw has no friction budget until it
                # compresses the material. Keep closing before attaching.
                _, pressure = self.compression(piece, ids, gap[hand])
                if pressure <= 0:
                    continue
                if piece.body:
                    # First touch need not stick. Allow the jaws to continue
                    # closing until friction can hold the initial spring load.
                    base = weights @ piece.base[vertices]
                    filling = weights @ piece.weights[vertices]
                    anchor = (
                        base @ d.xmat[piece.body].reshape(3, 3).T
                        + filling @ d.xpos[piece.cells]
                    )
                    extension = np.linalg.norm(mid + frame @ offset - anchor)
                    if (
                        self.cover_stiffness * extension
                        > self.friction_limit(pressure)
                        or extension > self.extension_limit
                    ):
                        continue
                self.tightest = d.ctrl[-1]
                self.extension = None
                self.piece = piece
                self.hand = hand
                piece.grab = node
                if continuous:
                    piece.grab = int(vertices[weights.argmax()])
                    piece.patch = (vertices, weights)
                if piece.body:
                    self.base = base
                    self.weights = filling
                self.offset = offset
                piece.target[:] = mid + frame @ offset
                self.slip = False
                return

    def normal_support(self, d):
        """Signed vertical force on the filling from rigid robot contacts."""
        piece = self.piece
        if piece is None or not piece.body:
            return 0.0
        result = 0.0
        wrench = np.empty(6)
        bodies = self.m.geom_bodyid[d.contact.geom]
        robot = (bodies > 0) & (bodies < self.robot_end)
        filling = np.isin(bodies, piece.cells)
        for i in np.flatnonzero((robot & filling[:, ::-1]).any(axis=1)):
            sign = 1 if robot[i, 0] else -1
            c = d.contact[i]
            mj.mj_contactForce(self.m, d, i, wrench)
            result += sign * wrench[:3] @ c.frame.reshape(3, 3)[:, 2]
        return result

    def feedback(self, d):
        self.force[:] = 0
        if self.piece is None:
            return
        piece = self.piece
        ids = self.tips[self.hand]
        contacts = self.points(d)[self.hand]
        normal = contacts[1] - contacts[0]
        gap = np.linalg.norm(normal)
        normal /= max(gap, 1.0e-7)
        thickness, pressure = self.compression(piece, ids, gap)
        if piece.body:
            if gap > self.last[self.hand] + 0.00025 and gap > thickness - 0.001:
                self.release()
                return
            # Cover tension acts on all eight cells through the same interpolation
            # as the rendered shell. Apply the reciprocal load at the fingers.
            anchor = (
                self.base @ d.xmat[piece.body].reshape(3, 3).T
                + self.weights @ d.xpos[piece.cells]
            )
            point = contacts.mean(0) + d.geom_xmat[ids[0]].reshape(3, 3) @ self.offset
            extension = point - anchor
            speed = (
                0 if self.extension is None else (extension - self.extension) / 0.004
            )
            pull = self.cover_stiffness * extension + 2.7 * speed
            self.extension = extension
            self.pull_z = float(pull[2])
            self.load = float(np.linalg.norm(pull))
            if (
                self.load > self.friction_limit(pressure)
                or np.linalg.norm(extension) > self.extension_limit
            ):
                self.release(True)
                return
            for w, cell in zip(self.weights, piece.cells, strict=True):
                mj.mj_applyFT(self.m, d, w * pull, np.zeros(3), point, cell, self.force)
            for sign, idx in zip((-1, 1), ids, strict=True):
                mj.mj_applyFT(
                    self.m,
                    d,
                    -0.5 * pull + sign * pressure * normal,
                    np.zeros(3),
                    point,
                    self.m.geom_bodyid[idx],
                    self.force,
                )
            return
        # Gravity and any supporting surfaces already enter the projections.
        drag = piece.reaction.astype(float)
        self.load = float(np.linalg.norm(drag))
        point = piece.p[piece.grab]
        if piece.patch is not None:
            vertices, weights = piece.patch
            point = weights @ piece.p[vertices]
        if self.load > self.friction_limit(pressure) or np.linalg.norm(
            point - piece.target
        ) > 2.8 * self.contact_skin(piece):
            self.release(True)
            return
        for sign, idx in zip((-1, 1), ids, strict=True):
            mj.mj_applyFT(
                self.m,
                d,
                0.5 * drag + normal * sign * pressure,
                np.zeros(3),
                point,
                self.m.geom_bodyid[idx],
                self.force,
            )

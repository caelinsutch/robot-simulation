import numpy as np


class PickPlace:
    def reset(self, d, rng):
        d.joint("object_pose").qpos[:2] += rng.uniform(-0.04, 0.04, 2)
        self.grasp = self.lift = self.slip = False
        self.held = self.steps = 0
        self.collisions = set()
        self.peak = 0.0

    def score(self, e):
        m, d = e.m, e.d
        self.steps += 1
        fingers = set()
        contacts = []
        for c in d.contact:
            a, b = c.geom
            if e.block in (a, b):
                g = a + b - e.block
                contacts.append(g)
                name = m.geom(g).name
                if e.robot != "taku":
                    body = m.body(m.geom_bodyid[g]).name
                    if body in ("gripper", "moving_jaw_so101_v1", "link7", "link8"):
                        fingers.add(body)
                for side in ("front", "rear"):
                    if name.startswith("right_gripper_" + side + "_collision_") and (
                        "pad" in name or "nail" in name
                    ):
                        fingers.add(side)
            elif (0 < m.geom_bodyid[a] < m.geom_bodyid[e.block]) != (
                0 < m.geom_bodyid[b] < m.geom_bodyid[e.block]
            ) and m.geom("apt_floor").id not in (a, b):
                self.collisions.add((m.geom(a).name, m.geom(b).name))
        obj = d.geom_xpos[e.block]
        pinch = len(fingers) == 2
        self.grasp |= pinch
        self.peak = max(self.peak, float(obj[2] - 0.765))
        bench = e.robot != "taku"
        self.lift |= pinch and obj[2] >= (0.815 if bench else 0.845)
        self.slip |= bool(
            self.lift and not pinch and np.linalg.norm(obj - e.goal) > 0.10
        )
        support = m.geom("worktop").id if bench else e.tray
        support_body = int(m.geom_bodyid[support])
        released = support in contacts and all(
            m.geom_bodyid[g] == support_body for g in contacts
        )
        if support_body:
            # The target must itself be resting upright on the worktop.
            tray = d.body(support_body)
            top = m.geom("worktop").id
            released = bool(
                released
                and tray.xmat[8] > 0.99
                and np.linalg.norm(tray.cvel) < 0.05
                and any(
                    top in c.geom and support_body in m.geom_bodyid[c.geom]
                    for c in d.contact
                )
            )
        settled = (
            released
            and np.linalg.norm(obj - e.goal) < (0.02 if bench else 0.085)
            and np.linalg.norm(d.qvel[e.adr : e.adr + 6]) < 0.05
        )
        self.held = self.held + 1 if settled else 0
        placement = self.held >= (65 if bench else 25)
        success = bool(placement and self.lift)
        fallen = bool(obj[2] < 0.5)
        return (
            1.0 if success else -1.0 if fallen else 0.0,
            success or fallen,
            self.steps >= 750,
            {
                "task": "lift_return" if bench else "pick_place",
                "success": success,
                "fallen": fallen,
                "placement": placement,
                "pinch": pinch,
                "grasp": self.grasp,
                "lift": bool(self.lift),
                "peak": self.peak,
                "slip": self.slip,
                "collisions": sorted(self.collisions),
            },
        )


class ClothTransfer:
    """Measure free clearance of the lowest particle and settled centroid travel."""

    def __init__(self, piece):
        self.piece = piece
        self.start = piece.p.mean(0)
        self.steps = 0
        self.peak = 0.0
        self.held = 0
        self.grasp = False

    def score(self, e):
        self.steps += 1
        pinch = e.fabrics.pinch
        piece = self.piece
        held = pinch.piece is piece
        self.grasp |= held
        z = piece.p[:, 2]
        if held:
            bottom = z.min()
            if piece.body:
                bottom = min(bottom, piece.filling_bottom(e.d))
            self.peak = max(self.peak, float(bottom - 0.74))
        travel = float(np.linalg.norm((piece.p.mean(0) - self.start)[:2]))
        resting = (
            piece.grab < 0
            and 0.739 < z.min() < 0.746
            and z.max() < (0.836 if piece.body else 0.82)
            and (piece.sleep is not None or np.max(abs(piece.p - piece.prev)) < 0.0005)
        )
        self.held = self.held + 1 if resting else 0
        success = (
            self.peak > 0.008 and travel > 0.035 and self.held >= 20 and not pinch.slip
        )
        return (
            float(success),
            False,
            self.steps >= 750,
            {
                "task": "pillow_transfer" if piece.body else "cloth_transfer",
                "pinch": held,
                "grasp": self.grasp,
                "slip": pinch.slip,
                "load": pinch.load,
                "support_z": pinch.support,
                "contact_z": pinch.contact_z,
                "peak": self.peak,
                "travel": travel,
                "success": bool(success),
            },
        )

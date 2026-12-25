"""Inward opening door, sprung handle and sliding latch. SI units."""

from xml.etree.ElementTree import SubElement

import numpy as np

from entry_finish import contacts

HINGE = np.array([3.389, 1.369, 0])
HUB = np.array([3.344, 0.488, 1.061])
BOLT = np.array([3.415, 0.407, 1.061])
# Rear wall of the landing, two returns, lintel, ceiling and floor.
SHELL = [
    ((3.5, 2.186, 1.45), (0.05, 0.814, 1.45)),
    ((3.5, 0.89, 2.525), (0.05, 0.482, 0.375)),
    ((4.84, 0.89, 1.3), (0.05, 0.89, 1.3)),
    ((4.17, 0.05, 1.3), (0.62, 0.05, 1.3)),
    ((4.17, 1.73, 1.3), (0.62, 0.05, 1.3)),
    ((4.17, 0.89, 2.55), (0.62, 0.79, 0.05)),
    ((4.145, 0.89, -0.05), (0.645, 0.79, 0.05)),
    ((3.50, 0.254, 1.3), (0.05, 0.154, 1.3)),
    ((3.50, 1.526, 1.3), (0.05, 0.154, 1.3)),
]


def install(w, props, tendons):
    from furnishing import collider, xyz

    for k, (pos, half) in enumerate(SHELL):
        # The apartment's infinite ground plane supports the landing too.
        if k != 6:
            collider(w, "box", pos, half, name=f"landing{k}", priority="1")
    collider(w, "box", (3.499, 0.89, 0.003), (0.051, 0.481, 0.003), name="sill")
    collider(w, "box", (4.756, 0.89, 1.39), (0.031, 0.361, 0.468), name="landing_print")
    collider(w, "sphere", (4.13, 0.89, 2.368), (0.098,), name="landing_globe")
    for sign in [-1, 1]:
        collider(w, "box", (4.165, 0.89 + 0.776 * sign, 0.063), (0.622, 0.014, 0.063))
    collider(w, "box", (4.778, 0.89, 0.063), (0.012, 0.79, 0.063))
    # A dedicated contact bit isolates the strike from the leaf and casing.
    collider(
        w,
        "box",
        (3.403, 0.397, 1.061),
        (0.003, 0.011, 0.017),
        name="strike",
        contype="0",
        conaffinity="1024",
        friction=".15 .001 .001",
        priority="2",
    )
    collider(
        w,
        "box",
        (3.396, 0.399, 1.061),
        (0.010, 0.002, 0.017),
        euler="0 0 .722",
        name="strike_ramp",
        contype="0",
        conaffinity="1024",
        friction=".11 .001 .001",
        priority="2",
    )
    door = props["entry"] = SubElement(w, "body", name="entry", pos=xyz(HINGE))
    SubElement(
        door,
        "joint",
        name="entry",
        type="hinge",
        axis="0 0 -1",
        limited="true",
        range="0 1.52",
        damping="4.2",
        frictionloss=".46",
        solreflimit=".004 1",
    )
    collider(
        door,
        "box",
        np.array([3.414, 0.89, 1.074]) - HINGE,
        (0.018, 0.475, 1.064),
        26.0,
        name="entry_door",
        group="2",
        rgba=".12 .23 .17 1",
        priority="1",
    )
    contacts(w, collider, door, HINGE)
    collider(
        door,
        "box",
        np.array([3.393, 0.488, 1.02]) - HINGE,
        (0.003, 0.024, 0.088),
        0.16,
        name="entry_plate",
        group="2",
        rgba=".7 .5 .2 1",
    )
    handle = SubElement(door, "body", name="lever", pos=xyz(HUB - HINGE))
    SubElement(
        handle,
        "joint",
        name="lever",
        type="hinge",
        axis="-1 0 0",
        limited="true",
        range="0 .55",
        stiffness="1.52",
        springref="-.145",
        armature=".0014",
        damping=".105",
        solreflimit=".004 1",
    )
    collider(
        handle,
        "capsule",
        (0, 0.061, 0),
        (0.0105, 0.051),
        0.162,
        zaxis="0 1 0",
        priority="1",
        name="entry_lever",
        group="2",
        rgba=".73 .5 .2 1",
    )
    collider(
        handle,
        "capsule",
        (0.016, 0, 0),
        (0.012, 0.017),
        0.087,
        zaxis="1 0 0",
        priority="1",
        name="entry_spindle",
        group="2",
        rgba=".73 .5 .2 1",
    )
    collider(
        handle,
        "capsule",
        (0.14, 0.061, 0),
        (0.0105, 0.051),
        0.162,
        zaxis="0 1 0",
        name="entry_outer_lever",
        group="2",
        rgba=".73 .5 .2 1",
    )
    collider(
        handle,
        "capsule",
        (0.124, 0, 0),
        (0.012, 0.017),
        0.087,
        zaxis="1 0 0",
        name="entry_outer_spindle",
        group="2",
        rgba=".73 .5 .2 1",
    )
    latch = SubElement(door, "body", name="bolt", pos=xyz(BOLT - HINGE))
    SubElement(
        latch,
        "joint",
        name="bolt",
        type="slide",
        axis="0 1 0",
        limited="true",
        range="0 .017",
        damping="3.1",
        stiffness="215",
        springref="-.003",
        solreflimit=".003 1",
    )
    collider(
        latch,
        "box",
        (0, 0, 0),
        (0.007, 0.007, 0.012),
        0.048,
        contype="1024",
        conaffinity="0",
        name="bolt_tip",
        group="2",
        rgba=".72 .5 .24 1",
    )
    # One-sided coupling. Closing against the keeper can compress the bolt
    # independently of the spindle, while turning the grip pulls it back.
    link = SubElement(
        tendons, "fixed", name="entry_link", stiffness="12800", springlength="0 .05"
    )
    SubElement(link, "joint", joint="bolt", coef="1")
    SubElement(link, "joint", joint="lever", coef="-.028")


def pull(d, name, start, dx, dy):
    if name == "lever":
        j = d.joint("lever")
        goal = np.clip(start + dy * 0.006, 0, 0.55)
        j.qfrc_applied[0] += np.clip(6.4 * (goal - j.qpos[0]), -1.65, 1.65)
    j = d.joint("entry")
    if name == "entry" or abs(dx) > 4:
        # Horizontal motion pulls the leaf out from the frame.
        j.qfrc_applied[0] += np.clip(-dx * 0.155 - 11 * j.qvel[0], -26, 26)


# Material batch per moving assembly. Render in its original closed pose,
# then use the current body's rigid transform for RGB and shadows.
DRAW = {
    "entry_door": (-29, HINGE),
    "entry_plate": (5, HINGE),
    "entry_lever": (5, HUB),
    "bolt_tip": (5, BOLT),
    "landing0": (-28, np.zeros(3)),
}


def stock(pos, half, kind=0, r=0.002):
    from appliances import bevel
    from tableware import unit

    p = bevel(pos, half, r)
    a, b, c = p.reshape(-1, 3, 3).transpose(1, 0, 2)
    n = unit(np.cross(b - a, c - a))
    return np.c_[
        p, np.repeat(n, 3, axis=0), np.full(len(p), kind), np.zeros(len(p))
    ], np.arange(len(p)).reshape(-1, 3)


def landing():
    from cabinet_finish import combine, turning

    parts = [
        stock(pos, half, 1 if k == 6 else 0) for k, (pos, half) in enumerate(SHELL)
    ]
    parts.append(stock((3.5, -1.296, 1.45), (0.05, 1.704, 1.45)))
    parts.append(stock((3.499, 0.89, 0.003), (0.051, 0.481, 0.003), 2))
    for sign in (-1, 1):
        parts.append(
            stock((3.49, 0.89 + 0.479 * sign, 1.075), (0.061, 0.004, 1.075), 3)
        )
        parts.append(
            stock((4.165, 0.89 + sign * 0.776, 0.063), (0.622, 0.014, 0.063), 3)
        )
        parts.append(
            stock((4.166, 0.89 + sign * 0.773, 0.127), (0.623, 0.017, 0.006), 3)
        )
    parts.extend(
        [
            stock((4.778, 0.89, 0.063), (0.012, 0.79, 0.063), 3),
            stock((4.775, 0.89, 0.127), (0.015, 0.787, 0.006), 3),
        ]
    )
    # White oak frame, linen mat and a relief print on the end wall.
    parts.append(stock((4.762, 0.89, 1.39), (0.014, 0.339, 0.446), 4))
    for sign in (-1, 1):
        parts.append(stock((4.749, 0.89 + 0.35 * sign, 1.39), (0.024, 0.011, 0.468), 2))
        parts.append(
            stock((4.749, 0.89, 1.39 + 0.457 * sign), (0.024, 0.339, 0.011), 2)
        )
    # Small opal globe in a stepped ceiling fitting.
    for kind, profile in [
        (
            5,
            [
                (0, -47),
                (26, -47),
                (30, -43),
                (30, -30),
                (42, -22),
                (64, -18),
                (67, -14),
                (67, 0),
                (0, 0),
            ],
        ),
        (
            6,
            [
                (98 * np.sin(a), -132 - 98 * np.cos(a))
                for a in np.linspace(0, np.pi, 36)
            ],
        ),
    ]:
        v, f = turning(profile, 2, [4.13, 0.89, 2.5], 64)
        v[:, 6] = kind
        parts.append((v, f))
    return combine(parts)


def double(parts):
    # Opposite fittings on the landing face share spindle rotation.
    v, f = parts
    other = v.copy()
    other[:, 0] = 2 * 3.414 - other[:, 0]
    other[:, 3] *= -1
    from cabinet_finish import combine

    return combine([parts, (other, f[:, ::-1])])


def mesh(name):
    from cabinet_finish import combine
    from entry_finish import lever, panels

    if name == "landing0":
        return landing()
    if name == "entry_door":
        return combine(
            [stock((3.414, 0.89, 1.074), (0.018, 0.475, 1.064), r=0.004), panels(True)]
        )
    if name == "entry_plate":
        fixed = double(lever(False))
        fixed[0][:, 6] = -7
        return combine(
            [fixed, stock((3.414, 0.414, 1.061), (0.015, 0.001, 0.048), -8, 0.0006)]
        )
    if name == "entry_lever":
        v, f = double(lever(True))
        v[:, 6] = -6
        return v, f
    return stock(BOLT, (0.007, 0.007, 0.012), -8, 0.0013)

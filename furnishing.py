"""Contact geometry in metres, kilos and seconds. Original poses stored in owners.json."""

import itertools
import math
from xml.etree.ElementTree import SubElement

import basin_contact
import backsplash
import bindings
import ceramic_contact
import timber
import tray

CENTERS = (-1.14, -0.25, 0.64)
ROWS = 4
COLS = 5
FOAM_COUNT = 6 * ROWS * COLS
BALL_RADIUS = 0.12
BALL_MASS = 5.0


def xyz(v):
    return " ".join(str(float(x)) for x in v)


def collider(parent, kind, p, size, mass=None, **attrs):
    opts = {
        "group": "3",
        "rgba": "0 0 0 0",
        "friction": ".69 .003 .0002",
        "solref": ".005 1",
        "solimp": ".94 .99 .001",
    }
    if mass is not None:
        opts["mass"] = str(mass)
    else:
        opts.update(contype="0", conaffinity="1")
    opts.update(attrs)
    return SubElement(parent, "geom", type=kind, pos=xyz(p), size=xyz(size), **opts)


def upholstery(w, tendons):
    # Independent vertical (seat) and horizontal (back) degrees of freedom.
    # Tendon length is the displacement difference of adjacent spring cells.
    for bank in ("seat", "back"):
        for panel, center in enumerate(CENTERS):
            for row in range(ROWS):
                for col in range(COLS):
                    name = f"{bank}{panel}_{row}_{col}"
                    y = center + (col - 2) * 0.176
                    if bank == "seat":
                        pos = (-2.95 + 0.175 * (row + 0.5), y, 0.505)
                        size = (0.0874, 0.0879, 0.045)
                        axis = "0 0 -1"
                    else:
                        z = 0.55 + 0.13 * (row + 0.5)
                        pos = (-2.925 - 0.16 * (z - 0.747), y, z)
                        size = (0.05, 0.0879, 0.0649)
                        axis = "-1 0 0"
                    b = SubElement(w, "body", name=name, pos=xyz(pos), gravcomp="1")
                    SubElement(
                        b,
                        "joint",
                        name=name,
                        type="slide",
                        axis=axis,
                        range="-.012 .089",
                        stiffness="440",
                        damping="16",
                        solreflimit=".005 1",
                    )
                    collider(
                        b,
                        "box",
                        (0, 0, 0),
                        size,
                        0.24,
                        contype="2",
                        conaffinity="1",
                        friction="1.15 .01 .001",
                        solref=".012 1",
                        solimp=".78 .95 .009",
                    )
                    for r, c in [(row - 1, col), (row, col - 1)]:
                        if min(r, c) < 0:
                            continue
                        f = SubElement(
                            tendons,
                            "fixed",
                            stiffness="95",
                            damping="1.2",
                            springlength="0",
                        )
                        SubElement(f, "joint", joint=name, coef="1")
                        SubElement(
                            f, "joint", joint=f"{bank}{panel}_{r}_{c}", coef="-1"
                        )


def sink(w, assets):
    """Recess, lip, tapered bowl and spout matching the exported kitchen."""

    def slab(name, x0, x1, y0, y1, z0, z1):
        collider(
            w,
            "box",
            ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
            ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2),
            name=name,
            solimp=".98 .999 .001",
        )

    slab("counter_left", -1.85, -0.09, 2.22, 2.94, 0.88, 0.94)
    slab("counter_right", 0.55, 3.15, 2.22, 2.94, 0.88, 0.94)
    slab("counter_front", -0.09, 0.55, 2.22, 2.34, 0.88, 0.94)
    slab("counter_back", -0.09, 0.55, 2.72, 2.94, 0.88, 0.94)
    basin_contact.install(w, assets, slab)
    collider(w, "cylinder", (0.23, 2.81, 1.005), (0.028, 0.068))
    path = (
        [(0.23, 2.81, 1.07)]
        + [
            (
                0.23,
                2.675 + 0.135 * math.cos(i * math.pi / 10),
                1.195 + 0.135 * math.sin(i * math.pi / 10),
            )
            for i in range(11)
        ]
        + [(0.23, 2.54, 1.15)]
    )
    for a, b in itertools.pairwise(path):
        collider(w, "capsule", (0, 0, 0), (0.015,), fromto=xyz(a + b)).attrib.pop("pos")
    collider(w, "cylinder", (0.23, 2.54, 1.158), (0.022, 0.032))


def pillow_hull(assets, name, pos, shell):
    """Keep each compliant octant inside the smooth sewn envelope."""
    import numpy as np

    # Include a narrow overlap at internal cuts to bridge small shear motions.
    sign = np.sign(pos)
    inside = (shell * sign >= -0.002).all(axis=1)
    points = shell[inside]
    seam = np.maximum(points * sign, 0)
    # Duplicate the shared boundaries a little past each cut. Do not extend
    # the outer welt in the direction of the face normal.
    seam[seam < 1e-6] = -0.002
    vertices = np.vstack((seam * sign, -0.002 * sign)) - pos
    SubElement(
        assets,
        "mesh",
        name=name,
        vertex=xyz(vertices.round(7).ravel()),
        inertia="convex",
    )
    return name


def build(w, tendons, bench_pillow=False, assets=None):
    import numpy as np

    from hardwood import rounded_block

    vertices, _ = rounded_block()
    hull = np.unique(vertices[:, :3].round(8), axis=0)
    SubElement(
        assets,
        "mesh",
        name="rounded_maple",
        vertex=xyz(hull.ravel()),
        inertia="convex",
        maxhullvert=str(len(hull)),
    )
    block = w.find("body[@name='cube']/geom[@name='block']")
    del block.attrib["size"]
    block.attrib.update(type="mesh", mesh="rounded_maple")
    for i, (p, h) in enumerate(timber.aprons()):
        collider(w, "box", p, h, name=f"apron{i}")
    for g in w.findall("geom"):
        if g.get("pos") in (
            # The lightweight room keeps the fixed tray. Detailed apartments
            # replace its floor and rails with one free assembly below.
            ".72 .08 .75",
            ".59 .08 .775",
            ".85 .08 .775",
            ".72 -.05 .775",
            ".72 .21 .775",
            ".65 2.59 .44",
            ".65 2.58 .91",
            ".74 2.72 1.89",
            "1.01 2.72 1.9",
            "-2.26 2.52 1.01",
            "-2 2.1 1.22",
        ):
            w.remove(g)
            continue
        if g.get("pos") == "3.5 0 .18":
            g.attrib.update(name="east_wall", pos="3.5 -1.296 1.45", size=".05 1.704 1.45")
        if g.get("pos") == "0 -3 .18":
            g.attrib.update(name="south_wall", pos="0 -3 1.45", size="3.5 .05 1.45")
        if g.get("name") in ("east_wall", "south_wall") or g.get("pos") in (
            "-3.5 0 1.45",
            "0 3 1.45",
        ):
            g.attrib.update(solref=".005 1", solimp=".98 .999 .001", priority="1")
        # Keep static backing and foam from contacting one another.
        g.set("contype", "0")
        g.set("conaffinity", "1")
        if g.get("pos") == ".91 0 .71":
            g.attrib.update(solref=".005 1", solimp=".98 .999 .001")
    collider(
        w,
        "box",
        (-3.375, -0.8, 1.69),
        (0.055, 1, 0.8),
        priority="1",
        name="window_pane",
    )
    collider(
        w,
        "box",
        (-3.273, -0.8, 1.69),
        (0.046, 0.985, 0.026),
        priority="1",
        name="meeting_rail",
    )
    collider(
        w,
        "box",
        (-3.285, -0.8, 1.69),
        (0.035, 0.025, 0.8),
        priority="1",
        name="window_mullion",
    )
    upholstery(w, tendons)
    # Rug pile, lamp, pots, cabinet fronts and arm caps.
    collider(
        w,
        "box",
        (-1.55, -0.24, 0.005),
        (0.95, 1.58, 0.005),
        name="rug_pile",
        friction="1.15 .013 .004",
        priority="1",
        solref=".006 1",
        solimp=".35 .995 .004",
    )
    for i, y in enumerate([-1.7, 1.2]):
        collider(w, "box", (-2.76, y, 0.745), (0.54, 0.115, 0.047), name=f"sofa_cap{i}")
    for x, y, z, r, h in [
        (-3.04, 1.58, 0.035, 0.222, 0.035),
        (-3.04, 1.58, 0.4, 0.02, 0.4),
        (-3.04, 1.58, 1.27, 0.215, 0.54),
    ]:
        collider(w, "cylinder", (x, y, z), (r, h))
    import planters

    planters.fixed(assets,w)
    sink(w, assets)
    backsplash.install(collider,w)
    bodies = {}

    def obj(name, p):
        b = SubElement(w, "body", name=name, pos=xyz(p))
        SubElement(b, "freejoint", name="free_" + name)
        bodies[name] = b
        return b

    zero = (0, 0, 0)
    import json

    from textiles import LIVE, PILLOW_ORIGINS, pillow

    owners = json.loads((LIVE / "owners.json").read_text())
    for k in range(3 + bench_pillow):
        small = k == 3
        label = f"pillow{k}"
        x, y, z = PILLOW_ORIGINS[k]
        index = None if small else owners.index(label)
        points, ids, _, faces, _ = pillow(label, small, index)
        shell = points - [x, y, z]
        if not small:
            z = 0.5515 - shell[:, 2].min()
            s = ((0.154, 0.227, 0.211), (0.177, 0.206, 0.211), (0.197, 0.22, 0.151))[k]
            # Sample shared cuts at their intersections with sewn edges.
            import numpy as np

            triangles = ids[faces]
            a, b = (
                shell[triangles.ravel()],
                shell[np.roll(triangles, -1, axis=1).ravel()],
            )
            cuts = [shell]
            for axis in range(3):
                mask = a[:, axis] * b[:, axis] < 0
                u, v = a[mask], b[mask]
                t = u[:, axis] / (u[:, axis] - v[:, axis])
                cuts.append(u + t[:, None] * (v - u))
            shell = np.unique(np.vstack(cuts).round(7), axis=0)
        b = obj(label, (x, y, z))
        # The floating frame carries inertia only. Contact and shear belong
        # to the eight compliant sections, each with three translation axes.
        SubElement(
            b,
            "inertial",
            pos="0 0 0",
            mass=".018" if small else ".12",
            diaginertia=".00005 .00006 .00008" if small else ".003 .003 .003",
        )
        half = (
            (0.035, 0.032, 0.0175)
            if small
            else (s[0] * 0.39, s[1] * 0.415, (s[2] - 0.007) * 0.5)
        )
        for index in range(8):
            name = f"stuff{k}_{index}"
            pos = [h if index & (1 << j) else -h for j, h in enumerate(half)]
            cell = SubElement(b, "body", name=name, pos=xyz(pos))
            for axis, vec in enumerate(("1 0 0", "0 1 0", "0 0 1")):
                joint = f"{name}_{axis}"
                SubElement(
                    cell,
                    "joint",
                    name=joint,
                    type="slide",
                    axis=vec,
                    range="-.012 .012" if small else "-.05 .05",
                    stiffness="280" if small or axis != 2 else "235",
                    damping="7.2",
                    solreflimit=".006 1",
                )
                for bit in (1, 2, 4):
                    if not index & bit:
                        continue
                    link = SubElement(
                        tendons,
                        "fixed",
                        springlength="0",
                        stiffness="75",
                        damping="16" if bit == (1 << axis) else ".65",
                    )
                    SubElement(link, "joint", joint=joint, coef="1")
                    SubElement(
                        link, "joint", joint=f"stuff{k}_{index - bit}_{axis}", coef="-1"
                    )
            # First-order volume strain in each octant. A compressed section
            # pushes outward on its other axes while still allowing air loss.
            volume = SubElement(
                tendons,
                "fixed",
                springlength="0",
                stiffness="102" if small else "160",
                damping="4.2",
            )
            for axis, distance in enumerate(pos):
                SubElement(
                    volume,
                    "joint",
                    joint=f"{name}_{axis}",
                    coef=str((0.022 if small else 0.085) / distance),
                )
            shape = {"mesh": pillow_hull(assets, name, pos, shell)}
            collider(
                cell,
                "mesh",
                zero,
                half,
                0.009 if small else 0.07,
                **shape,
                friction="1.2 .018 .004",
                condim="6",
                solref=".011 1",
                solimp=".78 .96 .012",
            )
    # Open basket. The weighted ball starts inside it.
    import wicker

    wicker.install(obj("basket", wicker.HOME), assets, xyz)
    b = obj("weight", (*wicker.HOME[:2], 0.168))
    collider(
        b,
        "sphere",
        zero,
        (BALL_RADIUS,),
        BALL_MASS,
        name="weight_surface",
        rgba=".55 .205 .081 1",
        group="2",
        condim="6",
        friction="1 .013 .004",
        solref=".014 1",
    )
    for k, a in enumerate(bindings.ANGLES):
        b = obj("book" + str(k), (1.065, -0.538, 0.756 + 0.031 * k))
        collider(
            b,
            "box",
            zero,
            (0.107, 0.142, 0.015),
            0.58 if k else 0.82,
            euler=xyz((0, 0, a)),
            friction=".51 .003 .0001",
        )
    for name, p, r in [
        ("cup", (0.827, -0.535, 0.789), 0.046),
        ("counter_cup", (0.885, 2.513, 1.0558), 0.044),
    ]:
        b = obj(name, p)
        ceramic_contact.install(b, assets, r)
    for i in range(5):
        b = obj(f"plate{i}", (0.91, 2.51, 0.947 + 0.014 * i))
        ceramic_contact.install(b, assets)
    import vases

    vases.install(assets, obj, collider, xyz)
    obj("succulent", planters.HOME)
    from fruit import install as fruit_bowl

    fruit_bowl(assets,obj,collider,xyz)
    from joinery import install

    bodies.update(install(w, collider, xyz))
    import appliances

    bodies.update(appliances.install(w, collider, xyz, assets))
    for name, centre, half, mass in bindings.cookbooks():
        collider(
            obj(name, centre),
            "box",
            zero,
            half,
            mass,
            friction=".54 .003 .0001",
            solref=".004 1",
            solimp=".98 .999 .0005",
        )
    tray.install(obj("tray",tray.CENTER),assets,collider,xyz)
    from faucet import PIVOT, TRAVEL
    lever = bodies["mixer"] = SubElement(w, "body", name="mixer", pos=xyz(PIVOT), gravcomp="1")
    SubElement(lever, "joint", name="mixer", type="hinge", axis="1 0 0",
               limited="true", range=f"0 {TRAVEL}", damping=".034", armature=".0003",
               frictionloss=".085", solimpfriction=".96 .96 .001", solreffriction=".006 1", solreflimit=".003 1")
    collider(lever, "capsule", (0,0,.056), (.0055,.0345), .059,
             group="2", rgba=".68 .43 .2 1", name="mixer_stem")
    collider(lever, "cylinder", (-.002,0,0), (.020,.012), .073,
             quat=".707107 0 .707107 0", group="2", rgba=".68 .43 .2 1", name="mixer_hub")
    import stools

    stools.install(obj, collider, xyz)
    import entry

    entry.install(w, bodies, tendons)
    return bodies

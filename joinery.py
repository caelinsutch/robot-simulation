"""Shared cabinet cut list, in world metres. Each part has a centre and half sizes."""

from xml.etree.ElementTree import SubElement

import numpy as np


def parts():
    stock = []
    mechanisms = {}

    def panel(owner, material, x, y, z, a, b, c):
        stock.append((owner, material, (x, y, z), (a, b, c)))

    wood, green, metal = "apt_oak", "apt_sage", "brass"
    panel("", green, 0.65, 2.61, 0.038, 2.455, 0.296, 0.038)
    panel("", wood, 0.65, 2.887, 0.475, 2.45, 0.012, 0.4)
    for i in range(9):
        # Stop the divider under the basin, leaving the drawer guides intact.
        top = 0.735 if i == 3 else 0.875
        panel(
            "",
            green,
            -1.5 + (i - 0.5) * 4.3 / 7,
            2.575,
            (top + 0.075) / 2,
            0.009,
            0.298,
            (top - 0.075) / 2,
        )
    for i, x in enumerate(np.linspace(-1.5, 2.8, 8)):
        for j, z in enumerate((0.205, 0.47, 0.735)):
            # Leave clearance for the recessed sink.
            if j == 2 and i in (2, 3):
                panel("", green, x, 2.247, z, 0.301, 0.019, 0.128)
                continue
            name = f"drawer{i}_{j}"
            mechanisms[name] = (x, 2.247, z)
            panel(name, green, x, 2.247, z, 0.301, 0.019, 0.128)
            panel(name, wood, x, 2.537, z - 0.105, 0.282, 0.27, 0.009)
            panel(name, wood, x, 2.798, z - 0.012, 0.264, 0.009, 0.084)
            panel(name, metal, x, 2.178, z + 0.044, 0.119, 0.009, 0.009)
            for sign in (-1, 1):
                panel(
                    name, wood, x + 0.273 * sign, 2.537, z - 0.012, 0.009, 0.27, 0.084
                )
                panel(
                    name, metal, x + 0.099 * sign, 2.205, z + 0.044, 0.008, 0.024, 0.008
                )
    for i, x in enumerate((-1.48, -0.92, -0.36, 0.20)):
        name = f"door{i}"
        side = 1 if i % 2 == 0 else -1
        mechanisms[name] = (x - side * 0.277, 2.551, 2.07)
        panel(name, wood, x, 2.551, 2.07, 0.277, 0.012, 0.444)
        panel(name, metal, x + side * 0.226, 2.496, 1.794, 0.008, 0.009, 0.095)
        for sign in (-1, 1):
            panel(
                name,
                metal,
                x + side * 0.226,
                2.52,
                1.794 + sign * 0.081,
                0.008,
                0.022,
                0.008,
            )
            panel("", wood, x + sign * 0.27, 2.742, 2.07, 0.009, 0.174, 0.445)
        for z in (1.635, 1.922, 2.207, 2.505):
            panel("", wood, x, 2.742, z, 0.261, 0.174, 0.009)
        panel("", wood, x, 2.914, 2.07, 0.261, 0.009, 0.445)
    return mechanisms, stock


def install(w, collider, xyz):
    mechanisms, stock = parts()
    bodies = {}
    for name, p in mechanisms.items():
        b = bodies[name] = SubElement(w, "body", name=name, pos=xyz(p))
        drawer = name.startswith("drawer")
        SubElement(
            b,
            "joint",
            name=name,
            type="slide" if drawer else "hinge",
            axis="0 -1 0"
            if drawer
            else ("0 0 -1" if int(name[-1]) % 2 == 0 else "0 0 1"),
            range="0 .445" if drawer else "0 1.54",
            damping="12" if drawer else "1.2",
            frictionloss="2.2" if drawer else ".26",
            solreflimit=".006 1",
        )
    for name, mat, p, s in stock:
        if name:
            origin = np.subtract(p, mechanisms[name])

            def solid(offset, size, axis=None, label=None, *, name=name, origin=origin):
                attrs = {"contype": "4", "conaffinity": "1"}
                if label:
                    attrs["name"] = name + "_" + label
                if axis is None:
                    kind = "box"
                    mass = np.prod(size) * 8 * 560
                else:
                    kind = "cylinder"
                    attrs["quat"] = ("1 0 1 0", "1 -1 0 0", "1 0 0 0")[axis]
                    # Effective density for hollow brass hardware.
                    mass = np.pi * size[0] ** 2 * 2 * size[1] * 3800
                collider(bodies[name], kind, origin + offset, size, mass, **attrs)

            if mat == "brass":
                axis = np.argmax(s)
                if axis == 1:
                    end = 0.030 if name.startswith("drawer") else 0.019
                    start = -s[1] + 0.005
                    solid(
                        (0, (start + end - 0.004) / 2, 0),
                        (0.0065, (end - 0.004 - start) / 2),
                        1,
                    )
                    solid((0, end - 0.002, 0), (0.0112, 0.002), 1)
                else:
                    solid((0, 0, 0), (0.00845, s[axis]), axis, "grip")
            elif mat == "apt_sage":
                # A 31 mm panel with a 7 mm raised frame. Approximate the
                # milled shoulder by its half-depth contour.
                solid((0, 0.0035, 0), (0.301, 0.0155, 0.128), label="field")
                for sign in (-1, 1):
                    solid((0, -0.0155, 0.112 * sign), (0.301, 0.0035, 0.016))
                    solid((0.285 * sign, -0.0155, 0), (0.016, 0.0035, 0.096))
            elif name.startswith("door"):
                solid((0, 0.0035, 0), (0.277, 0.0085, 0.444), label="field")
                for sign in (-1, 1):
                    solid((0, -0.0085, 0.407 * sign), (0.277, 0.0035, 0.037))
                    solid((0.240 * sign, -0.0085, 0), (0.037, 0.0035, 0.370))
            else:
                solid((0, 0, 0), s)
        else:
            collider(w, "box", p, s)
    return bodies


def pull(d, name, goal):
    """Apply a bounded pull along the hinge or slide, including closing preload."""
    slide = name.startswith("drawer")
    k, b, limit = (520, 91, 61) if slide else (36, 6, 8)
    joint = d.joint(name)
    if goal <= 0.001:
        goal = -0.008 if slide else -0.014
    joint.qfrc_applied[0] = np.clip(
        k * (goal - joint.qpos[0]) - b * joint.qvel[0], -limit, limit
    )


def check(e):
    """Open and shut every mechanism with a book resting inside a drawer."""
    e.reset(seed=3)
    hold = e.normalize(e.d.ctrl)
    names = parts()[0]
    book = e.d.joint("free_book1").qpos
    book[:3] = (0.957, 2.55, 0.66)
    for tick in range(160):
        for name in names:
            pull(
                e.d,
                name,
                (0.44 if name.startswith("drawer") else 1.52) if tick < 80 else 0,
            )
        e.step(hold)
        if tick == 79:
            for name in names:
                assert e.d.joint(name).qpos[0] > (
                    0.42 if name.startswith("drawer") else 1.46
                )
            assert abs(book[1] - 2.11) < 0.03
    assert abs(book[1] - 2.55) < 0.03 and abs(book[2] - 0.654) < 0.01
    assert all(abs(e.d.joint(name).qpos[0]) < 0.001 for name in names)
    assert not e.d.warning.number.any()
    e.reset(seed=3)

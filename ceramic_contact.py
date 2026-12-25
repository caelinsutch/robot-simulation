"""Convex contact sections for open stoneware, shared across the apartment."""

from xml.etree.ElementTree import SubElement

import numpy as np

from tableware import handle


def numbers(values):
    return " ".join(str(float(x)) for x in values)


# Preserve the original inertial properties as the dry ceramic baseline.
# Mass must not depend on the overlap or tessellation of collision pieces.
INERTIA = {
    "cup": (
        (0, -0.005450478589420655, -0.0059440806045340045),
        (0.9600358320782948, 0.27987711790308306, 0, 0),
        (0.0006180272051318221, 0.0004916981428706851, 0.00046331741426113715),
    ),
    "counter_cup": (
        (0, -0.005213501259445843, -0.005685642317380352),
        (0.9615230145625965, 0.274724393650176, 0, 0),
        (0.0005661802179277918, 0.00045042120663062494, 0.0004241864032971668),
    ),
    "plate": ((0, 0, 0), (1, 0, 0, 0), (0.0006428958, 0.0006428958, 0.001275)),
}


def install(body, assets, radius=None):
    label = body.get("name")
    kind = "plate" if radius is None else label
    if kind.startswith("stored_mug"):
        kind = "counter_cup"
    pos, quat, inertia = INERTIA[kind]
    SubElement(
        body,
        "inertial",
        mass=".34" if radius is None else ".397",
        pos=numbers(pos),
        quat=numbers(quat),
        diaginertia=numbers(inertia),
    )
    contact = {
        "group": "3",
        "rgba": "0 0 0 0",
        "mass": "0",
        "solref": ".003 1",
        "priority": "1",
        "solimp": ".99 .999 .0003",
        "friction": ".47 .003 .0001",
    }
    if radius is None:
        contact["friction"] = ".44 .003 .0001"

    def hull(part, points, count=1):
        key = f"ware_{kind}_{part}"
        if assets.find(f"mesh[@name='{key}']") is None:
            SubElement(assets, "mesh", name=key, vertex=numbers(points.ravel()))
        for i in range(count):
            a = np.pi * i / count
            SubElement(
                body,
                "geom",
                type="mesh",
                mesh=key,
                name=f"{label}_{part}_{i}",
                quat=numbers((np.cos(a), 0, 0, np.sin(a))),
                **contact,
            )

    def turn(part, outline, count, steps):
        # Convexify only a local arc. A single hull across a whole ring
        # would seal the opening. Repeat the same mesh around the axis.
        t = np.linspace(-np.pi / count, np.pi / count, steps + 1, endpoint=count != 1)
        scale = 0.001 if radius is None else radius
        r, z = np.array(outline).T[:, :, None] * scale
        hull(
            part,
            np.stack(np.broadcast_arrays(r * np.cos(t), r * np.sin(t), z), axis=-1),
            count,
        )

    if radius is None:
        turn("well", [(70, -2.4), (75, -1.8), (75, 6.9)], 1, 31)
        turn("foot", [(48, -2), (50.3, -6.9), (53.3, -6.9), (56, -2)], 8, 4)
        turn(
            "rim",
            [
                (73, -2),
                (84, 0.2),
                (99, 8),
                (110, 12.45),
                (112, 14.25),
                (111, 16.35),
                (109.8, 16.55),
                (91, 10.55),
                (74, 6.9),
            ],
            24,
            2,
        )
        return

    turn(
        "base",
        [
            (0.70, -0.979),
            (0.895, -0.976),
            (0.934, -0.932),
            (0.953, -0.795),
            (0.87, -0.795),
        ],
        1,
        31,
    )
    turn("foot", [(0.676, -0.97), (0.74, -1.04), (0.802, -1.04), (0.835, -0.97)], 6, 5)
    turn(
        "wall",
        [
            (0.87, -0.795),
            (0.948, -0.88),
            (0.953, -0.79),
            (0.991, 0.46),
            (1, 0.992),
            (0.983, 1.043),
            (0.94, 1.055),
            (0.91, 1.035),
        ],
        16,
        2,
    )
    # Sweep the same flared loop used in the camera mesh. Short hulls
    # preserve the aperture even at the upper and lower thumb rests.
    loop = handle(radius)
    for i in range(11):
        hull(f"handle{i}", loop[5 * i : 5 * i + 6 : 5, ::3])

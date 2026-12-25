"""Pressed steel teaspoon. Dimensions in mm measured along the centre line."""

from xml.etree.ElementTree import SubElement

import numpy as np

from planters import nums

# Station, half width, centre height, bowl rise at edge, half gauge.
PROFILE = np.array(
    [
        (-70, 0.12, 7.7, 0, 0.10),
        (-69, 4.3, 6.95, 0.8, 0.55),
        (-66, 8.4, 5, 2.75, 0.64),
        (-60, 12.3, 2.8, 5, 0.67),
        (-53, 14.7, 1.25, 6.6, 0.68),
        (-46, 14.9, 0.7, 7.2, 0.69),
        (-39, 13.5, 1.4, 6.7, 0.70),
        (-32, 10.3, 3.45, 4.9, 0.74),
        (-25, 5.2, 7.3, 1.5, 0.9),
        (-21, 3.8, 9, 0.35, 1.1),
        (-15, 3.4, 9.8, 0.1, 1.25),
        (0, 3.8, 9.1, 0, 1.3),
        (36, 5.55, 4.85, 0, 1.28),
        (56, 7.2, 1.93, 0, 1.19),
        (63, 7.55, 1.21, 0, 1.19),
        (67, 6.7, 1.23, 0, 1.14),
        (70, 4.3, 1.32, 0, 1.02),
        (71.5, 2, 1.4, 0, 0.82),
        (71.9, 0.13, 1.48, 0, 0.13),
    ]
)


def shell():
    x = PROFILE[:, 0]
    slopes = np.gradient(PROFILE, x, axis=0)
    t = np.linspace(0, 1, 6, endpoint=False)[:, None]
    rows = []
    for i, h in enumerate(np.diff(x)):
        rows.extend(
            PROFILE[i] * (1 - 3 * t * t + 2 * t**3)
            + PROFILE[i + 1] * (3 * t * t - 2 * t**3)
            + h * t * (1 - t) * ((1 - t) * slopes[i] - t * slopes[i + 1])
        )
    s, w, b, r, g = np.vstack([rows, PROFILE[-1]]).T[:, :, None]
    theta = np.arange(64) * np.pi / 32
    y = np.cos(theta)
    z = np.sin(theta)
    v = (
        np.stack(
            np.broadcast_arrays(
                s, w * y, b + r * y * y + g * z / np.sqrt(0.15 + 0.85 * z * z)
            ),
            axis=-1,
        )
        * 0.001
    )
    n = v.shape[0] * 64
    ids = np.arange(n).reshape(-1, 64)
    i = ids[:-1].ravel()
    j = np.roll(ids, -1, axis=1)[:-1].ravel()
    faces = np.vstack(
        [
            np.c_[i, j, i + 64],
            np.c_[j, j + 64, i + 64],
            np.c_[np.zeros(62, int), np.arange(2, 64), np.arange(1, 63)],
            np.c_[np.full(62, n - 64), np.arange(n - 63, n - 1), np.arange(n - 62, n)],
        ]
    )
    return v, faces


def install(assets, w, props):
    b = props["teaspoon"] = SubElement(w, "body", name="teaspoon", pos=".91 2.51 1.012")
    SubElement(b, "freejoint", name="free_teaspoon")
    v, f = shell()
    SubElement(
        assets,
        "mesh",
        name="teaspoon",
        vertex=nums(v.round(7)),
        face=nums(f),
        texcoord=nums(v[:, :, :2].round(7)),
        smoothnormal="true",
        inertia="convex",
    )
    SubElement(
        b,
        "geom",
        name="teaspoon",
        type="mesh",
        mesh="teaspoon",
        group="1",
        mass="0",
        contype="0",
        conaffinity="0",
        rgba=".42 .43 .46 1",
    )
    # Divide the bowl into longitudinal strips to keep the concavity open.
    for k, (lo, hi, mass) in enumerate(
        [(0, 3, 3), (3, 6, 6), (6, 9, 4), (9, 12, 9), (12, 14, 6), (14, 18, 3)]
    ):
        parts = 4 if k < 3 else 1
        for j in range(parts):
            a = np.arange(32 * j // parts, 32 * (j + 1) // parts + 1)
            points = v[6 * lo : 6 * hi + 1 : 2, np.unique(np.r_[a, -a % 64])]
            name = f"steel_{k}_{j}"
            SubElement(
                assets,
                "mesh",
                name=name,
                vertex=nums(points.round(7)),
                inertia="convex",
                maxhullvert="48",
            )
            SubElement(
                b,
                "geom",
                name=name,
                type="mesh",
                mesh=name,
                group="3",
                mass=str(0.001 * mass / parts),
                rgba="0 0 0 0",
                friction=".33 .001 .0001",
                solref=".004 1",
            )


def place(d, level, seed):
    rng = np.random.default_rng([seed, 908])
    if level == "busy" and seed % 2 == 0:
        x, y, z = d.joint("free_plate3").qpos[:3] + [
            *rng.uniform(-0.007, 0.007, 2),
            0.009,
        ]
        angle = rng.uniform(-2.55, -0.34)
    else:
        x, y, z = rng.uniform(0.819, 0.839), rng.uniform(-0.61, -0.553), 0.741
        angle = rng.uniform(-1.82, -1.31)
    d.joint("free_teaspoon").qpos[:] = (
        x,
        y,
        z,
        np.cos(angle / 2),
        0,
        0,
        np.sin(angle / 2),
    )

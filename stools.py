"""Two free kitchen stools. The seat centre is the rigid body's origin."""

import numpy as np

from tableware import grid, unit

HEIGHT = 0.439
SIGNS = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
FEET = np.c_[SIGNS * 0.137, np.full(4, -HEIGHT + 0.012)]
SHOULDERS = np.c_[SIGNS * 0.087, np.full(4, -0.012)]


def layout(level, seed):
    rng = np.random.default_rng([seed, 7853])
    out = rng.integers(2)
    for i in range(2):
        scale = {"busy": 1.0, "slight": 0.45, "tidy": 0.0}[level]
        x = 1.15 + scale * rng.uniform(*((0.34, 0.61) if i == out else (-0.08, 0.14)))
        y = (2 * i - 1) * 0.335 + scale * rng.uniform(-0.072, 0.072)
        angle = scale * rng.uniform(-0.63, 0.63)
        yield [x, y, HEIGHT, np.cos(angle / 2), 0, 0, np.sin(angle / 2)]


def rails():
    for i in range(4):
        a = [i, (i + 1) % 4]
        # Opposite rails share a height. Adjacent tenons pass above one another.
        f = 0.33 + 0.085 * (i % 2)
        yield FEET[a] + f * (SHOULDERS[a] - FEET[a])


def install(obj, collider, xyz):
    for index, q in enumerate(layout("tidy", 0)):
        name = f"stool{index}"
        body = obj(name, q[:3])

        def part(kind, size, mass, body=body, **kw):
            return collider(
                body,
                kind,
                kw.pop("pos", (0, 0, 0)),
                size,
                mass,
                rgba=kw.pop("rgba", ".12 .162 .137 1"),
                group="2",
                **kw,
            )

        part(
            "cylinder", (0.171, 0.016), 1.88, name=name + "_seat", rgba=".47 .29 .16 1"
        )
        for j, (a, b) in enumerate(zip(FEET, SHOULDERS, strict=True)):
            part(
                "sphere",
                (0.012,),
                0.016,
                pos=a,
                name=f"{name}_foot{j}",
                priority="1",
                friction=".34 .002 .0002",
            )
            for u, v, r, m in [
                (0.012, 0.49, 0.014, 0.092),
                (0.49, 0.965, 0.019, 0.151),
            ]:
                part(
                    "capsule",
                    (r,),
                    m,
                    fromto=xyz(np.r_[a + (b - a) * u, a + (b - a) * v]),
                )
        for pair in rails():
            part("capsule", (0.011,), 0.06, fromto=xyz(pair.ravel()))


def mesh(index):
    parts = []

    def turn(a, b, profile, tag, n=32):
        axis = unit(b - a)
        x = unit(np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.8 else [0, 1, 0]))
        y = np.cross(axis, x)
        t = np.arange(n) * 2 * np.pi / n
        r, z = np.array(profile).T[:, :, None, None] * 0.001
        p = a + axis * z + r * (x * np.cos(t[:, None]) + y * np.sin(t[:, None]))
        # Register the scan to the timber rather than the world. The UV
        # integer selects the finish and the fraction locates the grain.
        uv = p[:, :, :2] * 1.38 + [0.38 + 0.21 * index, 0.47]
        if tag:
            uv[:, :, 0] = tag + 0.5 + 1.2 * ((p - a) @ x)
            uv[:, :, 1] = 0.21 + 1.3 * z[:, :, 0]
        v, f = grid(p, uv, True)
        # grid() assumes vertical poles. The rails and legs have local axes.
        v[0, 3:6] = -axis
        v[-1, 3:6] = axis
        parts.append((v, f))

    turn(
        np.zeros(3),
        np.array([0, 0, 1]),
        [
            (0, -16),
            (144, -16),
            (155, -15.7),
            (162, -14),
            (168, -10),
            (170.8, -6),
            (171.7, -3),
            (172, 1),
            (171.8, 8),
            (171, 12),
            (169, 15),
            (165, 17.4),
            (160, 18),
            (154, 18),
            (150, 17.6),
            (146, 17),
            (134, 15),
            (113, 12.6),
            (86, 10.5),
            (55, 9),
            (26, 8.4),
            (0, 8.2),
        ],
        0,
        128,
    )
    for a, b in zip(FEET, SHOULDERS, strict=True):
        length = np.linalg.norm(b - a) * 1000
        turn(
            a,
            b,
            [
                (0, -10),
                (11, -10),
                (12, -8),
                (12, 9),
                (12.6, 11),
                (12.6, 27),
                (12, 28),
                (13, 64),
                (14, 106),
                (15, 123),
                (15, 178),
                (15.8, 187),
                (16, 190),
                (15, 193),
                (14, 195),
                (16, 199),
                (17, 205),
                (18, 223),
                (19, 259),
                (19, 280),
                (18, 309),
                (16, 340),
                (16, 349),
                (17, 352),
                (19, 354),
                (19, 357),
                (17, 360),
                (18, 364),
                (22, 374),
                (23, 388),
                (22, length),
                (0, length),
            ],
            1,
        )
        # Rounded felt glide makes contact at the bottom of the sphere.
        p = a.copy()
        p[2] -= 0.012
        turn(p, p + [0, 0, 1], [(0, 0), (8, 0), (11, 1), (11, 5), (0, 5)], 3, 24)
    for a, b in rails():
        d = np.linalg.norm(b - a) * 1000
        turn(
            a,
            b,
            [
                (0, 0),
                (11, 0),
                (11, 17),
                (10, 23),
                (9.4, 31),
                (10, d * 0.34),
                (10, d * 0.66),
                (9.4, d - 31),
                (10, d - 23),
                (11, d - 17),
                (11, d),
                (0, d),
            ],
            2,
            24,
        )
    vertices, faces = zip(*parts, strict=True)
    offsets = np.cumsum([0] + [len(v) for v in vertices[:-1]])
    return np.vstack(vertices), np.vstack(
        [f + i for f, i in zip(faces, offsets, strict=True)]
    )

"""Repeatable household arrangements in metres, independent of the task RNG."""

import numpy as np

LEVELS = ("tidy", "slight", "busy")


def arrange(env, level, seed):
    if level not in LEVELS or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Choose tidy, slight or busy and a nonnegative layout seed")
    env.note_layout = None if level == "tidy" else int(seed)
    env.note_flex = None
    if env.note_layout is not None:
        from paper_flex import Flex

        env.note_flex = Flex(env.note_layout)
    env.marks = np.zeros((4, 4), "f")
    env.crumbs = np.empty((0, 8), "f")
    if env.fabrics and env.fabrics.items["napkin"].enabled:
        env.fabrics.items["napkin"].press(level, 0 if level == "tidy" else seed)
    if env.fabrics:
        import cupboard
        import receipt
        import stools
        from fruit import arrange_bowl, lay

        for name, pose in cupboard.layout(level, seed):
            env.d.joint("free_" + name).qpos[:] = pose
        for i, pose in enumerate(stools.layout(level, seed)):
            env.d.joint(f"free_stool{i}").qpos[:] = pose

        arrange_bowl(env.d, level, 0 if level == "tidy" else seed)
    if level == "tidy":
        if env.fabrics:
            from pantry import set_spoon

            receipt.arrange(env, level, seed)
            set_spoon(env.d, level, seed)
            # A filled mug belongs beside the nested plates, on a level support.
            env.d.joint("free_counter_cup").qpos[:3] = (1.116, 2.513, 0.986)
        return
    if not env.fabrics:
        raise ValueError("Household layouts require the detailed apartment")
    rng = np.random.default_rng(seed)
    u = rng.uniform
    busy = level == "busy"
    d = env.d
    import wicker

    wicker.arrange(d, level, seed)

    def place(name, x, y, z, yaw=0):
        q = d.joint("free_" + name).qpos
        q[:] = x, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)

    # A separate stream keeps food, books and textiles reproducible.
    offset = np.random.default_rng([seed, 451]).uniform
    spread = 1.0 if busy else 0.42
    place(
        "tray",
        0.72 + offset(-0.011, 0.016) * spread,
        0.08 + offset(-0.012, 0.009) * spread,
        0.75,
        offset(-0.087, 0.087) * spread,
    )

    # Keep the cooktop and faucet clear. The last plate fits beside the drain.
    x, y = u(0.755, 0.936), u(2.42, 2.73)
    sink = busy or rng.random() < 0.45
    count = 2 if busy else 4 if sink else 3
    for k in range(count):
        place(
            f"plate{k}", x + u(-0.003, 0.003), y + u(-0.003, 0.003), 0.947 + 0.014 * k
        )
    if sink:
        place("plate4", u(0.396, 0.407), u(2.50, 2.56), 0.768)
    x2, y2 = u(1.29, 1.40), u(2.39, 2.54)
    x2 = max(x2, x + 0.420)
    previous = np.zeros(2)
    for k in range(count, 5 - int(sink)):
        # Keep each foot on the well below it. Larger offsets drive the
        # rising rims together before gravity can settle the stack.
        offset = u(-0.008, 0.008, 2)
        delta = offset - previous
        previous += delta * min(1.0, 0.010 / max(1e-9, np.linalg.norm(delta)))
        place(
            f"plate{k}",
            x2 + previous[0],
            y2 + previous[1],
            0.947 + 0.014 * (k - count),
        )
    cx, cy = u(1.15, 1.19), u(2.759, 2.79)
    if sink and not busy:
        cx, cy = u(1.2, 1.42), u(2.36, 2.67)
        cx = max(cx, x + 0.38)
    place("counter_cup", cx, cy, 0.986, u(-3, 3))
    # Reserve the gap between the stacks. Keep a handle's reach clear even
    # when the kitchen cup moves down from the backsplash.
    right = x2 - 0.128 if count < 5 - int(sink) else cx - 0.085
    env.fabrics.items["towel"].drape(seed, busy, x + 0.119, right)
    if busy or rng.random() < 0.5:
        d.joint(f"drawer{rng.integers(4, 6)}_{rng.integers(1, 3)}").qpos[0] = u(
            0.028, 0.155 if busy else 0.082
        )

    # Keep these footprints outside the arm base and cloth transfer corridor.
    bx, by = u(1.026, 1.076), u(-0.568, -0.55)
    place("book0", bx, by, 0.756, u(-0.14, 0.055))
    a = 0.23 if busy else 0.105
    place("book1", bx + u(-0.028, 0.016), by + u(-0.022, 0.02), 0.787, u(-a, a))
    tx, ty = u(0.69, 0.726), u(-0.64, -0.551)
    place("cup", tx, ty, 0.789, u(-2.8, 2.8))
    env.crumbs = crumbs(seed, busy, (tx, ty), (x, y))
    place("succulent", u(1.016, 1.135), u(0.469, 0.623), 0.793, u(-3, 3))

    peel = np.random.default_rng([seed, 218])

    def fruit(name, x, y, z, yaw):
        lay(d, name, x, y, z, yaw, peel.uniform(-np.pi, np.pi))

    fruit("lemon.002", u(1.044, 1.182), u(0.284, 0.344), 0.740, u(-3, 3))
    if busy:
        fruit(
            "lemon.001",
            u(0.71, 0.93),
            u(2.32, 2.35) if y > 2.53 else u(2.74, 2.78),
            0.940,
            u(-3, 3),
        )

    # Water marks stay where cups were previously set down, even after a drag.
    for row, (mx, my) in enumerate(
        (
            (tx - u(0.051, 0.076), ty + u(0.076, 0.118)),
            (u(0.936, 1.04), u(0.04, 0.14)),
            (u(0.72, 0.92), 2.327 if y > 2.52 else 2.765),
            (u(1.06, 1.12), u(2.35, 2.43)),
        )
    ):
        env.marks[row] = (
            mx,
            my,
            u(0.032, 0.044),
            u(0.62, 0.91) if busy or row % 2 == 0 else 0.25,
        )
    # In some layouts the second book was left at the opposite end.
    # Keep the sequence for dishes and wear independent of this variation.
    if rng.random() < (0.82 if busy else 0.28):
        place("book1", u(1.078, 1.105), u(0.553, 0.585), 0.756, u(-0.18, 0.38))
        place("succulent", u(0.92, 0.95), u(0.29, 0.316), 0.793, u(-3, 3))
        fruit("lemon.002", u(1.11, 1.192), u(0.272, 0.303), 0.740, u(-3, 3))
    receipt.arrange(env, level, seed)
    # Stock the open bins only after drawing the table layout, so its seed
    # and the napkin creases are unchanged by appliance options.
    from appliances import CANS, X

    stock = np.random.default_rng([seed, 703])
    for i, (sx, sy, sz) in enumerate(CANS):
        if i == 2 or (i == 4 and busy):
            side = -1 if i == 2 else 1
            sx = X + side * 0.187 + stock.uniform(-0.052, 0.052)
            sy = 2.268
            sz = (1.21 if i == 2 else 0.824) + 0.068
        else:
            sy += stock.uniform(-0.013, 0.062)
        place(f"seltzer{i}", sx, sy, sz, stock.uniform(-0.52, 0.52))
    from flatware import place as place_teaspoon
    from pantry import layout, set_spoon

    place_teaspoon(d, level, seed)

    for pose in layout(seed, busy):
        place(*pose)
    set_spoon(d, level, seed)
    from bindings import cookbooks

    shelf = np.random.default_rng([seed, 1287])
    chosen = shelf.integers(8)
    for i, (name, (x, y, z), _, _) in enumerate(cookbooks()):
        shift = shelf.uniform(-0.012, 0.013)
        if i == chosen:
            shift -= shelf.uniform(0.075, 0.19) if busy else shelf.uniform(0.02, 0.06)
        place(name, x, y + shift, z, shelf.uniform(-0.012, 0.012))


def porcelain(index):
    """Turn a porcelain dish with a foot, shallow well and rounded lip."""
    profile = (
        np.array(
            [
                (0, -3),
                (44, -3),
                (48, -4),
                (49, -6),
                (50, -6.9),
                (54, -6.9),
                (55, -6),
                (56, -3),
                (72, -2),
                (80, -1),
                (88, 1),
                (98, 5),
                (108, 10),
                (111, 12),
                (112, 13.5),
                (112, 15),
                (111, 16),
                (109, 16),
                (100, 13),
                (90, 10),
                (81, 8),
                (74, 7),
                (64, 6.9),
                (0, 6.9),
            ]
        )
        * 0.001
    )
    t = np.arange(96) * 2 * np.pi / 96
    points = np.array(
        [np.c_[r * np.cos(t), r * np.sin(t), np.full(96, z)] for r, z in profile]
    ).reshape(-1, 3)
    points += [0.91, 2.51, 0.947 + 0.014 * index]
    i = np.arange(96 * (len(profile) - 1)).reshape(-1, 96)
    j = np.roll(i, -1, axis=1)
    tri = np.stack((i, j, j + 96, i, j + 96, i + 96), axis=-1).reshape(-1, 3)
    tri = tri[(tri[:, 0] >= 96) & (tri[:, 1] < len(points) - 96)]
    p = points[tri.ravel()]
    return np.c_[p, p[:, :2]].astype("f")


def crumbs(seed, busy, cup, plate):
    """Tiny crust fragments baked in world space. One deformed bipyramid per flake."""
    rng = np.random.default_rng([seed, 1159])
    n = 25 if busy else 8
    pieces = []
    for (x, y), z, offset in (
        (cup, 0.740, (0.108, 0.04)),
        (plate, 0.940, (0.162, -0.021)),
    ):
        # Several larger flakes with satellites where a crust broke apart.
        centres = (
            np.array([x, y])
            + offset
            + rng.uniform([-0.021, -0.052], [0.021, 0.052], (3, 2))
        )
        xy = centres[rng.integers(3, size=n)] + np.clip(
            rng.normal(0, 0.014, (n, 2)), -0.024, 0.024
        )
        scale = 0.00047 + 0.00245 * rng.random(n) ** 2
        a = (
            rng.uniform(0, 6.28, (n, 1))
            + np.arange(5) * np.pi * 0.4
            + rng.uniform(-0.28, 0.28, (n, 5))
        )
        radius = scale[:, None] * rng.uniform(0.62, 1.1, (n, 5))
        ring = np.stack(
            [
                radius * np.cos(a),
                radius * np.sin(a),
                scale[:, None] * rng.uniform(0.13, 0.44, (n, 5)),
            ],
            axis=2,
        )
        tip = np.zeros((n, 1, 3))
        tip[:, 0, 2] = scale * rng.uniform(0.48, 1.05, n)
        v = np.concatenate([ring, tip, tip * 0], axis=1)
        v[:, :, :2] += xy[:, None, :]
        v[:, :, 2] += z
        faces = [[j, (j + 1) % 5, 5] for j in range(5)] + [
            [(j + 1) % 5, j, 6] for j in range(5)
        ]
        f = v[:, faces].reshape(-1, 3, 3)
        normals = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        tint = np.repeat(rng.random(n), 10)
        pieces.append(
            np.c_[
                f.reshape(-1, 3),
                np.repeat(np.c_[normals, tint, np.zeros_like(tint)], 3, axis=0),
            ]
        )
    return np.concatenate(pieces).astype("f")


class Household:
    """Free interaction with the room, without a manipulation goal or timeout."""

    held = 0

    def score(self, env):
        return 0.0, False, False, {"success": False, "household": True}


def tea_break(env, level, layout):
    """Stage existing free bodies in the basket and on the tray in local coordinates."""
    import wicker
    from fruit import lay

    d = env.d
    rng = np.random.default_rng([0 if level == "tidy" else layout, 8251])
    spread = {"tidy": 0.0, "slight": 0.53, "busy": 1.0}[level]

    def jitter(amount):
        return rng.uniform(-amount, amount) * spread

    def turn(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s], [s, c]])

    def yaw(q):
        return 2 * np.arctan2(q[6], q[3])

    def pose(joint, xy, z, angle):
        d.joint(joint).qpos[:] = [
            *xy,
            z,
            np.cos(angle / 2),
            0.0,
            0.0,
            np.sin(angle / 2),
        ]

    basket = d.joint("free_basket").qpos
    a = yaw(basket) + wicker.YAW
    ball = turn(-a) @ (d.joint("free_weight").qpos[:2] - basket[:2])
    end = -1 if ball[0] > 0 else 1
    xy = basket[:2] + turn(a) @ [end * (0.203 + jitter(0.035)), jitter(0.126)]
    pose("object_pose", xy, basket[2] + wicker.BED + 0.0255, a + jitter(1.4))

    tray = d.joint("free_tray").qpos
    a = yaw(tray)
    # Rotate the whole setting by a quarter turn, keeping the handle inboard.
    if spread:
        a += rng.integers(4) * np.pi / 2
    top = tray[2] + 0.01

    def at(x, y):
        return tray[:2] + turn(a) @ [x, y]

    pose(
        "free_counter_cup",
        at(-0.035 + jitter(0.011), 0.034 + jitter(0.013)),
        top + 0.046,
        a + jitter(0.54),
    )
    pose(
        "free_teaspoon",
        at(0.078 + jitter(0.014), jitter(0.022)),
        top + 0.001,
        a - np.pi / 2 + jitter(0.21),
    )
    if level == "busy" or (level == "slight" and rng.random() < 0.4):
        # Keep the handle clear of the fruit at the opposite end of the tray.
        angle = a + np.pi / 2 + jitter(0.21)
        d.joint("free_counter_cup").qpos[3:] = [
            np.cos(angle / 2),
            0,
            0,
            np.sin(angle / 2),
        ]
        lay(
            d,
            "lemon.002",
            *at(-0.046 + jitter(0.008), -0.064 + jitter(0.006)),
            top,
            a + jitter(0.34),
            jitter(np.pi),
        )

    piece = env.fabrics.items["napkin"]
    center = piece.p[:, :2].mean(0)
    piece.turn_corner(level, layout)
    piece.p[:, :2] = (piece.p[:, :2] - center) @ turn(jitter(0.31)).T + [
        0.721 + jitter(0.016),
        -0.278 + jitter(0.02),
    ]
    piece.prev[:] = piece.p

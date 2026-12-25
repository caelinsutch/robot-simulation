"""Counter and shelf staging, removable cedar lids and open pottery."""

from xml.etree.ElementTree import SubElement

import numpy as np

from appliances import JARS

SHELF = 1.8
WORKTOP = 0.94


def layout(seed, busy):
    rng = np.random.default_rng([seed, 1569])
    u = rng.uniform
    order = list(range(len(JARS)))
    # Put either a small seasoning pot or a larger crock in the prep area.
    active = int(rng.choice((1, 2, 3, 4, 7))) if busy or rng.random() < 0.52 else None
    if active is not None:
        order.remove(active)
    if busy:
        rng.shuffle(order)
    else:
        i = int(rng.integers(len(order) - 1))
        order[i], order[i + 1] = order[i + 1], order[i]
    # Allocate the free length to spaces between clusters, then stagger depth.
    spare = 2.265 - sum(2 * JARS[i][2] for i in order) - 0.016 * (len(order) - 1)
    weights = np.full(len(order) + 1, 0.75)
    weights[[2, -3]] = 3
    gaps = rng.dirichlet(weights) * spare
    x = 0.56
    poses = {}
    for j, i in enumerate(order):
        r = JARS[i][2]
        x += r + gaps[j]
        y = u(2.593 + r, 2.881 - r)
        poses[i] = (x, y, SHELF, u(-2.8, 2.8))
        x += r + 0.016
    if active is not None:
        # The right stack can approach x=1.52. Keep a finger width both
        # sides even with the largest jar or a loose lid near the cooktop.
        x = u(1.616, 1.64)
        y = u(2.56 if busy else 2.70, 2.761)
        poses[active] = (x, y, WORKTOP, u(-2, 2))
    for i, (_, _, r, h, _) in enumerate(JARS):
        x, y, z, yaw = poses[i]
        yield f"pottery{i}", x, y, z + 0.001 + h / 2, yaw
        if i == active and busy:
            yield (
                f"jar_lid{i}",
                u(1.616, 1.64),
                u(2.321, 2.373),
                WORKTOP + 0.008,
                u(-3, 3),
            )
        else:
            yield f"jar_lid{i}", x, y, z + h + 0.0014, u(-3, 3)


def install(w, assets, bodies, collider, xyz):
    for i, (x, y, r, h, _) in enumerate(JARS):

        def free(name, z, x=x, y=y):
            b = bodies[name] = SubElement(w, "body", name=name, pos=xyz((x, y, z)))
            SubElement(b, "freejoint", name="free_" + name)
            return b

        jar = free(f"pottery{i}", SHELF + 0.001 + h / 2)
        mass = r * h * 33
        collider(
            jar,
            "cylinder",
            (0, 0, 0.007 - h / 2),
            (0.78 * r, 0.007),
            mass * 0.28,
            condim="6",
            friction=".65 .003 .0003",
            solref=".005 1",
        )
        # Repeated convex sectors form an annular rim and leave the mouth open.
        count = 16
        a = np.pi / count
        key = f"ware_jar{i}"
        points = [
            (rad * r * np.cos(a), sign * rad * r * np.sin(a), z - h / 2)
            for z, inside, outside in (
                (0.011, 0.72, 0.88),
                (0.68 * h, 0.85, 1.0),
                (h, 0.816, 0.9),
            )
            for rad in (inside, outside)
            for sign in (-1, 1)
        ]
        SubElement(assets, "mesh", name=key, vertex=xyz(np.ravel(points)))
        for k in range(count):
            angle = k * a
            collider(
                jar,
                "mesh",
                (0, 0, 0),
                (),
                mass * 0.72 / count,
                mesh=key,
                quat=xyz((np.cos(angle), 0, 0, np.sin(angle))),
                solref=".005 1",
                friction=".58 .002 .0003",
            ).attrib.pop("size")
        lid = free(f"jar_lid{i}", SHELF + 0.0014 + h)
        # The inset register sits inside the mouth. No constraint or weld.
        collider(
            lid,
            "cylinder",
            (0, 0, 0.007),
            (r, 0.007),
            0.068,
            friction=".55 .002 .0003",
            solref=".005 1",
        )
        collider(
            lid,
            "cylinder",
            (0, 0, -0.0035),
            (0.753 * r, 0.0035),
            0.010,
            condim="6",
            friction=".56 .002 .0003",
        )
        collider(lid, "cylinder", (0, 0, 0.021), (0.014, 0.007), 0.012)

    b = bodies["spoon"] = SubElement(w, "body", name="spoon", pos=xyz(SPOON))
    SubElement(b, "freejoint", name="free_spoon")
    collider(
        b,
        "ellipsoid",
        (0, 0.004, 0),
        (0.024, 0.0075, 0.036),
        0.018,
        friction=".59 .002 .0003",
        condim="6",
    )
    collider(
        b,
        "capsule",
        (0, -0.001, 0.129),
        (0.0065, 0.097),
        0.022,
        friction=".59 .002 .0003",
        condim="6",
    )
    collider(b, "ellipsoid", (0, -0.002, 0.216), (0.0098, 0.0058, 0.017), 0.003)


SPOON = (1.62, 2.36, 0.98)


def spoon_mesh():
    """Sections along the utensil's long axis in millimetres. Hollow the face
    by curving both skins at the bowl, fading to an oval at the handle."""
    from tableware import grid

    stations = np.array(
        [
            (-36, 0, 0),
            (-35, 6, 1.3),
            (-32, 12, 1.8),
            (-26, 18, 2.1),
            (-18, 22, 2.2),
            (-8, 24, 2.35),
            (0, 24.2, 2.45),
            (12, 22.7, 2.45),
            (24, 18, 2.4),
            (34, 12, 3),
            (42, 8, 4),
            (54, 6.7, 5.2),
            (77, 6.6, 5.3),
            (148, 8, 5.7),
            (209, 10, 5.9),
            (222, 9.7, 5.6),
            (227, 8.6, 4.8),
            (230, 6.7, 3.9),
            (232, 4, 2.6),
            (233, 0, 0),
        ]
    )
    z, width, thick = stations.T[:, :, None]
    t = np.arange(56) * np.pi / 28
    x = width * np.cos(t)
    y = thick * np.sin(t) + 10.7 * (x / 24.2) ** 2 * (-1) * np.clip((47 - z) / 15, 0, 1)
    y += np.interp(
        z.ravel(),
        [-36, -8, 0, 12, 24, 42, 77, 209, 233],
        [-2, 8.6, 9, 8, 4, 0, -1, -2, -2],
    )[:, None]
    p = np.stack(np.broadcast_arrays(x, y, z), axis=2) * 0.001
    v, f = grid(p, p[:, :, [0, 2]], True)
    return v[f, :3].reshape(-1, 3) + SPOON


def set_spoon(d, level, seed):
    q = d.joint("free_spoon").qpos
    rng = np.random.default_rng([seed, 317])
    if level == "slight" and np.random.default_rng([seed, 611]).random() < 0.4:
        # Park the handle inside the small open vase, bowl uppermost.
        # Start just clear of the inner floor and let gravity seat it.
        x, y, _ = d.joint("free_ceramic_vase_02.001").qpos[:3]
        tilt = rng.uniform(0.115, 0.19)
        yaw = rng.uniform(-1.15, 1.15)
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        u, v = np.sin(tilt / 2), np.cos(tilt / 2)
        lean = 0.144 * np.sin(tilt)
        q[:] = (
            x - lean * np.cos(yaw),
            y - lean * np.sin(yaw),
            0.972 + 0.216 * np.cos(tilt),
            c * u,
            -s * v,
            c * v,
            s * u,
        )
    elif level == "busy":
        i = next(
            i for i in range(len(JARS)) if d.joint(f"free_pottery{i}").qpos[2] < 1.4
        )
        x, y = d.joint(f"free_pottery{i}").qpos[:2]
        tilt = rng.uniform(0.1, 0.18)
        yaw = rng.uniform(-0.48, 0.48)
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        u, v = np.cos(tilt / 2), np.sin(tilt / 2)
        q[:] = x, y, 0.995, c * u, -s * v, c * v, s * u
    else:
        yaw = 0 if level == "tidy" else rng.uniform(-0.24, 0.24)
        c, s = np.cos(yaw / 2) / np.sqrt(2), np.sin(yaw / 2) / np.sqrt(2)
        q[:] = *SPOON[:2], 0.956, c, -c, -s, s

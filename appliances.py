"""Shared appliance dimensions, contact shapes and evaluated meshes, in metres."""

import json
from collections import defaultdict
from pathlib import Path
from xml.etree.ElementTree import SubElement

import numpy as np

X = -2.266
JOINTS = {
    "doorChillL": (X - 0.396, 2.132, 0.693),
    "doorChillR": (X + 0.396, 2.132, 0.693),
    "drawerIce": (X, 2.157, 0.371),
}
SHELVES = (0.703, 0.954, 1.217, 1.495, 1.729)
CANS = [
    (X + x, y, SHELVES[i] + 0.066)
    for x, y, i in [
        (-0.23, 2.46, 2),
        (-0.14, 2.49, 2),
        (-0.225, 2.573, 2),
        (0.145, 2.46, 1),
        (0.224, 2.48, 1),
    ]
]
# Centre, radius, vessel height below the fitted lid and glaze.
JARS = [
    (0.688, 2.713, 0.084, 0.224, "ivory"),
    (0.884, 2.704, 0.075, 0.155, "clay"),
    (1.098, 2.73, 0.082, 0.184, "sea"),
    (1.521, 2.69, 0.055, 0.106, "clay"),
    (1.661, 2.70, 0.056, 0.111, "salt"),
    (2.12, 2.698, 0.097, 0.234, "sea"),
    (2.35, 2.73, 0.086, 0.189, "ivory"),
    (2.681, 2.719, 0.081, 0.141, "ivory"),
]
MATERIALS = {
    "maple": ((0.77, 0.545, 0.302), 30),
    "inox": ((0.65, 0.655, 0.66), 22),
    "graphite": ((0.116, 0.125, 0.132), 23),
    "liner": ((0.82, 0.86, 0.84), 24),
    "rails": ((0.58, 0.64, 0.67), 22),
    "hob": ((0.092, 0.107, 0.117), 25),
    "led": ((0.9, 0.96, 1.0), 26),
    "cedar": ((0.59, 0.415, 0.235), 27),
    "peel": ((0.94, 0.55, 0.14), 28),
    "berry": ((0.69, 0.24, 0.29), 28),
    "leaf": ((0.22, 0.54, 0.47), 28),
    "ivory": ((0.91, 0.865, 0.753), 29),
    "sea": ((0.31, 0.48, 0.48), 29),
    "clay": ((0.70, 0.37, 0.245), 29),
    "salt": ((0.58, 0.62, 0.59), 29),
}


def design():
    """Each box has one owner, material, centre, half-size, bevel and optional mass."""
    stock = []

    def box(tag, pos, size, r=0.002, owner="", mass=0):
        stock.append((owner, tag, pos, size, r, mass))

    # Cold case, insulated liner, toe kick and condenser grille.
    box("graphite", (X, 2.537, 0.053), (0.381, 0.326, 0.053), 0.008, mass=-1)
    for i in range(6):
        box("rails", (X, 2.208, 0.027 + i * 0.011), (0.343, 0.004, 0.0015), 0.001)
    for sign in (-1, 1):
        box(
            "inox",
            (X + sign * 0.391, 2.549, 1.055),
            (0.018, 0.358, 0.959),
            0.006,
            mass=-1,
        )
        box(
            "liner",
            (X + sign * 0.368, 2.54, 1.054),
            (0.006, 0.343, 0.919),
            0.003,
            mass=-1,
        )
        box("led", (X + sign * 0.36, 2.377, 1.399), (0.002, 0.013, 0.494))
    box("liner", (X, 2.876, 1.056), (0.378, 0.031, 0.94), 0.005, mass=-1)
    for z, h in ((0.12, 0.023), (0.676, 0.021), (1.986, 0.028)):
        box("inox", (X, 2.549, z), (0.387, 0.358, h), 0.006, mass=-1)
        if z > 1:
            box("led", (X, 2.57, z - h - 0.004), (0.232, 0.048, 0.004))
    for z in SHELVES:
        box("liner", (X, 2.614, z), (0.358, 0.23, 0.005), 0.003, mass=-1)
        box("rails", (X, 2.385, z), (0.357, 0.006, 0.007), 0.002)
        for sign in (-1, 1):
            box("salt", (X + sign * 0.345, 2.623, z - 0.013), (0.011, 0.201, 0.008))
    for i in range(7):
        box("graphite", (X, 2.842, 1.816 + i * 0.012), (0.101, 0.003, 0.002), 0.001)
    # The door seal compresses against the case. Short shelves leave swing clearance.
    for name, (x, _, _) in JOINTS.items():
        slide = name == "drawerIce"
        sign = np.sign(x - X)
        mid = X + sign * 0.205
        z, h = (0.379, 0.269) if slide else (1.333, 0.678)
        w = 0.407 if slide else 0.202
        box("graphite", (mid, 2.187, z), (w - 0.006, 0.008, h - 0.008), 0.005, name)
        box("inox", (mid, 2.153, z), (w, 0.03, h), 0.011, name, 7.6 if slide else 5.8)
        if slide:
            box("rails", (X, 2.062, 0.565), (0.318, 0.014, 0.013), 0.011, name, 0.4)
            for side in (-1, 1):
                box(
                    "graphite",
                    (X + side * 0.287, 2.094, 0.565),
                    (0.018, 0.034, 0.014),
                    0.006,
                    name,
                    0.05,
                )
                box(
                    "liner",
                    (X + side * 0.329, 2.497, 0.389),
                    (0.012, 0.27, 0.194),
                    0.007,
                    name,
                    0.51,
                )
            box("liner", (X, 2.5, 0.197), (0.332, 0.27, 0.012), 0.006, name, 1.0)
            box("liner", (X, 2.759, 0.39), (0.323, 0.01, 0.19), 0.005, name, 0.53)
            box("liner", (X, 2.213, 0.39), (0.323, 0.01, 0.19), 0.005, name, 0.53)
            box("salt", (X, 2.5, 0.356), (0.006, 0.253, 0.153), 0.003, name, 0.33)
        else:
            handle = X + sign * 0.055
            box(
                "rails",
                (handle, 2.061, 1.195),
                (0.014, 0.014, 0.355),
                0.012,
                name,
                0.46,
            )
            for dz in (-0.324, 0.324):
                box(
                    "graphite",
                    (handle, 2.096, 1.195 + dz),
                    (0.016, 0.033, 0.02),
                    0.005,
                    name,
                    0.06,
                )
            box("liner", (mid, 2.196, 1.336), (0.153, 0.009, 0.593), 0.007, name, 0.35)
            for base in (0.824, 1.21, 1.611):
                bx = mid - sign * 0.018
                box(
                    "liner", (bx, 2.268, base), (0.127, 0.066, 0.007), 0.005, name, 0.17
                )
                box(
                    "salt",
                    (bx, 2.331, base + 0.043),
                    (0.126, 0.005, 0.041),
                    0.003,
                    name,
                    0.085,
                )
                for side in (-1, 1):
                    box(
                        "liner",
                        (bx + side * 0.124, 2.265, base + 0.042),
                        (0.005, 0.065, 0.043),
                        0.004,
                        name,
                        0.04,
                    )
    # Low profile ceramic glass over a perimeter steel extrusion.
    box("graphite", (2.23, 2.54, 0.946), (0.484, 0.254, 0.006), 0.004)
    box("rails", (2.23, 2.54, 0.952), (0.49, 0.26, 0.003), 0.002)
    box("hob", (2.23, 2.54, 0.959), (0.488, 0.258, 0.005), 0.004)
    return stock


def install(w, collider, xyz, assets):
    bodies = {}
    for name, p in JOINTS.items():
        b = bodies[name] = SubElement(w, "body", name=name, pos=xyz(p))
        slide = name == "drawerIce"
        SubElement(
            b,
            "joint",
            name=name,
            type="slide" if slide else "hinge",
            axis="0 -1 0" if slide else ("0 0 -1" if p[0] < X else "0 0 1"),
            range="0 .44" if slide else "0 1.49",
            damping="23" if slide else "1.65",
            frictionloss="3" if slide else ".38",
            solreflimit=".006 1",
        )
    for owner, _, p, size, _, mass in design():
        if mass < 0:
            collider(w, "box", p, size)
        elif mass > 0:
            collider(
                bodies[owner],
                "box",
                np.subtract(p, JOINTS[owner]),
                size,
                mass,
                contype="4",
                conaffinity="1",
            )
    for k, pos in enumerate(CANS):
        name = f"seltzer{k}"
        b = bodies[name] = SubElement(w, "body", name=name, pos=xyz(pos))
        SubElement(b, "freejoint", name="free_" + name)
        collider(
            b,
            "cylinder",
            (0, 0, 0),
            (0.033, 0.06),
            0.349,
            condim="6",
            friction=".52 .002 .0003",
            solref=".007 1",
        )
    import pantry

    pantry.install(w, assets, bodies, collider, xyz)
    return bodies


def bevel(center, half, r):
    half = np.array(half)
    r = min(r, 0.97 * min(half))
    core = half - r
    coords = [
        np.r_[-h, -a - r * 0.5, -a, a, a + r * 0.5, h]
        for h, a in zip(half, core, strict=True)
    ]
    rows = []
    for k in range(3):
        x, y = (k + 1) % 3, (k + 2) % 3
        u, v = np.meshgrid(coords[x], coords[y])
        for side in (-1, 1):
            p = np.empty((36, 3))
            p[:, k] = side * half[k]
            p[:, x], p[:, y] = u.ravel(), v.ravel()
            foot = np.clip(p, -core, core)
            delta = p - foot
            p = foot + delta * r / np.linalg.norm(delta, axis=1)[:, None]
            i = np.arange(36).reshape(6, 6)[:-1, :-1].reshape(-1, 1)
            faces = (i + [0, 1, 7, 0, 7, 6]).reshape(-1, 3)
            rows.append(p[faces[:, ::side].ravel()] + center)
    return np.concatenate(rows)


def turn(center, profile):
    theta = np.arange(48) * np.pi / 24
    p = np.concatenate(
        [
            np.c_[r * np.cos(theta), r * np.sin(theta), np.full(48, z)]
            for r, z in profile
        ]
    )
    i = np.arange(48 * (len(profile) - 1)).reshape(-1, 48)
    j = np.roll(i, -1, axis=1)
    tri = np.stack((i, j, j + 48, i, j + 48, i + 48), axis=-1).reshape(-1, 3)
    pts = p[tri]
    good = (
        np.linalg.norm(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), axis=1)
        > 1e-12
    )
    return pts[good].reshape(-1, 3) + center


def meshes():
    groups = defaultdict(list)
    for owner, tag, p, size, r, _ in design():
        groups[tag, owner].append(bevel(p, size, r))
    for k, pos in enumerate(CANS):
        owner = f"seltzer{k}"
        wall = turn(
            pos,
            [
                (0.028, -0.057),
                (0.032, -0.054),
                (0.033, -0.05),
                (0.033, 0.046),
                (0.032, 0.049),
                (0.027, 0.055),
                (0.027, 0.057),
            ],
        )
        groups[("peel", "berry", "leaf")[k % 3], owner].append(wall)
        metal = groups["rails", owner]
        metal.append(
            turn(
                pos,
                [
                    (0, -0.058),
                    (0.026, -0.06),
                    (0.028, -0.06),
                    (0.029, -0.059),
                    (0.028, -0.057),
                ],
            )
        )
        metal.append(
            turn(
                pos,
                [
                    (0.027, 0.057),
                    (0.028, 0.058),
                    (0.027, 0.06),
                    (0.025, 0.06),
                    (0.024, 0.058),
                    (0, 0.058),
                ],
            )
        )
        metal.append(
            bevel(np.add(pos, [0, 0.003, 0.059]), [0.005, 0.011, 0.0008], 0.0006)
        )
    for i, (x, y, r, h, glaze) in enumerate(JARS):
        owner = f"pottery{i}"
        groups[glaze, owner].append(
            turn(
                (x, y, 1.801),
                [
                    (0, 0),
                    (0.73 * r, 0),
                    (0.78 * r, 0.003),
                    (0.79 * r, 0.008),
                    (0.89 * r, 0.012),
                    (0.964 * r, 0.022),
                    (r, 0.67 * h),
                    (0.99 * r, 0.81 * h),
                    (0.96 * r, 0.89 * h),
                    (0.91 * r, h - 0.008),
                    (0.903 * r, h - 0.002),
                    (0.89 * r, h - 0.0004),
                    (0.876 * r, h),
                    (0.836 * r, h),
                    (0.817 * r, h - 0.001),
                    (0.812 * r, h - 0.003),
                    (0.824 * r, h - 0.008),
                    (0.886 * r, 0.82 * h),
                    (0.9 * r, 0.69 * h),
                    (0.86 * r, 0.027),
                    (0.825 * r, 0.019),
                    (0.746 * r, 0.015),
                    (0.68 * r, 0.014),
                    (0, 0.014),
                ],
            )
        )
        lid = (x, y, 1.801 + h)
        groups["cedar", owner].append(
            turn(
                lid,
                [
                    (0, -0.007),
                    (0.73 * r, -0.007),
                    (0.753 * r, -0.006),
                    (0.753 * r, 0),
                    (0.94 * r, 0),
                    (0.99 * r, 0.002),
                    (r, 0.006),
                    (0.98 * r, 0.012),
                    (0.95 * r, 0.014),
                    (0, 0.014),
                ],
            )
        )
        groups["rails", owner].append(
            turn(
                lid,
                [
                    (0, 0.013),
                    (0.009, 0.013),
                    (0.009, 0.021),
                    (0.014, 0.023),
                    (0.014, 0.027),
                    (0.012, 0.028),
                    (0, 0.028),
                ],
            )
        )
    from pantry import spoon_mesh

    groups["maple", "spoon"].append(spoon_mesh())
    return groups


def export(root):
    manifest = json.loads((root / "index.json").read_text())
    owners = json.loads((root / "owners.json").read_text())

    def save(i, values):
        unique, idx = np.unique(values.astype("f"), axis=0, return_inverse=True)
        with (root / f"{i}.msh").open("wb") as f:
            np.array([len(unique), 0, len(unique), idx.size // 3], "i").tofile(f)
            unique[:, :3].copy().tofile(f)
            unique[:, 3:].copy().tofile(f)
            idx.astype("i").tofile(f)

    # Keep index slots stable for scans and texture bakes. Older exports
    # include combined batches of shelf cylinders, hot plates and lamp parts.
    recycled = {}
    for i, ((name, _, _), owner) in enumerate(zip(manifest, owners, strict=True)):
        if owner or name not in (
            "ink",
            "brass",
            "paper",
            "wool",
            "night",
            "apt_sage",
            "oat",
            "rust",
            "moss",
        ):
            continue
        with (root / f"{i}.msh").open("rb") as f:
            n, nn, nt, nf = np.fromfile(f, "i", 4)
            assert nn == 0 and nt == n
            v = np.fromfile(f, "f", 3 * n).reshape(n, 3)
            uv = np.fromfile(f, "f", 2 * n).reshape(n, 2)
            faces = np.fromfile(f, "i", 3 * nf).reshape(-1, 3)
        x, y, z = v.T
        obsolete = np.zeros(n, bool)
        if name == "ink":
            obsolete = (
                (abs(x + 2.26) < 0.431)
                & (abs(y - 2.1) < 0.043)
                & (z > 1.37)
                & (z < 1.9)
            ) | (
                (abs(x - 2.23) < 0.36)
                & (abs(y - 2.54) < 0.255)
                & (z > 0.96)
                & (z < 0.979)
            )
        if name in ("night", "apt_sage", "oat", "rust", "moss"):
            obsolete = (
                (x > 0.58)
                & (x < 2.9)
                & (y > 2.59)
                & (y < 2.84)
                & (z >= 1.7999)
                & (z <= 2.001)
            )
        lamp = (abs(x + 2.54) < 0.229) & (abs(y - 1.58) < 0.229) & (z < 1.821)
        if name in ("ink", "brass", "paper", "wool") and lamp.any():
            assert (lamp[faces].any(1) == lamp[faces].all(1)).all()
            v[lamp, 0] -= 0.5
        if obsolete.all():
            recycled[
                {"rust": ("ivory", "pottery0"), "moss": ("clay", "pottery1")}[name]
            ] = i
        elif obsolete.any() or lamp.any():
            assert (obsolete[faces].any(1) == obsolete[faces].all(1)).all()
            save(i, np.c_[v, uv][faces[~obsolete[faces].any(1)].ravel()])
    ids = recycled
    for i, (entry, owner) in enumerate(zip(manifest, owners, strict=True)):
        if owner.startswith("jar_lid"):
            owner = "pottery" + owner[-1]
        if entry[0].startswith("appliance_"):
            ids[
                entry[0][10:],
                "pottery0" if entry[0] == "appliance_cedar" and not owner else owner,
            ] = i
        elif entry[0].startswith("["):
            for rgb, tag in [
                ((0.75, 0.76, 0.74), "inox"),
                ((0.18, 0.18, 0.18), "graphite"),
                ((0.13, 0.14, 0.15), "hob"),
            ]:
                if np.allclose(entry[1], rgb):
                    ids[tag, ""] = i
    assert all((tag, "") in ids for tag in ("inox", "graphite", "hob"))
    for key, chunks in meshes().items():
        tag, owner = key
        if key not in ids:
            ids[key] = len(manifest)
            manifest.append(None)
            owners.append(owner)
        i = ids[key]
        owners[i] = owner
        p = np.concatenate(chunks)
        uv = p[:, :2]
        if owner == "spoon":
            from pantry import SPOON

            uv = (p - SPOON)[:, [0, 2]]
        if owner.startswith("seltzer"):
            pos = p - CANS[int(owner[-1])]
            uv = np.c_[np.arctan2(pos[:, 0], -pos[:, 1]), pos[:, 2]]
            # Unwrap the small seam on the rear of the cylindrical label.
            angles = uv[:, 0].reshape(-1, 3)
            angles[(np.ptp(angles, axis=1) > np.pi)[:, None] & (angles < 0)] += (
                np.pi * 2
            )
        if owner.startswith("pottery"):
            x, y, r, _h, _ = JARS[int(owner[-1])]
            if tag in ("cedar", "rails"):
                owners[i] = "jar_lid" + owner[-1]
            uv = (
                (p[:, :2] - [x, y]) / r
                if tag == "cedar"
                else np.c_[
                    p[:, 2] - 1.801, np.linalg.norm(p[:, :2] - [x, y], axis=1) / r
                ]
            )
            if tag not in ("cedar","rails"):
                # Integer bands distinguish firing batches. Fraction is the
                # height on this pot, including the unglazed foot.
                uv[:,0]=4+int(owner[-1])*2+uv[:,0]/_h
        save(i, np.c_[p, uv])
        manifest[i] = ["appliance_" + tag, MATERIALS[tag][0], None]
    (root / "index.json").write_text(json.dumps(manifest))
    (root / "owners.json").write_text(json.dumps(owners))


if __name__ == "__main__":
    export(Path(__file__).parent / "assets/live")

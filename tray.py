"""Bent walnut frame, inset leather pad and independent rigid contacts."""

import json
from pathlib import Path
from xml.etree.ElementTree import SubElement

import numpy as np

CENTER = np.array([0.72, 0.08, 0.75])
# Half length of each straight section in metres. The inner and outer
# bends have a common centre, keeping the rail thickness constant.
STRAIGHT = 0.110


def ring(profile, wrap=False):
    # Sweep the millimetre profile from the underside up to the inner surface.
    profile = np.array(profile) * 0.001
    angle = np.linspace(0, np.pi / 2, 21)
    theta = np.concatenate([angle + i * np.pi / 2 for i in range(4)])
    corners = (
        np.repeat([[1, 1], [-1, 1], [-1, -1], [1, -1]], len(angle), axis=0) * STRAIGHT
    )
    radial = np.c_[np.cos(theta), np.sin(theta)]
    xy = corners + profile[:, 0, None, None] * radial
    v = np.concatenate(
        (xy, np.broadcast_to(profile[:, 1, None, None], (*xy.shape[:2], 1))), axis=-1
    )
    v = np.concatenate((v, v[:, :1]), axis=1)
    if wrap:
        line = corners + radial * 0.020
        path = np.r_[
            0,
            np.cumsum(
                np.linalg.norm(np.diff(np.vstack([line, line[0]]), axis=0), axis=1)
            ),
        ]
        across = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
        uv = np.stack(
            np.broadcast_arrays(path * 0.78 + 0.034, across[:, None] * 1.04 + 0.37),
            axis=-1,
        )
    else:
        uv = v[:, :, :2]
    data = np.concatenate((v, uv), axis=2)
    strip = np.stack(
        (
            data[:-1, :-1],
            data[:-1, 1:],
            data[1:, 1:],
            data[:-1, :-1],
            data[1:, 1:],
            data[1:, :-1],
        ),
        axis=2,
    )
    parts = [strip.reshape(-1, 5)]
    for index in (0, -1):
        p = v[index, :: (-1 if index == 0 else 1)]
        cap = np.stack(
            [p[:-1], p[1:], np.tile([0, 0, p[0, 2]], (len(p) - 1, 1))], axis=1
        ).reshape(-1, 3)
        mapping = cap[:, :2] if not wrap else cap[:, :2] * 0.81 + 0.6
        parts.append(np.c_[cap, mapping])
    return np.vstack(parts)


def surfaces():
    from appliances import turn

    frame = ring(
        [
            (20, -7.5),
            (21, -7.5),
            (23, -7),
            (24.5, -5.5),
            (25, -3.5),
            (25, 36.5),
            (24.7, 37.9),
            (23.9, 39),
            (22.8, 39.72),
            (21.5, 40),
            (18.5, 40),
            (17.1, 39.72),
            (16, 39),
            (15.3, 37.9),
            (15, 36.5),
            (15, 11),
            (14.8, 9),
            (14.2, 8.25),
            (13, 8),
            (11, 8),
        ],
        True,
    )
    liner = ring(
        [(12, 8), (13.6, 8), (14, 8.5), (14, 9.1), (13.7, 9.65), (13, 10), (11, 10)]
    )
    feet = []
    for x in (-0.098, 0.098):
        for y in (-0.098, 0.098):
            p = turn(
                (x, y, 0),
                [
                    (0, -0.010),
                    (0.009, -0.010),
                    (0.010, -0.0095),
                    (0.010, -0.0075),
                    (0, -0.0075),
                ],
            )
            feet.append(np.c_[p, p[:, :2]])
    yield "tray_walnut", [0.96, 0.87, 0.77], "american_walnut_veneer.png", frame
    yield "tray_hide", [0.33, 0.475, 0.387], None, liner
    yield "tray_feet", [0.125, 0.107, 0.089], None, np.vstack(feet)


def export(root):
    manifest = json.loads((root / "index.json").read_text())
    owners = json.loads((root / "owners.json").read_text())

    def save(i, data):
        v, ids = np.unique(data.astype("f"), axis=0, return_inverse=True)
        with (root / f"{i}.msh").open("wb") as f:
            np.array([len(v), 0, len(v), ids.size // 3], "i").tofile(f)
            v[:, :3].copy().tofile(f)
            v[:, 3:].copy().tofile(f)
            ids.astype("i").tofile(f)

    # Remove only the old tray islands from the combined painted furniture.
    i = next(i for i, m in enumerate(manifest) if m[0] == "apt_sage" and not owners[i])
    with (root / f"{i}.msh").open("rb") as f:
        n, nn, nt, nf = np.fromfile(f, "i", 4)
        assert nn == 0 and nt == n
        v = np.fromfile(f, "f", 3 * n).reshape(n, 3)
        uv = np.fromfile(f, "f", 2 * n).reshape(n, 2)
        faces = np.fromfile(f, "i", 3 * nf).reshape(-1, 3)
    tray = (abs(v - CENTER) < [0.136, 0.136, 0.041]).all(1)
    if tray.any():
        inside = tray[faces]
        assert (inside.any(1) == inside.all(1)).all()
        save(i, np.c_[v, uv][faces[~inside.any(1)].ravel()])
    for name, rgb, texture, data in surfaces():
        i = next((j for j, m in enumerate(manifest) if m[0] == name), len(manifest))
        if i == len(manifest):
            manifest.append(None)
            owners.append("tray")
        manifest[i] = [name, rgb, texture]
        data[:, :3] += CENTER
        save(i, data)
    (root / "index.json").write_text(json.dumps(manifest))
    (root / "owners.json").write_text(json.dumps(owners))


def install(body, assets, collider, xyz):
    # The central box has the original landing plane, 20 mm above the table.
    collider(
        body,
        "box",
        (0, 0, 0.00125),
        (0.11, 0.11, 0.00875),
        0.39,
        name="tray",
        solref=".006 1",
        friction=".74 .004 .0003",
    )
    for k in range(4):
        a = k * np.pi / 2
        dx, dy = np.cos(a), np.sin(a)
        q = xyz((np.cos(a / 2), 0, 0, np.sin(a / 2)))
        collider(
            body,
            "box",
            (0.1225 * dx, 0.1225 * dy, 0.00125),
            (0.0125, 0.11, 0.00875),
            0.044,
            quat=q,
        )
        collider(
            body,
            "box",
            (0.13 * dx, 0.13 * dy, 0.025),
            (0.005, 0.11, 0.015),
            0.042,
            name=f"tray_rail{k}",
            quat=q,
        )
        x, y = dx - dy, dy + dx
        collider(
            body,
            "box",
            (0.098 * x, 0.098 * y, -0.00875),
            (0.007, 0.007, 0.00125),
            0.0025,
            friction=".79 .003 .0002",
            solref=".005 1",
            solimp=".98 .999 .001",
            name=f"tray_foot{k}",
        )
        # Four convex sectors per bend leave the inside corner accessible.
        for j in range(4):
            t = np.linspace(j, j + 1, 4) * np.pi / 8
            for part, lo, hi, r0 in (
                ("rim", 0.010, 0.040, 0.015),
                ("base", -0.0075, 0.010, 0),
            ):
                key = f"ware_tray_{part}{j}"
                if k == 0:
                    pts = [
                        (r * np.cos(u), r * np.sin(u), z)
                        for u in t
                        for r in (r0, 0.025)
                        for z in (lo, hi)
                    ]
                    SubElement(
                        assets,
                        "mesh",
                        name=key,
                        vertex=xyz(np.unique(pts, axis=0).ravel()),
                    )
                SubElement(
                    body,
                    "geom",
                    type="mesh",
                    mesh=key,
                    group="3",
                    rgba="0 0 0 0",
                    mass=".001",
                    pos=xyz((0.11 * x, 0.11 * y, 0)),
                    quat=q,
                    solref=".005 1",
                    friction=".64 .003 .0002",
                )


if __name__ == "__main__":
    export(Path(__file__).parent / "assets/live")

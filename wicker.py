"""Measured wicker envelope and the loose medicine ball it carries."""

from xml.etree.ElementTree import SubElement

import numpy as np

SCAN_ORIGIN = (-1.86, -1.219, 0.128)
HOME = (-1.68, -1.293, 0.128)
YAW = -0.23
BOTTOM = -0.116
BED = -0.087
ANGLE = np.arange(4) * np.pi / 2


def contour(x, y, r):
    # Four short facets per corner, straight spans between them.
    corner = np.stack(
        [np.cos(ANGLE) - np.sin(ANGLE), np.sin(ANGLE) + np.cos(ANGLE)], axis=-1
    )
    theta = ANGLE[:, None] + np.linspace(0, np.pi / 2, 5)
    p = corner[:, None, :] * [x - r, y - r] + r * np.stack(
        [np.cos(theta), np.sin(theta)], axis=-1
    )
    a, b = np.cos(YAW), np.sin(YAW)
    return p.reshape(-1, 2) @ np.array([[a, b], [-b, a]])


def install(body, assets, xyz):
    # Dimensions fitted in the scan's frame. The rim flares outward
    # 44 mm at either end and 31 mm along each side.
    bottom = contour(0.338, 0.260, 0.066)
    rim = contour(0.382, 0.291, 0.075)
    low = contour(0.306, 0.231, 0.037)
    high = contour(0.349, 0.259, 0.043)

    def patch(name, points, mass):
        key = "woven_" + name
        SubElement(
            assets, "mesh", name=key, vertex=xyz(points.ravel()), inertia="convex"
        )
        SubElement(
            body,
            "geom",
            name=key,
            type="mesh",
            mesh=key,
            mass=str(mass),
            group="3",
            rgba="0 0 0 0",
            friction=".68 .004 .0003",
            solref=".005 1",
            solimp=".88 .98 .002",
        )

    def layer(p, z):
        return np.c_[p, np.full(len(p), z)]

    SubElement(
        body,
        "geom",
        name="woven_bed",
        type="box",
        size=xyz([0.316, 0.24, (BED - BOTTOM) / 2]),
        pos=xyz([0, 0, (BED + BOTTOM) / 2]),
        quat=xyz([np.cos(YAW / 2), 0, 0, np.sin(YAW / 2)]),
        mass=".62",
        group="3",
        rgba="0 0 0 0",
        friction=".81 .012 .012",
        solref=".005 1",
        solimp=".88 .98 .002",
    )
    arcs = np.linalg.norm(np.roll(rim, -1, axis=0) - rim, axis=1)
    for i, length in enumerate(arcs):
        j = [i, (i + 1) % len(arcs)]
        patch(
            f"side{i}",
            np.vstack(
                (
                    layer(bottom[j], -0.103),
                    layer(low[j], -0.103),
                    layer(rim[j], 0.111),
                    layer(high[j], 0.111),
                )
            ),
            0.46 * length / arcs.sum(),
        )


def arrange(d, level, seed):
    factor = 1 if level == "busy" else 0.45
    rng = np.random.default_rng([seed, 8490])
    q = d.joint("free_basket").qpos
    q[:3] = HOME
    q[:2] += factor * rng.uniform([-0.048, -0.058], [0.11, 0.058])
    yaw = rng.uniform(-0.15, 0.34) * factor
    q[3:] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
    b = d.joint("free_weight").qpos
    angle = yaw + YAW
    c, s = np.cos(angle), np.sin(angle)
    b[:3] = q[:3] + [0, 0, 0.040]
    b[:2] += (
        np.array([[c, -s], [s, c]])
        @ rng.uniform([-0.149, -0.081], [0.149, 0.081])
        * factor
    )
    a = rng.normal(size=4)
    b[3:] = a / np.linalg.norm(a)


def ball_mesh(radius):
    """Round rubber panels with recessed channels at the three equators."""
    # Extra samples at the edges resolve a 3 mm shoulder without uniformly
    # subdividing the entire ball to sub-millimetre pitch.
    t = np.r_[
        0,
        0.006,
        0.011,
        0.015,
        0.019,
        0.024,
        0.030,
        0.039,
        np.linspace(0.052, np.pi / 4, 29),
    ]
    octant = np.r_[t, np.pi / 2 - t[-2::-1]]
    angle = np.concatenate([a + octant[:-1] for a in ANGLE] + [[2 * np.pi]])
    u, v = np.meshgrid(angle, angle[: len(angle) // 2 + 1] - np.pi / 2)
    a, b = u.ravel(), v.ravel()
    n = np.c_[np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)]
    seam = abs(n).min(axis=1)
    d = np.clip((seam - 0.007) / 0.023, 0, 1)
    depth = 0.00132 * (1 - d * d * (3 - 2 * d))
    xyz = n * (radius - depth[:, None])
    dv, du = np.gradient(xyz.reshape(*u.shape, 3), axis=(0, 1))
    normal = np.cross(du, dv).reshape(-1, 3)
    normal /= np.maximum(1e-15, np.linalg.norm(normal, axis=1, keepdims=True))
    normal[np.abs(n[:, 2]) > 0.999999] = n[np.abs(n[:, 2]) > 0.999999]
    normal[:: len(angle)] = normal[len(angle) - 1 :: len(angle)] = n[:: len(angle)]
    q = np.arange(u.size).reshape(u.shape)[:-1, :-1].reshape(-1, 1)
    w = len(angle)
    faces = (q + [0, 1, w + 1, 0, w + 1, w]).reshape(-1, 3)
    faces = faces[(faces[:, 1] >= w) & (faces[:, 1] < u.size - w)]
    return np.c_[xyz, normal, a / (2 * np.pi), b / np.pi + 0.5], faces


def round_reeds(vertices, faces):
    """Project edge samples toward both tangent planes to round the canes."""
    faces = faces.reshape(-1, 3)
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1)
    edges, idx = np.unique(
        np.sort(edges.reshape(-1, 2), axis=1), axis=0, return_inverse=True
    )
    # Weld normals across texture seams only when computing the displacement.
    _, group = np.unique(vertices[:, :3], axis=0, return_inverse=True)
    group = group.ravel()
    axis = np.zeros((group.max() + 1, 3))
    np.add.at(axis, group, vertices[:, 3:6])
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-8)
    na, nb = axis[group[edges]].transpose(1, 0, 2)
    mid = vertices[edges].mean(axis=1)
    ray = vertices[edges[:, 1], :3] - vertices[edges[:, 0], :3]
    delta = 0.125 * ((nb * ray).sum(1)[:, None] * nb - (na * ray).sum(1)[:, None] * na)
    mid[:, :3] += delta / np.maximum(
        1, np.linalg.norm(delta, axis=1, keepdims=True) / 0.0016
    )
    mid[:, 3:6] /= np.maximum(1e-8, np.linalg.norm(mid[:, 3:6], axis=1, keepdims=True))
    ids = np.c_[faces, len(vertices) + idx.reshape(-1, 3)]
    return np.vstack([vertices, mid]), ids[
        :, [0, 3, 5, 3, 1, 4, 5, 4, 2, 3, 4, 5]
    ].reshape(-1, 3)


def basket_mesh(m, i, vertices, faces):
    """Ease the high spots of the woven bed toward the flat load surface."""
    import mujoco as mj

    v, f = round_reeds(vertices, faces)
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, m.geom_quat[i])
    rot = rot.reshape(3, 3)
    p = v[:, :3] @ rot.T + m.geom_pos[i]
    normal = v[:, 3:6] @ rot.T
    a, b = np.cos(YAW), np.sin(YAW)
    xy = p[:, :2] @ np.array([[a, -b], [b, a]])
    # Fade into the unmodified side canes. The underside stays on the rug.
    margin = np.min([0.298 - abs(xy[:, 0]), 0.227 - abs(xy[:, 1])], axis=0)
    t = np.clip(margin / 0.060, 0.0, 1.0)
    weight = t * t * (3 - 2 * t)
    z = p[:, 2]
    lo = [-0.116, -0.093, -0.080, -0.059]
    hi = [-0.116, BED - 0.0015, BED + 0.0024, -0.059]
    slope = np.interp(
        z,
        [-0.117, -0.115, -0.094, -0.092, -0.081, -0.079, -0.060, -0.058],
        [1.0, 1.196, 1.196, 0.30, 0.30, 1.219, 1.219, 1.0],
    )
    normal[:, 2] /= 1.0 + weight * (slope - 1.0)
    normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1, keepdims=True))
    offset = weight * (np.interp(z, lo, hi) - z)
    v[:, :3] += offset[:, None] * rot[2]
    v[:, 3:6] = normal @ rot
    return v, f

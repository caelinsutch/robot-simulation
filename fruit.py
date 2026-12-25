"""Scan-based mass distributions, open bowl contacts and seeded fruit poses."""

import json
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

import mujoco as mj
import numpy as np

LIVE = Path(__file__).resolve().parent / "assets/live"
BOWL = (0.775, 0.51, 0.779)
LEMONS = {
    "lemon": (0.821, 0.51, 0.813),
    "lemon.001": (0.752, 0.55, 0.813),
    "lemon.002": (0.752, 0.47, 0.813),
}


@lru_cache
def scan(label, origin=None):
    # The visual meshes are stored in home-world space, before MuJoCo
    # recentres them. Work in the corresponding free joint frame.
    i = json.loads((LIVE / "owners.json").read_text()).index(label)
    with (LIVE / f"{i}.msh").open("rb") as f:
        n, nn, nt, nf = np.fromfile(f, "i", 4)
        v = np.fromfile(f, "f", 3 * n).reshape(-1, 3) - np.array(
            LEMONS.get(label, BOWL) if origin is None else origin
        )
        f.seek(4 * (3 * nn + 2 * nt), 1)
        faces = np.fromfile(f, "i", 3 * nf).reshape(-1, 3)
    return v, faces


def inertia(label, mass, origin=None):
    # Signed tetrahedra with the origin as fourth vertex. Overlapping
    # collision pieces therefore never contribute twice to the inertia.
    v, f = scan(label, origin)
    p = v[f]
    weight = np.linalg.det(p)
    weight *= mass / weight.sum()
    s = p.sum(1)
    center = weight @ s / (4 * mass)
    second = (
        s.T @ (weight[:, None] * s) + np.einsum("i,ijk,ijl->kl", weight, p, p)
    ) / 20
    second -= mass * np.outer(center, center)
    tensor = np.eye(3) * np.trace(second) - second
    return center, tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def clip(tris, axis, bound):
    """Keep the positive half-space and interpolate shared cut edges."""
    d = tris @ axis - bound
    count = (d >= 0).sum(1)
    pieces = [tris[count == 3]]
    for n in (1, 2):
        t = tris[count == n]
        q = d[count == n]
        if not len(t):
            continue
        odd = np.argmax((q >= 0) if n == 1 else (q < 0), axis=1)
        i = np.arange(len(t))[:, None]
        j = (odd[:, None] + np.arange(3)) % 3
        a, b, c = t[i, j].transpose(1, 0, 2)
        x, y, z = q[i, j].T
        u = a + (b - a) * (x / (x - y))[:, None]
        w = a + (c - a) * (x / (x - z))[:, None]
        if n == 1:
            pieces.append(np.stack((a, u, w), 1))
        else:
            pieces.extend((np.stack((u, b, c), 1), np.stack((u, c, w), 1)))
    return np.concatenate(pieces)


@lru_cache
def patches():
    # Cut the scan into wedges, then along the rising wall. The slanted
    # cuts follow the changing slope so convexification preserves the well.
    v, f = scan("bowl")
    tris = v[f]
    segments = 20
    rings = [0, 0.035, 0.060, 0.080, 0.096, 0.113, 0.18]
    pieces = []
    for k in range(segments):
        angle = (k + 0.5) * 2 * np.pi / segments
        a, b = angle - np.pi / segments, angle + np.pi / segments
        wedge = clip(tris, [-np.sin(a), np.cos(a), 0], 0)
        wedge = clip(wedge, [np.sin(b), -np.cos(b), 0], 0)
        axis = np.array([np.cos(angle), np.sin(angle), 0.56])
        for lo, hi in pairwise(rings):
            part = clip(wedge, axis, lo - 0.039 * 0.56)
            part = clip(part, -axis, -hi + 0.039 * 0.56)
            pts = part.reshape(-1, 3)
            # A continuous support disk handles the first millimetre.
            pts[:, 2] = np.maximum(pts[:, 2], -0.038)
            pieces.append(np.unique(pts.round(6), axis=0))
    return pieces


def install(assets, obj, collider, xyz):
    for label, pos in {"bowl": BOWL, **LEMONS}.items():
        b = obj(label, pos)
        bowl = label == "bowl"
        mass = 0.468 if bowl else 0.081
        center, tensor = inertia(label, mass)
        SubElement(
            b, "inertial", pos=xyz(center), mass=str(mass), fullinertia=xyz(tensor)
        )
        if bowl:
            # Broad planar contacts keep the irregular wood from rocking
            # between individual points of a cylinder against the table.
            for angle in (0, np.pi / 4):
                collider(
                    b,
                    "box",
                    (0, 0, -0.038),
                    (0.0465, 0.0465, 0.001),
                    0,
                    quat=xyz((np.cos(angle / 2), 0, 0, np.sin(angle / 2))),
                )
            sections = patches()
        else:
            sections = [scan(label)[0]]
        for k, points in enumerate(sections):
            key = f"ware_{label}_{k}"
            SubElement(
                assets,
                "mesh",
                name=key,
                vertex=xyz(np.unique(points.round(6), axis=0).ravel()),
                inertia="convex",
            )
            SubElement(
                b,
                "geom",
                type="mesh",
                mesh=key,
                group="3",
                rgba="0 0 0 0",
                mass="0",
                condim="3" if bowl else "6",
                friction=".5 .002 .0001" if bowl else ".68 .0014 .00085",
                solref=".004 1",
                solimp=".97 .998 .0004",
            )


def lay(d, name, x, y, z, yaw, roll, tilt=0):
    # Rotate the long axis toward the table and randomize the peel seam.
    q = d.joint("free_" + name).qpos
    s, c = np.sin(yaw / 2), np.cos(yaw / 2)
    a, b = np.sin(np.pi / 4 + tilt / 2), np.cos(np.pi / 4 + tilt / 2)
    u, v = np.sin(roll / 2), np.cos(roll / 2)
    q[3:] = (
        b * (c * v - s * u),
        a * (c * u - s * v),
        a * (c * v + s * u),
        b * (s * v + c * u),
    )
    m = np.empty(9)
    mj.mju_quat2Mat(m, q[3:])
    q[:3] = x, y, z + 0.00025 - (scan(name)[0] @ m[6:]).min()


@lru_cache
def fixture():
    """Reuse the live contact pieces in a small reset-only solve."""
    from furnishing import collider, xyz

    root = Element("mujoco")
    SubElement(
        root,
        "option",
        timestep=".002",
        integrator="implicitfast",
        cone="elliptic",
        impratio="10",
    )
    assets = SubElement(root, "asset")
    world = SubElement(root, "worldbody")

    def obj(name, p):
        body = SubElement(world, "body", name=name, pos=xyz(p))
        if name != "bowl":
            SubElement(body, "freejoint", name="free_" + name)
        return body

    install(assets, obj, collider, xyz)
    m = mj.MjModel.from_xml_string(tostring(root, encoding="unicode"))
    # Remove kinetic energy during staging only. Live rolling friction
    # comes solely from the contacts in the apartment.
    m.dof_damping.reshape(-1, 6)[:] = [0.58, 0.58, 0.1, 0.00014, 0.00014, 0.00014]
    return m


@lru_cache(maxsize=512)
def settled(level, seed):
    model = fixture()
    d = mj.MjData(model)
    rng = np.random.default_rng([seed, 391])
    count = {"tidy": 3, "slight": 2, "busy": 1}[level]
    phase = rng.uniform(-np.pi, np.pi)
    for i, label in enumerate(list(LEMONS)[:count]):
        theta = phase + i * 2 * np.pi / count + rng.uniform(-0.07, 0.07)
        r = {1: 0.023, 2: 0.038, 3: 0.043}[count]
        lay(
            d,
            label,
            BOWL[0] + r * np.cos(theta),
            BOWL[1] + r * np.sin(theta),
            0.773,
            theta + np.pi / 2 + rng.uniform(-0.26, 0.26),
            rng.uniform(-3, 3),
            rng.uniform(-0.1, 0.1),
        )
    # Keep the remaining lemons outside the fixture while it settles.
    for label in list(LEMONS)[count:]:
        d.joint("free_" + label).qpos[0] += 1.0
    mj.mj_step(model, d, nstep=250)
    # A rolling fruit can briefly separate from the wood. Choose a pose
    # supported by actual contacts before returning the first camera frame.
    ids = {model.body(n).id for n in list(LEMONS)[:count]}
    for _ in range(50):
        mj.mj_forward(model, d)
        touch = set(model.geom_bodyid[d.contact.geom].ravel())
        if (
            ids <= touch
            and d.contact.dist.min() > -0.00005
            and abs(d.qvel[: 6 * count].reshape(-1, 6)[:, :3]).max() < 0.004
        ):
            break
        mj.mj_step(model, d, nstep=5)
    return d.qpos.reshape(-1, 7)[:count].copy()


def arrange_bowl(d, level, seed):
    for label, qpos in zip(LEMONS, settled(level, seed), strict=False):
        d.joint("free_" + label).qpos[:] = qpos

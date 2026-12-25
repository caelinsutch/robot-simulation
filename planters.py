"""Revolved plant contacts and a segmented, compliant tabletop rosette."""

from functools import lru_cache
from xml.etree.ElementTree import SubElement

import numpy as np

# Centre of the body used by the existing free joint, in scan coordinates.
HOME = np.array([0.98, 0.566, 0.793])
LEAVES = 38


def nums(v):
    return " ".join(map(str, np.asarray(v).ravel()))


def solid(assets, parent, name, center, profile, **props):
    """Convex bands in (radius, height) mm. Split at concave changes in slope."""
    t = np.arange(48) * np.pi / 24
    r, h = np.asarray(profile).T[:, :, None] * 0.001
    points = np.stack(np.broadcast_arrays(r * np.cos(t), r * np.sin(t), h), axis=-1)
    SubElement(
        assets,
        "mesh",
        name=name,
        vertex=nums(points.round(7)),
        inertia="convex",
        maxhullvert=str(points.size // 3),
    )
    SubElement(
        parent,
        "geom",
        name=name,
        type="mesh",
        mesh=name,
        pos=nums(center),
        group="3",
        rgba="0 0 0 0",
        friction=".69 .003 .0002",
        solref=".005 1",
        solimp=".94 .99 .001",
        **props,
    )


def fixed(assets, w):
    window = (-2.4085, -2.2446, 0)
    for i, profile in enumerate(
        (
            [(249, 0), (265, 28), (261, 49), (173, 129)],
            [(173, 129), (146, 175)],
            [(146, 175), (151, 199)],
            [(151, 199), (169, 219), (182, 249), (205, 270)],
            [(205, 270), (203, 289)],
            [
                (203, 289),
                (224, 339),
                (246, 399),
                (263, 459),
                (277, 519),
                (289, 579),
                (301, 651),
            ],
            [(301, 651), (317, 669), (319, 681), (310, 689)],
            [(310, 689), (314, 709), (312, 719)],
            [(312, 719), (321, 731), (317, 739), (308, 749), (290, 753)],
        )
    ):
        solid(assets, w, f"urn{i}", window, profile, contype="0", conaffinity="1")
    for name, origin, scale in [
        ("herb", (-1.026, 2.4125, 0.94), 1.0),
        ("lounge_pot", (-1.9478, 1.1288, 0.0), 0.76 / 0.62),
    ]:
        for i, profile in enumerate(
            (
                [
                    (90, 0),
                    (102, 11),
                    (120, 34),
                    (137, 57),
                    (154, 82),
                    (166, 107),
                    (173, 129),
                    (175, 146),
                    (174, 160),
                    (166, 184),
                    (151, 210),
                ],
                [(151, 210), (152, 218), (156, 227)],
                [(156, 227), (168, 236), (171, 242), (170, 245), (152, 248)],
            )
        ):
            solid(
                assets,
                w,
                f"{name}{i}",
                origin,
                np.array(profile) * scale,
                contype="0",
                conaffinity="1",
            )


@lru_cache
def components(path):
    """Weld UV seams for connectivity only. Keep original corner UVs for drawing."""
    with path.open("rb") as f:
        n, nn, nt, nf = np.fromfile(f, "i", 4)
        assert nn == 0 and nt == n
        v = np.fromfile(f, "f", n * 3).reshape(-1, 3).astype(float)
        uv = np.fromfile(f, "f", nt * 2).reshape(-1, 2)
        faces = np.fromfile(f, "i", nf * 3).reshape(-1, 3)
    points, ids = np.unique(v.round(5), axis=0, return_inverse=True)
    ids = ids.ravel()
    parent = np.arange(len(points))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in ids[faces]:
        parent[root(a)] = root(b)
        parent[root(c)] = root(b)
    component = np.array([root(i) for i in ids])
    label = component[faces[:, 0]]
    return v, uv, faces, component, label


@lru_cache
def split(path):
    scan, uv, faces, component, label = components(path)
    v = scan - HOME
    blades = [
        k
        for k in np.unique(label)
        if v[component == k, 2].max() > 0.055 and v[component == k, 2].min() > 0.0395
    ]
    assert len(blades) == LEAVES
    chunks = []
    for key in [None, *blades]:
        chosen = ~np.isin(label, blades) if key is None else label == key
        idx, tri = np.unique(faces[chosen], return_inverse=True)
        chunks.append((v[idx], uv[idx], tri.reshape(-1, 3)))
    return chunks


def install(assets, body, material, path):
    # Keep the original 510 g total. The foot is narrower than the rim.
    mass = 0.0011
    SubElement(
        body,
        "inertial",
        mass=str(0.51 - LEAVES * mass),
        pos="0 0 -.005",
        diaginertia=".00070 .00070 .00057",
    )
    solid(
        assets,
        body,
        "succulent_pot",
        (0, -0.0003, -0.053),
        [(33.4, 0), (39, 2.8), (40.4, 6.1), (51.3, 74.2), (57.2, 103.3), (54.7, 105.5)],
        mass="0",
    )
    for i, (v, uv, tri) in enumerate(split(path)):
        name = material if i == 0 else f"{material}_leaf{i}"
        parent = body
        if i:
            # Roots sit at the inner end of each blade. Two orthogonal
            # flexion axes resist bending without spinning about the blade.
            center = np.array([0.007, -0.011, 0.045])
            end = v[np.argmax(np.linalg.norm(v - center, axis=1))]
            root = v[np.argsort(np.linalg.norm(v - end, axis=1))[-5:]].mean(0)
            direction = end - root
            direction /= np.linalg.norm(direction)
            tangent = np.cross(direction, np.eye(3)[np.argmin(abs(direction))])
            tangent /= np.linalg.norm(tangent)
            parent = SubElement(body, "body", name=f"blade{i}", pos=nums(root))
            v = v - root
            for j, axis in enumerate([tangent, np.cross(direction, tangent)]):
                SubElement(
                    parent,
                    "joint",
                    name=f"bend{i}_{j}",
                    axis=nums(axis),
                    type="hinge",
                    limited="true",
                    range="-.55 .55",
                    armature=".000002",
                    stiffness=".062",
                    damping=".00052",
                    solreflimit=".006 1",
                )
        SubElement(
            assets,
            "mesh",
            name=name,
            vertex=nums(v.round(8)),
            texcoord=nums(uv),
            face=nums(tri),
            smoothnormal="true",
            inertia="convex",
        )
        # Sibling leaves overlap at the root. Only collide with external
        # bodies whose affinity includes the ordinary contact bit.
        SubElement(
            parent,
            "geom",
            name=f"rosette{i}",
            type="mesh",
            mesh=name,
            material=material,
            group="2",
            mass=str(mass if i else 0),
            contype="1" if i else "0",
            conaffinity="0",
            priority="1",
            solref=".012 1",
            solimp=".70 .94 .003",
            friction=".44 .001 .0001",
        )

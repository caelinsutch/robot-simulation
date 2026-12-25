"""Dress the MJCF with static, non-contact geometry."""

from pathlib import Path
from xml.etree.ElementTree import SubElement

import numpy as np


def values(seq):
    return " ".join(map(str, seq))


def furnish(room):
    w = room.find("worldbody")
    assets = room.find("asset")
    for n, file, repeat in [
        ("parquet", "herringbone_parquet", 0.42),
        ("apt_oak", "american_walnut_veneer", 0.8),
        ("linen", "denim_fabric", 2),
    ]:
        SubElement(
            assets,
            "texture",
            name=n,
            type="2d",
            file=str(Path(__file__).parent / "assets" / (file + ".png")),
        )
        mat = assets.find(f"material[@name='{n}']")
        if mat is None:
            mat = SubElement(assets, "material", name=n)
        mat.attrib.update(
            texture=n,
            texuniform="true",
            texrepeat=values([repeat] * 2),
            rgba="1 1 1 1",
            specular=".12",
        )
    colors = {
        "plaster": "dbcfc1",
        "trim": "fff2df",
        "ink": "22212a",
        "brass": "ba8441",
        "wool": "bb9e80",
        "rust": "bc481d",
        "oat": "efd9b5",
        "night": "243043",
        "moss": "425342",
        "glass": "a4c9ff",
        "paper": "fff1cd",
        "wine": "88342e",
    }
    for n, h in colors.items():
        SubElement(
            assets,
            "material",
            name=n,
            rgba=values([x / 255 for x in bytes.fromhex(h)] + [1]),
            emission=".65" if n in ("paper", "glass") else "0",
        )

    def add(mat, p, size, rot=(0, 0, 0), kind="box", name=None):
        g = SubElement(
            w,
            "geom",
            type=kind,
            material=mat,
            pos=values(p),
            size=values(size),
            euler=values(rot),
            contype="0",
            conaffinity="0",
            group="2",
        )
        if name:
            g.set("name", name)
        return g

    def cyl(mat, p, r, h):
        add(mat, p, [r, h], kind="cylinder")

    # Baseboards, picture rail, window and a pleated linen curtain
    for z, h, x in [
        (0.075, 0.075, 0.03),
        (0.16, 0.008, 0.04),
        (2.67, 0.015, 0.025),
        (2.8, 0.06, 0.065),
        (2.86, 0.03, 0.095),
    ]:
        add("trim", (-3.43 + x, 0, z), (x, 3, h))
        add("trim", (0, 2.93 - x, z), (3.5, x, h))
    add("trim", (-3.39, -0.8, 1.69), (0.055, 1.06, 0.86))
    add("glass", (-3.32, -0.8, 1.69), (0.02, 1, 0.8))
    for y in [-1.81, -0.8, 0.21]:
        add("trim", (-3.28, y, 1.69), (0.03, 0.025, 0.82))
    for z in [0.86, 1.7, 2.5]:
        add("trim", (-3.28, -0.8, z), (0.04, 1.05, 0.023))
    add("trim", (-3.25, -0.8, 0.84), (0.12, 1.11, 0.035))
    for y in [-2.09, 0.29]:
        for i in range(8):
            add(
                "oat",
                (-3.17 + 0.035 * (i % 2), y + i * 0.048, 1.34),
                (0.058, 0.048, 1.31),
                kind="box",
            )
    # Upholstery over the couch collider
    for i, y in enumerate([-1.14, -0.25, 0.64]):
        add("night", (-2.69, y, 0.445), (0.439, 0.44, 0.105), name=f"seat{i}")
        add(
            "night",
            (-3.01, y, 0.747),
            (0.134, 0.44, 0.32),
            (0, -0.16, 0),
            name=f"back{i}",
        )
    for i, (y, mat) in enumerate(
        [(-1.38, "rust"), (-1.04, "oat"), (0.82, "oat"), (0.51, "rust")]
    ):
        add(
            mat,
            (-2.78 + 0.1 * (i % 2), y, 0.752),
            (0.12, 0.247, 0.24),
            (0.23 * (-1) ** i, -0.32, 0.24 * (-1) ** i),
            name=f"pillow{i}",
        )
    for y in [-1.7, 1.2]:
        add("night", (-2.76, y, 0.69), (0.54, 0.115, 0.103))
    # Framed geometric prints
    for i, (y, z, b, h) in enumerate(
        [(1.14, 1.87, 0.36, 0.48), (1.87, 2.02, 0.25, 0.33), (1.87, 1.4, 0.25, 0.22)]
    ):
        add("ink", (-3.38, y, z), (0.032, b, h))
        add("trim", (-3.344, y, z), (0.009, b - 0.018, h - 0.018))
        add(["rust", "night", "moss"][i], (-3.332, y, z), (0.005, b * 0.73, h * 0.79))
        add(
            "oat",
            (-3.32, y - 0.02, z + h * 0.18),
            (0.009, b * 0.49, b * 0.49),
            kind="ellipsoid",
        )
        for j in range(5):
            add(
                "ink", (-3.304, y, z - h * (0.13 + 0.105 * j)), (0.006, b * 0.73, 0.009)
            )
    # Akari style paper floor lamp
    cyl("ink", (-2.54, 1.58, 0.034), 0.225, 0.034)
    cyl("brass", (-2.54, 1.58, 0.56), 0.018, 0.55)
    cyl("paper", (-2.54, 1.58, 1.27), 0.214, 0.545)
    for z in np.linspace(0.73, 1.81, 32):
        cyl("wool", (-2.54, 1.58, z), 0.216, 0.002)
    rng = np.random.default_rng(9)
    for x, y, z, r in [
        (-2.47, -2.18, 0, 1),
        (-1.03, 2.48, 0.95, 0.34),
        (-2.01, 1.02, 0, 0.5),
    ]:
        cyl("apt_clay", (x, y, z + 0.21 * r), 0.23 * r, 0.21 * r)
        cyl("ink", (x, y, z + 0.42 * r), 0.21 * r, 0.01 * r)
        for i in range(14):
            end = (
                np.array([x, y, z])
                + rng.uniform([-0.35, -0.35, 0.72], [0.35, 0.35, 1.91]) * r
            )
            SubElement(
                w,
                "geom",
                type="capsule",
                fromto=values([x, y, z + 0.4 * r, *end]),
                size=str(0.008 * r),
                material="moss",
                contype="0",
                conaffinity="0",
            )
            for j in range(5):
                angle = j * 2.4 + i
                add(
                    "moss" if j % 2 else "apt_sage",
                    end
                    + r
                    * np.array([0.11 * np.cos(angle), 0.11 * np.sin(angle), -0.06 * j]),
                    np.array([0.17, 0.065, 0.013]) * r,
                    (0, rng.uniform(-1, 0.5), angle),
                    "ellipsoid",
                )
    # Kitchen inset fronts, brass pulls, cooktop and faucet
    for x in np.linspace(-1.5, 2.8, 8):
        add("apt_sage", (x, 2.25, 0.47), (0.299, 0.025, 0.395))
        add("brass", (x, 2.205, 0.76), (0.124, 0.022, 0.009))
    for x in [2, 2.45]:
        for y in [2.4, 2.66]:
            cyl("ink", (x, y, 0.969), 0.107, 0.008)
    add("ink", (0.23, 2.54, 0.945), (0.37, 0.215, 0.005))
    cyl("brass", (0.23, 2.8, 1.13), 0.019, 0.19)
    add("brass", (0.23, 2.68, 1.32), (0.02, 0.14, 0.02))
    for i in range(9):
        cyl(["oat", "rust", "moss"][i % 3], (1.37 + 0.17 * i, 2.7, 1.89), 0.066, 0.09)
    # Rug and woven borders
    add("linen", (-1.55, -0.24, 0.004), (0.95, 1.58, 0.004))
    for a in [0.03, 0.055, 0.13]:
        for sign in [-1, 1]:
            add(
                "wool",
                (-1.55 + sign * (0.95 - a), -0.24, 0.009),
                (0.005, 1.58 - a, 0.001),
            )
            add(
                "wool",
                (-1.55, -0.24 + sign * (1.58 - a), 0.009),
                (0.95 - a, 0.005, 0.001),
            )


def live(room, tendons, bench_pillow=False):
    """Use evaluated visual meshes while retaining the original collision proxies."""
    import json

    base = Path(__file__).parent / "assets/live"
    w = room.find("worldbody")
    assets = room.find("asset")
    for g in w.findall("geom"):
        if g.get("name") == "apt_floor":
            continue
        if g.get("contype") == "0":
            w.remove(g)
        else:
            g.set("group", "5")
            g.attrib.pop("material", None)
            g.set("rgba", "0 0 0 0")
    from furnishing import FOAM_COUNT, build

    props = build(w, tendons, bench_pillow, assets)
    if bench_pillow:
        SubElement(
            w,
            "geom",
            name="pillow_surface",
            type="sphere",
            size=".001",
            group="4",
            rgba="0 0 0 0",
            contype="0",
            conaffinity="0",
        )
    for fabric in ("napkin_surface", "towel_surface"):
        SubElement(
            w,
            "geom",
            name=fabric,
            type="sphere",
            size=".001",
            group="4",
            rgba="0 0 0 0",
            contype="0",
            conaffinity="0",
        )
    owners = json.loads((base / "owners.json").read_text())
    seen = set()
    for i, (name, rgb, image) in enumerate(
        json.loads((base / "index.json").read_text())
    ):
        key = "interior_" + str(i)
        mat = SubElement(
            assets, "material", name=key, rgba=values([*rgb, 1]), specular=".09"
        )
        if image:
            if image not in seen:
                SubElement(
                    assets, "texture", name=image, type="2d", file=str(base / image)
                )
                seen.add(image)
            mat.set("texture", image)
        if name == "paper":
            mat.set("emission", ".78")
        parent = props.get(owners[i], w)
        if name.startswith("potted_plant_") and "_leaves" in name:
            import canopy

            canopy.install(assets, w, props, key, base / f"{i}.msh")
            continue
        if owners[i] == "succulent":
            import planters

            planters.install(assets, parent, key, base / f"{i}.msh")
            continue
        path = base / f"{i}.msh"
        source = {"file": str(path)}
        if not owners[i] and name in ("ink", "apt_sage", "apt_cream", "brass"):
            from entry_finish import opening

            source = opening(path, name)
        SubElement(
            assets,
            "mesh",
            name=key,
            **source,
            inertia="shell",
            smoothnormal="true",
        )
        offset = -np.fromstring(parent.get("pos", "0 0 0"), sep=" ")
        if owners[i] == "basket":
            from wicker import SCAN_ORIGIN

            offset = -np.array(SCAN_ORIGIN)
        SubElement(
            parent,
            "geom",
            pos=values(offset),
            mass="0",
            type="mesh",
            mesh=key,
            material=key,
            contype="0",
            conaffinity="0",
            group="4" if owners[i].startswith(("throw", "pillow")) else "2",
        )
    w.find("light").attrib.update(
        directional="false",
        pos="1.85 -1.8 2.66",
        dir="-.83 .7 -.79",
        cutoff="79",
        attenuation="1 0 .025",
        diffuse=".64 .55 .48",
        ambient=".15 .14 .14",
    )
    assets.find("texture[@name='sky']").attrib.update(
        rgb1=".025 .046 .12", rgb2=".27 .32 .44"
    )
    SubElement(
        w,
        "light",
        directional="true",
        dir="-.35 .4 -1",
        ambient=".09 .09 .1",
        diffuse=".28 .26 .26",
        castshadow="false",
        specular="0 0 0",
    )
    room.find("visual/headlight").attrib.update(
        ambient=".30 .29 .31", diffuse=".18 .17 .15"
    )

    import flatware

    flatware.install(assets, w, props)
    import cupboard

    cupboard.install(assets, w, props)
    import receipt

    receipt.install(w, props)
    extra = [None] * FOAM_COUNT
    for b in props.values():
        if b.find("freejoint") is not None:
            extra.append(b.get("pos"))
        extra.extend([None] * len(b.findall(".//joint")))
    return extra

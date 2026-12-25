"""High resolution furnishings registered to the compiled scene."""

from math import cos, pi, sin
from pathlib import Path

import bpy as b
import numpy as np
from mathutils import Euler, Matrix, Vector


def decorate(sc, material, mesh, primitive, light):
    rng = np.random.default_rng(134)

    def model(name, p, h, rot=0, which=None):
        b.ops.import_scene.gltf(
            filepath=str(Path("assets", name, name + ".gltf").resolve())
        )
        objects = list(b.context.selected_objects)
        if which is not None:
            for o in objects:
                if not o.name.split(".")[0].endswith(which):
                    b.data.objects.remove(o, do_unlink=True)
            objects = list(b.context.selected_objects)
        bounds = np.array(
            [o.matrix_world @ Vector(v) for o in objects for v in o.bound_box]
        )
        low, high = bounds.min(0), bounds.max(0)
        center = (low + high) / 2
        if which is None:
            center[2] = low[2]
        rotation = (
            Matrix.Rotation(rot, 4, "Z")
            if isinstance(rot, (int, float))
            else Euler(rot).to_matrix().to_4x4()
        )
        T = (
            Matrix.Translation(p)
            @ rotation
            @ Matrix.Scale(h / (high[2] - low[2]), 4)
            @ Matrix.Translation(-center)
        )
        for o in objects:
            if not o.parent:
                o.matrix_world = T @ o.matrix_world
        return objects

    def shape(p, size, mat, kind="box", rot=(0, 0, 0), bevel=0.003):
        o = primitive(kind, size)
        o.location = p
        o.rotation_euler = rot
        o.data.materials.append(mat)
        if bevel:
            mod = o.modifiers.new("Edge", "BEVEL")
            mod.width = bevel
            mod.segments = 3
            o.modifiers.new("Normal", "WEIGHTED_NORMAL")
        return o

    def print_art(file, p, w, h, rot):
        o = mesh(
            file,
            [(-w, -h, 0), (w, -h, 0), (w, h, 0), (-w, h, 0)],
            [(0, 1, 2, 3)],
            False,
        )
        uv = o.data.uv_layers.new()
        for loop, v in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            loop.uv = v
        mat = material(file, (1, 1, 1))
        t = mat.node_tree
        tex = t.nodes.new("ShaderNodeTexImage")
        tex.image = b.data.images.load(str(Path("assets", file + ".jpg").resolve()))
        t.links.new(tex.outputs[0], t.nodes["Principled BSDF"].inputs["Base Color"])
        o.data.materials.append(mat)
        o.location = p
        o.rotation_euler = rot

    print_art("rug", (-1.55, -0.24, 0.011), 0.95, 1.58, (0, 0, 0))
    for file, y, z, w, h in [
        ("24645", 1.14, 1.87, 0.29, 0.207),
        ("28560", 1.87, 2.02, 0.2, 0.16),
        ("27992", 1.87, 1.4, 0.2, 0.14),
    ]:
        print_art(file, (-3.329, y, z), w, h, (pi / 2, 0, pi / 2))
    model("potted_plant_01", (-2.47, -2.18, 0), 1.86)
    model("potted_plant_02", (-1.06, 2.48, 0.94), 0.62)
    model("potted_plant_02", (-2.04, 1.12, 0), 0.76, 1.2)
    model("wicker_basket_01", (-1.86, -1.22, 0.011), 0.235, -0.23)
    model("ceramic_vase_02", (-0.52, 2.58, 0.94), 0.37)
    model("ceramic_vase_02", (-0.28, 2.58, 0.94), 0.23)
    model("potted_plant_04", (0.98, 0.56, 0.74), 0.182)
    model("wooden_bowl_01", (0.775, 0.51, 0.74), 0.077)
    for i in range(3):
        model(
            "lemon",
            (0.775 + 0.046 * cos(i * 2.1), 0.51 + 0.046 * sin(i * 2.1), 0.778),
            0.069,
            i * 1.3,
        )
    for i, (x, y, z, a) in enumerate(
        [
            (-2.68, -1.32, 0.77, 1.97),
            (-2.68, 0.88, 0.79, 1.81),
            (-2.56, 0.34, 0.74, 1.48),
        ]
    ):
        obs = model(
            "throw_pillows_01",
            (x, y, z),
            0.39,
            (1.34, 0.14, a),
            "01" if i % 2 == 0 else "02",
        )
        b.context.view_layer.update()
        for pillow in obs:
            world = np.array([pillow.matrix_world @ v.co for v in pillow.data.vertices])
            pillow.location.z += 0.535 - world[:, 2].min()
            pillow.location.x += -2.89 - world[:, 0].min()
        if i != 1:
            for o in obs:
                o.data.materials.clear()
                o.data.materials.append(material("oat", (0.91, 0.78, 0.63)))
    # Folded throw follows the chaise and rolls over the front edge.
    drape = np.load("assets/throw.npz")
    cloth = mesh("Thrown wool", drape["v"].tolist(), drape["f"].tolist())
    cloth.modifiers.new("Soft", "SUBSURF").render_levels = 2
    cloth.data.materials.append(material("saffron", (0.57, 0.183, 0.035)))
    mod = cloth.modifiers.new("Turned hem", "SOLIDIFY")
    mod.thickness = 0.012
    # Glazed mug, tea and two clothbound books at the far end
    cream = material("porcelain", (0.86, 0.79, 0.68))
    ink = material("ink", (0.09, 0.1, 0.13))
    for j, (color, angle) in enumerate(
        [((0.18, 0.21, 0.19), 0.08), ((0.72, 0.33, 0.14), -0.12)]
    ):
        cover = material("binding" + str(j), color)
        for dz, mat, h in [
            (0, cover, 0.002),
            (0.013, cream, 0.011),
            (0.026, cover, 0.002),
        ]:
            shape(
                (1.065, -0.538, 0.743 + j * 0.031 + dz),
                (0.107, 0.142, h),
                mat,
                rot=(0, 0, angle),
                bevel=0.001,
            )

    def mug(x, y, z, r):
        vs = []
        fs = []
        for j, (rad, dz) in enumerate(
            [
                (0.79, 0),
                (0.94, 0.07),
                (1, 2.04),
                (0.97, 2.1),
                (0.91, 2.08),
                (0.87, 0.25),
                (0.01, 0.24),
            ]
        ):
            for i in range(64):
                a = i * pi / 32
                vs.append((x + r * rad * cos(a), y + r * rad * sin(a), z + r * dz))
                if j:
                    k = j * 64
                    l = (i + 1) % 64
                    fs.append((k + i - 64, k + l - 64, k + l, k + i))
        mesh("Stoneware", vs, fs).data.materials.append(cream)
        shape(
            (x, y, z + 1.73 * r),
            (r * 0.89, 0.001, 0),
            material("tea", (0.19, 0.08, 0.027)),
            "cylinder",
        )
        b.ops.mesh.primitive_torus_add(
            major_radius=0.61 * r,
            minor_radius=0.129 * r,
            location=(x, y - 1.09 * r, z + r),
            rotation=(0, pi / 2, 0),
        )
        b.context.object.data.materials.append(cream)

    mug(0.827, -0.535, 0.74, 0.046)
    # Fluted shades and recessed downlights above the kitchen
    shape((0, 0, 2.96), (3.5, 3, 0.05), material("apt_cream", (1, 1, 1)))
    for x in [-1.25, 0.32, 1.87]:
        shape(
            (x, 2.15, 2.896),
            (0.078, 0.011, 0),
            material("paper", (1, 0.85, 0.6)),
            "cylinder",
        )
        light("Counter", (x, 2.17, 2.81), (x, 2.72, 0.81), (1, 0.65, 0.39), 24, 0.48)
    # Night skyline behind the window, seen through the structural opening
    world = sc.world
    world.use_nodes = True
    tree = world.node_tree
    env = tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = b.data.images.load(str(Path("assets/roof.hdr").resolve()))
    bg = tree.nodes.get("Background")
    tree.links.new(env.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = 0.018
    rays = tree.nodes.new("ShaderNodeLightPath")
    strength = tree.nodes.new("ShaderNodeMath")
    strength.operation = "MULTIPLY_ADD"
    strength.inputs[1].default_value = 0.22
    strength.inputs[2].default_value = 0.008
    tree.links.new(rays.outputs[0], strength.inputs[0])
    tree.links.new(strength.outputs[0], bg.inputs[1])
    # Curtains gathered on a rail
    for offset in [-2.15, 0.22]:
        vs = []
        fs = []
        for j in range(65):
            t = j / 64
            for i in range(85):
                u = i / 84
                a = u * 10 * pi + 0.42 * sin(t * 5 + u * 2)
                vs.append(
                    (
                        -3.12
                        + 0.062 * sin(a)
                        + 0.014 * sin(2 * a)
                        + 0.024 * sin(6 * t + u),
                        offset + u * (0.43 - 0.1 * t),
                        0.035 + 2.6 * t + 0.015 * sin(a) * (1 - t),
                    )
                )
                k = j * 85 + i
                if i * j:
                    fs.append((k - 86, k - 85, k, k - 1))
        curtain = mesh("Flax linen", vs, fs)
        curtain.data.materials.append(material("oat", (0.85, 0.79, 0.71)))
    shape((-3.12, -0.77, 2.65), (0.016, 1.55, 0), ink, "cylinder", (pi / 2, 0, 0))
    # Counter backsplash, reveals and inset drawer fronts
    tile = material("glaze", (0.72, 0.71, 0.655))
    for row in range(5):
        for col in range(20):
            x = -1.61 + col * 0.24 + (row % 2) * 0.12
            shape(
                (x, 2.908, 1.004 + row * 0.123), (0.118, 0.017, 0.06), tile, bevel=0.004
            )
    for x in np.linspace(-1.5, 2.8, 8):
        for z in [0.59, 0.335]:
            shape((x, 2.222, z), (0.298, 0.002, 0.003), ink, bevel=0.001)
        for z in [0.5, 0.244]:
            shape(
                (x, 2.205, z),
                (0.121, 0.018, 0.008),
                material("brass", (0.82, 0.5, 0.17)),
            )
    shape((-2.26, 2.121, 1.38), (0.428, 0.003, 0.006), ink)
    shape((-2.0, 2.089, 1.66), (0.018, 0.025, 0.224), ink)
    # Upper cabinets and a row of bound cookbooks
    for x in [-1.48, -0.92, -0.36, 0.20]:
        shape(
            (x, 2.74, 2.07), (0.277, 0.184, 0.445), material("apt_oak", (0.3, 0.2, 0.1))
        )
        shape(
            (x, 2.541, 1.665),
            (0.089, 0.013, 0.007),
            material("brass", (0.82, 0.5, 0.17)),
        )
    for i in range(8):
        h = rng.uniform(0.09, 0.16)
        cover = material(
            "spine" + str(i),
            [
                (0.22, 0.3, 0.22),
                (0.73, 0.64, 0.43),
                (0.32, 0.11, 0.05),
                (0.12, 0.14, 0.16),
            ][i % 4],
        )
        x = -1.69 + 0.042 * i
        shape((x, 2.69, 0.94 + h), (0.02, 0.103, h), cover)
        for dz in [0.04, 0.053]:
            shape((x, 2.585, 0.94 + dz), (0.018, 0.001, 0.002), cream)
    for i in range(5):
        shape((0.91, 2.51, 0.947 + i * 0.014), (0.112, 0.005, 0), cream, "cylinder")
    mug(0.885, 2.513, 1.008, 0.044)
    # Reflected light from dining wall
    light(
        "Bounce",
        (-0.95, -1.85, 1.61),
        (-2.7, -0.51, 0.71),
        (0.85, 0.69, 0.54),
        18,
        1.52,
    )
    # Recessed stainless basin and bent brass tap
    steel = material("steel", (0.61, 0.65, 0.66))
    shader = steel.node_tree.nodes["Principled BSDF"]
    shader.inputs["Metallic"].default_value = 0.92
    shader.inputs["Roughness"].default_value = 0.23
    cutter = shape((0.23, 2.53, 1.025), (0.34, 0.208, 0.32), steel, bevel=0.052)
    cutter.hide_render = True
    cutter.display_type = "WIRE"
    for o in list(sc.objects):
        if (
            o.type == "MESH"
            and abs(o.location.x - 0.65) < 0.001
            and min(abs(o.location.z - z) for z in (0.91, 0.44)) < 0.001
        ):
            cut = o.modifiers.new("Basin recess", "BOOLEAN")
            cut.operation = "DIFFERENCE"
            cut.object = cutter

    def ring(w, h, z, r):
        return [
            (0.23 + sx * (w - r) + r * cos(a), 2.53 + sy * (h - r) + r * sin(a), z)
            for j, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)])
            for a in np.linspace(j * pi / 2, (j + 1) * pi / 2, 12)
        ]

    vs = []
    fs = []
    for j, (w, h, z, r) in enumerate(
        [
            (0.36, 0.226, 0.941, 0.06),
            (0.353, 0.223, 0.946, 0.059),
            (0.328, 0.197, 0.946, 0.053),
            (0.32, 0.19, 0.937, 0.05),
            (0.312, 0.182, 0.789, 0.05),
            (0.30, 0.17, 0.77, 0.046),
            (0.276, 0.146, 0.761, 0.042),
            (0.043, 0.043, 0.76, 0.042),
        ]
    ):
        vs += ring(w, h, z, r)
        if j:
            for k in range(48):
                v = 48 * j + k
                u = 48 * j + (k + 1) % 48
                fs.append((v - 48, u - 48, u, v))
    mesh("Sink", vs, fs).data.materials.append(steel)
    shape((0.23, 2.53, 0.76), (0.046, 0.003, 0), ink, "cylinder")
    for i in range(8):
        a = i * pi / 4
        shape(
            (0.23 + 0.02 * cos(a), 2.53 + 0.02 * sin(a), 0.764),
            (0.022, 0.002, 0.001),
            steel,
            rot=(0, 0, a),
        )
    path = b.data.curves.new("Gooseneck", "CURVE")
    path.dimensions = "3D"
    path.bevel_depth = 0.015
    path.bevel_resolution = 5
    pipe = path.splines.new("POLY")
    pts = (
        [(0.23, 2.81, 0.94)]
        + [
            (0.23, 2.675 + 0.135 * cos(a), 1.195 + 0.135 * sin(a))
            for a in np.linspace(0, pi, 49)
        ]
        + [(0.23, 2.54, 1.15)]
    )
    pipe.points.add(len(pts) - 1)
    for point, xyz in zip(pipe.points, pts):
        point.co = (*xyz, 1)
    path.materials.append(material("brass", (0.79, 0.55, 0.32)))
    sc.collection.objects.link(b.data.objects.new("Tap", path))
    shape((0.23, 2.81, 1.005), (0.028, 0.068, 0), steel, "cylinder")
    shape((0.23, 2.54, 1.155), (0.019, 0.028, 0), steel, "cylinder")

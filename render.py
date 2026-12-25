"""Cycles presentation renderer for record.py exports. All poses come from MuJoCo."""

import json
import math
import os
import sys
from pathlib import Path

import bpy as b
import numpy as np
from mathutils import Matrix, Vector

b.ops.wm.read_factory_settings(use_empty=True)
sc = b.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = int(os.getenv("SPP", "12"))
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 5
sc.cycles.sample_clamp_indirect = 4
sc.render.use_persistent_data = True
sc.render.resolution_x = int(os.getenv("WIDTH", "960"))
sc.render.resolution_y = sc.render.resolution_x * 9 // 16
sc.render.resolution_percentage = 100
sc.view_settings.look = "AgX - High Contrast"
sc.view_settings.exposure = -0.55
if os.getenv("GPU"):
    pref = b.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = "METAL"
    pref.refresh_devices()
    for device in pref.devices:
        device.use = device.type == "METAL"
    sc.cycles.device = "GPU"
sc.world = b.data.worlds.new("Evening")
sc.world.color = (0.055, 0.07, 0.11)
motion = np.load("outputs/motion.npz")
P, A = motion["p"], motion["A"]
geo = np.load("outputs/meshes.npz")
items = json.loads(Path("outputs/scene.json").read_text())
materials = {}


def material(name, rgb):
    key = name or str(rgb)
    if key in materials:
        return materials[key]
    mat = b.data.materials.new(key)
    materials[key] = mat
    mat.use_nodes = True
    tree = mat.node_tree

    def node(kind):
        return tree.nodes.new("ShaderNode" + kind)

    def link(a, x, d, y):
        tree.links.new(a.outputs[x], d.inputs[y])

    bs = tree.nodes.get("Principled BSDF")

    def setv(k, v):
        bs.inputs[k].default_value = v

    setv("Base Color", (*[v**2.2 for v in rgb], 1))
    setv("Roughness", 0.34 if "photo" in name or "gripper" in name else 0.57)
    if name in ("brass", "connector_silver"):
        setv("Metallic", 0.85)
    if name in ("glass", "paper"):
        setv(
            "Emission Color",
            (1, 0.52, 0.18, 1) if name == "paper" else (0.48, 0.67, 1, 1),
        )
        setv("Emission Strength", 3.8 if name == "paper" else 1.8)
    cloth = name in ("night", "rust", "oat", "linen", "wool", "wine", "saffron")
    if cloth:
        setv("Sheen Weight", 0.13)
        setv("Roughness", 0.92)
        setv("Specular IOR Level", 0.14)
    files = {
        "parquet": "herringbone_parquet",
        "apt_oak": "american_walnut_veneer",
        "linen": "denim_fabric",
    }
    uv = node("TexCoord")
    vec = node("VectorMath")
    vec.operation = "SCALE"
    vec.inputs["Scale"].default_value = {
        "parquet": 0.34,
        "apt_oak": 0.65,
        "linen": 1,
    }.get(name, 1)
    link(uv, "Object", vec, 0)
    if cloth and name != "linen":
        fleck = node("TexNoise")
        fleck.inputs["Scale"].default_value = 270
        link(uv, "Object", fleck, "Vector")
        tint = node("ValToRGB")
        for stop, mult in zip(tint.color_ramp.elements, (0.16, 1.85)):
            stop.color = (*[v**2.2 * mult for v in rgb], 1)
        link(fleck, 0, tint, 0)
        link(tint, 0, bs, "Base Color")
    if name in files:
        tex = node("TexImage")
        tex.image = b.data.images.load(
            str(Path("assets", files[name] + ".jpg").resolve())
        )
        tex.projection = "BOX"
        tex.extension = "REPEAT"
        link(vec, 0, tex, 0)
        link(tex, 0, bs, "Base Color")
        setv("Roughness", 0.37 if not cloth else 0.8)
    if cloth or name in files or name == "apt_cream":
        noise = node("TexNoise")
        noise.inputs["Scale"].default_value = 530 if cloth else 170
        link(uv, "Object", noise, "Vector")
        bump = node("Bump")
        bump.inputs["Strength"].default_value = 0.45 if cloth else 0.19
        bump.inputs["Distance"].default_value = 0.0018 if cloth else 0.0007
        link(noise if cloth or name not in files else tex, 0, bump, "Height")
        link(bump, 0, bs, "Normal")
    return mat


def mesh(name, verts, faces, smooth=True):
    data = b.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    if smooth:
        data.polygons.foreach_set("use_smooth", np.ones(len(data.polygons), dtype=bool))
    o = b.data.objects.new(name, data)
    sc.collection.objects.link(o)
    return o


def primitive(kind, size):
    x, y, z = size
    if kind == "box" or kind == "plane":
        if kind == "plane":
            z = 0.01
        return mesh(
            "Joinery",
            [(a * x, c * y, d * z) for a in (-1, 1) for c in (-1, 1) for d in (-1, 1)],
            [
                (0, 1, 3, 2),
                (4, 6, 7, 5),
                (0, 4, 5, 1),
                (2, 3, 7, 6),
                (0, 2, 6, 4),
                (1, 5, 7, 3),
            ],
            False,
        )
    if kind == "ellipsoid":
        b.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8)
        o = b.context.object
        for v in o.data.vertices:
            a, c, d = v.co
            v.co = (x * a, y * c, z * d + 0.045 * a * a - 0.035 * abs(c))
    else:
        b.ops.mesh.primitive_cylinder_add(vertices=48, radius=x, depth=2 * y)
        o = b.context.object
    return o


def pose(o, p, R):
    T = Matrix(R.reshape(3, 3).tolist()).to_4x4()
    T.translation = Vector(p)
    o.matrix_world = T


dynamic = {}
for i, n, k, mat, rgb, size, mid, body in items:
    x, y, z = P[0, i]
    if abs(x - 0.23) < 0.001 and mat in ("ink", "brass"):
        continue
    if mat == "oat" and z == 1.34:
        continue
    if n.startswith("pillow") or mat == "glass":
        continue
    if x < -3.3 and (size[1] > 2.9 or (y < 0.1 and size[1] > 1 and z > 1)):
        continue
    if -3.34 < x < -3.28 and y > 0.6 and z > 1:
        continue
    if (
        k == "capsule"
        or k == "ellipsoid"
        or (mat in ("ink", "apt_clay") and k == "cylinder" and x > -2.5 and x < 0)
    ):
        continue
    if k == "mesh":
        o = mesh(n, geo[f"v{mid}"].tolist(), geo[f"f{mid}"].tolist())
    else:
        o = primitive(k, size)
        if k in ("box", "cylinder"):
            bev = o.modifiers.new("Soft edges", "BEVEL")
            bev.width = min(0.006, min(size[:2]) * 0.21)
            bev.segments = 3
            if mat == "night" or n.startswith("pillow"):
                bev.width = min(0.098, min(size) * 0.82)
                bev.segments = 7
            if n.startswith(("seat", "back", "pillow")):
                for poly in o.data.polygons:
                    poly.use_smooth = True
                sub = o.modifiers.new("Down", "SUBSURF")
                sub.render_levels = 3
                texture = b.data.textures.new("Creases", "CLOUDS")
                texture.noise_scale = 0.09
                disp = o.modifiers.new("Uneven stuffing", "DISPLACE")
                disp.texture = texture
                disp.strength = 0.006
            else:
                o.modifiers.new("Normals", "WEIGHTED_NORMAL")
    o.data.materials.append(material(mat, rgb))
    pose(o, P[0, i], A[0, i])
    if k == "plane":
        o.location.z -= 0.01
    if body:
        dynamic[i] = o


def light(name, p, target, color, power, size):
    data = b.data.lights.new(name, "AREA" if target else "POINT")
    data.energy = power
    data.color = color
    obj = b.data.objects.new(name, data)
    sc.collection.objects.link(obj)
    obj.location = p
    if target:
        data.shape = "DISK"
        data.size = size
        obj.rotation_euler = (
            (Vector(target) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
        )
    else:
        data.shadow_soft_size = size


light("Window", (-3.16, -0.76, 1.8), (0, 0, 0.7), (0.47, 0.64, 1), 66, 1.8)
light("Softbox", (1.4, -2.7, 2.2), (0.2, 0, 0.7), (0.7, 0.79, 1), 44, 1.6)
light("Dining", (1.6, 2.2, 2.55), (0.3, 0.3, 0.7), (1, 0.53, 0.24), 38, 1.05)
light("Lantern", (-2.25, 1.54, 1.35), None, (1, 0.42, 0.15), 42, 0.32)
light("Wall", (-2.7, 1.36, 1.39), (-3.4, 1.36, 1.35), (1, 0.49, 0.23), 32, 0.8)
from interior import decorate

decorate(sc, material, mesh, primitive, light)
# Cut opening in the wall at the MJCF window
for y, z, w, h in [
    (-2.4, 1.45, 0.6, 1.45),
    (1.6, 1.45, 1.4, 1.45),
    (-0.8, 0.445, 1, 0.445),
    (-0.8, 2.69, 1, 0.2),
]:
    o = primitive("box", (0.07, w, h))
    o.location = (-3.5, y, z)
    o.data.materials.append(material("apt_cream", (0.93, 0.89, 0.81)))
cam = b.data.cameras.new("Lens")
obj = b.data.objects.new("Camera", cam)
sc.collection.objects.link(obj)
sc.camera = obj
cam.sensor_fit = "VERTICAL"
cam.dof.use_dof = True
cam.dof.aperture_fstop = 4.5


def render(frame, view, output=None):
    for i, o in dynamic.items():
        pose(o, P[frame, i], A[frame, i])
    pose(obj, motion["camera"][min(1, view)], motion["axes"][min(1, view)])
    cam.lens = (
        0.5
        * cam.sensor_height
        / math.tan(math.radians(motion["fovy"][min(1, view)] / 2))
    )
    cam.dof.focus_distance = (obj.location - Vector((0.64, -0.24, 0.82))).length
    if view >= 2:
        pos, target, lens = [
            ((0.08, -1.55, 1.17), (-2.66, -0.25, 0.98), 31),
            ((-1.42, -1.28, 0.93), (-2.72, -0.17, 0.68), 49),
            ((2.58, -2.48, 1.45), (-0.45, 0.14, 1.11), 26),
            ((1.7, -0.85, 1.04), (0.69, -0.12, 0.843), 51),
            ((1.26, -0.67, 1.39), (-0.8, 2.45, 1.22), 28),
        ][view - 2]
        obj.location = pos
        obj.rotation_euler = (
            (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        )
        cam.lens = lens * cam.sensor_height / 20.25
        cam.dof.focus_distance = (Vector(target) - Vector(pos)).length
    if os.getenv("TOUR"):
        # Keep the camera moving at the edit. The second shot follows the actual lift.
        if frame < 200:
            t = frame / 47
            pos = Vector((0.28, -1.86 + 0.66 * t, 1.09 + 0.09 * t))
            target = Vector((-2.68, -0.44 + 0.43 * t, 0.92))
            cam.lens = 34
        else:
            t = (frame - 296) / 177
            pos = Vector((2.33 + 0.34 * t, -2.66 + 0.6 * t, 1.4 + 0.12 * t))
            target = Vector((-0.54 + 0.41 * t, 0.06, 1.045))
            cam.lens = 31
        obj.location = pos
        obj.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
        cam.dof.focus_distance = (target - pos).length
    if os.getenv("PACK"):
        sc.render.fps = 50
        sc.frame_end = len(P)
        for idx, o in dynamic.items():
            o.rotation_mode = "QUATERNION"
            prev = None
            for t in range(len(P)):
                quat = Matrix(A[t, idx].reshape(3, 3).tolist()).to_quaternion()
                if prev is not None and prev.dot(quat) < 0:
                    quat.negate()
                o.rotation_quaternion = quat
                prev = quat
                o.location = P[t, idx]
                for channel in ("location", "rotation_quaternion"):
                    o.keyframe_insert(channel, frame=t + 1)
        sc.frame_set(frame + 1)
        for screen in b.data.screens:
            for area in screen.areas:
                if area.type == "VIEW_3D":
                    area.spaces.active.region_3d.view_perspective = "CAMERA"
                    area.spaces.active.overlay.show_overlays = False
                    area.spaces.active.shading.color_type = "MATERIAL"
        b.ops.file.pack_all()
        sc.render.filepath = "//frames/"
        b.ops.wm.save_as_mainfile(
            filepath=str(Path("outputs/Habitat.blend").resolve()), compress=True
        )
        return
    sc.render.filepath = str(
        Path(output or f"outputs/v{view}-{frame:04d}.png").resolve()
    )
    b.ops.render.render(write_still=True)


if os.getenv("TOUR"):
    sequence = list(range(48)) + [round(296 + i * 50 / 24) for i in range(86)]
    for index, frame in enumerate(sequence):
        render(frame, 4, f"outputs/tour/{index:04d}.png")
else:
    for frame in map(int, sys.argv[1:] or [370]):
        for view in map(int, os.getenv("VIEWS", "4").split(",")):
            render(frame, view)

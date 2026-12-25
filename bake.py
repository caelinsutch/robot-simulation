"""Export the evaluated static furnishings for MuJoCo's free camera."""

import json
from collections import defaultdict
from pathlib import Path

import bpy as b
import numpy as np

root = Path("assets/live").resolve()
root.mkdir(exist_ok=True)
b.ops.wm.open_mainfile(filepath=str(Path("outputs/Habitat.blend").resolve()))
groups = defaultdict(list)


# Separate each moving object while keeping the original world-coordinate
# vertices for the daylight transport bake.
def owner(obj, mat, pos):
    if "cabinet" in obj:
        return obj["cabinet"]
    x, y, z = pos
    if mat == "night" and abs(z - 0.445) < 0.01:
        return "seat" + str(round((y + 1.14) / 0.89))
    if mat == "night" and abs(z - 0.747) < 0.01:
        return "back" + str(round((y + 1.14) / 0.89))
    if obj.name.startswith("throw_pillows"):
        return "pillow" + str(0 if y < 0 else 1 if y < 0.6 else 2)
    if mat == "saffron":
        return "throw"
    if mat.startswith("lemon"):
        return mat
    if mat == "potted_plant_04":
        return "succulent"
    if mat == "wooden_bowl_01":
        return "bowl"
    if mat in ("porcelain", "tea", "binding0", "binding1") and y < -0.3:
        if x < 0.95:
            return "cup"
        return "book0" if z < 0.771 else "book1"
    if mat == "porcelain" and 0.905 < x < 0.915 and y > 2 and z < 1.006:
        return "plate" + str(round((z - 0.947) / 0.014))
    if mat in ("porcelain", "tea") and 0.8 < x < 0.94 and y > 2 and z > 1.015:
        return "counter_cup"
    if mat.startswith("ceramic_vase"):
        return mat
    if mat == "wicker_basket_01":
        return "basket"
    return ""


import backsplash
import bindings
import timber
import tray
from appliances import export
from joinery import parts
from lived_in import porcelain

# Remove the packed scene's solid cabinets, decorative grooves and pulls.
for obj in list(b.context.scene.objects):
    if obj.name.startswith("Joinery.") and int(obj.name.split(".")[1]) in {
        8,
        *range(50, 66),
        *range(187, 219),
        *range(221, 229),
    }:
        b.data.objects.remove(obj, do_unlink=True)
for tag, material, p, size in parts()[1]:
    b.ops.mesh.primitive_cube_add(location=p)
    obj = b.context.object
    obj["cabinet"] = tag
    for v in obj.data.vertices:
        v.co = tuple(np.array(v.co) * size)
    obj.data.materials.append(b.data.materials[material])
    bevel = obj.modifiers.new("Eased edges", "BEVEL")
    bevel.width = min(0.003, min(size) * 0.55)
    bevel.segments = 3
for obj in b.context.scene.objects:
    if (
        obj.type == "MESH"
        and obj.active_material
        and obj.active_material.name == "night"
    ) and (abs(obj.location.z - 0.445) < 0.01 or abs(obj.location.z - 0.747) < 0.01):
        detail = obj.modifiers.new("Pressure surface", "SUBSURF")
        detail.subdivision_type = "SIMPLE"
        detail.levels = 2
deps = b.context.evaluated_depsgraph_get()
for src in b.context.scene.objects:
    if src.animation_data or src.hide_render or src.type not in ("MESH", "CURVE"):
        continue
    o = src.evaluated_get(deps)
    data = o.to_mesh()
    data.calc_loop_triangles()
    M = np.array(o.matrix_world)
    pts = np.array([v.co[:] for v in data.vertices])
    world = pts @ M[:3, :3].T + M[:3, 3]
    # The packed blend has low proxy walls on the two camera sides.
    if abs(o.location.z - 0.18) < 0.001 and (
        abs(o.location.x - 3.5) < 0.001 or abs(o.location.y + 3) < 0.001
    ):
        o.to_mesh_clear()
        continue
    # Seat the ceiling against the 2.90 m wall to seal the daylight gap.
    if abs(o.location.z - 2.96) < 0.001:
        world[:, 2] -= 0.012
    for i, mat in enumerate(data.materials):
        if not mat or mat.name in ("parquet", "linen"):
            continue
        # Older packed scenes have three black discs inside the plate stack.
        if (
            mat.name == "ink"
            and np.allclose(world.mean(0)[:2], [0.91, 2.51], atol=0.005)
            and 0.94 < world.mean(0)[2] < 0.99
        ):
            continue
        faces = [tri for tri in data.loop_triangles if tri.material_index == i]
        if not faces:
            continue
        idx = np.array([tri.vertices[:] for tri in faces]).ravel()
        xyz = world[idx]
        if data.uv_layers.active and "cabinet" not in o:
            loops = np.array([tri.loops[:] for tri in faces]).ravel()
            uv = np.array([v.uv[:] for v in data.uv_layers.active.data])[loops]
        else:
            normals = np.abs([tri.normal[:] for tri in faces])
            uv = np.empty((len(idx), 2))
            for axis in range(3):
                mask = np.repeat(normals.argmax(1) == axis, 3)
                uv[mask] = pts[idx[mask]][:, [k for k in range(3) if k != axis]] * 0.65
        uv[:, 1] = 1 - uv[:, 1]
        groups[mat, owner(o, mat.name, (world.min(0) + world.max(0)) / 2)].append(
            np.c_[xyz, uv].astype("f")
        )
    o.to_mesh_clear()


# Turned steel details on the live basin, in metres. Keep these in the
# existing steel batch so all previously exported owner indices stay stable.
def turn(center, profile, sides=72):
    angle = np.arange(sides) * 2 * np.pi / sides
    rings = np.array(
        [
            np.stack(
                [radius * np.cos(angle), radius * np.sin(angle), np.full(sides, z)],
                axis=1,
            )
            for radius, z in profile
        ]
    )
    loops = np.arange(sides * (len(profile) - 1)).reshape(-1, sides)
    nxt = np.roll(loops, -1, axis=1)
    faces = np.stack(
        (loops, nxt, nxt + sides, loops, nxt + sides, loops + sides), axis=-1
    )
    points = rings.reshape(-1, 3)[faces.ravel()] + center
    groups[next(k for k in groups if k[0].name == "steel" and not k[1])].append(
        np.c_[points, points[:, :2]].astype("f")
    )


turn(
    (0.23, 2.53, 0.761),
    [
        (0.054, -0.002),
        (0.054, 0),
        (0.052, 0.0015),
        (0.048, 0.002),
        (0.047, 0.0014),
        (0.046, 0.002),
        (0.041, 0.002),
        (0.039, 0.001),
        (0.036, -0.002),
    ],
)
turn(
    (0.23, 2.53, 0.764),
    [(0.011, -0.002), (0.011, 0.001), (0.009, 0.003), (0.001, 0.003)],
)
turn(
    (0.23, 2.81, 0.94),
    [(0.043, 0), (0.043, 0.004), (0.041, 0.006), (0.032, 0.007), (0.028, 0.011)],
)
turn((0.23, 2.54, 1.13), [(0.019, 0), (0.020, 0.001), (0.020, 0.007), (0.019, 0.008)])
for i in range(3):
    turn(
        (0.23, 2.54, 1.14 + i * 0.004), [(0.019, 0), (0.0197, 0.0006), (0.019, 0.0012)]
    )


def casing(material, center, half, radius=0.002):
    """A short length of profiled stock, merged into its static material."""
    import bmesh

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    for vertex in bm.verts:
        vertex.co = tuple(np.array(vertex.co) * half)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=radius, segments=3, affect="EDGES")
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    pts = np.array([tuple(v.co) for face in bm.faces for v in face.verts]) + center
    bm.free()
    key = next(key for key in groups if key[0].name == material and not key[1])
    groups[key].append(np.c_[pts, pts[:, 1:]].astype("f"))


# Line the exposed gap between the painted face frame and the plaster.
for side in (-1, 1):
    y = -0.8 + 0.986 * side
    casing("trim", (-3.4, y, 1.69), (0.137, 0.015, 0.8))
    casing("trim", (-3.255, y, 1.69), (0.018, 0.035, 0.824), 0.004)
    casing("trim", (-3.39, -0.8, 1.69 + 0.789 * side), (0.134, 0.974, 0.012))
    casing("trim", (-3.251, -0.8, 1.69 + 0.792 * side), (0.014, 0.987, 0.026), 0.004)

# Stepped glazing beads and narrow dark rubber seals in each of the four lights.
for y0, y1 in [(-1.75, -0.825), (-0.775, 0.15)]:
    for z0, z1 in [(0.925, 1.677), (1.723, 2.455)]:
        for x, lip, mat in [(-3.289, 0.013, "trim"), (-3.31, 0.018, "ink")]:
            for y in (y0 + lip / 2, y1 - lip / 2):
                casing(mat, (x, y, (z0 + z1) / 2), (0.009, lip / 2, (z1 - z0) / 2))
            for z in (z0 + lip / 2, z1 - lip / 2):
                casing(mat, (x, (y0 + y1) / 2, z), (0.009, (y1 - y0) / 2, lip / 2))
# Meeting rail and a small brass sash fastener.
casing("trim", (-3.242, -0.8, 1.689), (0.014, 0.988, 0.014), 0.005)
casing("trim", (-3.246, -0.8, 2.08), (0.008, 0.013, 0.356))
casing("trim", (-3.246, -0.8, 1.30), (0.008, 0.013, 0.374))
casing("brass", (-3.217, -0.8, 1.694), (0.012, 0.053, 0.016), 0.004)
casing("brass", (-3.198, -0.8, 1.701), (0.011, 0.014, 0.016), 0.008)
casing("brass", (-3.182, -0.768, 1.709), (0.008, 0.042, 0.008), 0.006)
casing("brass", (-3.18, -0.727, 1.709), (0.011, 0.012, 0.012), 0.009)


# Finish the two cutaway elevations. These are full-height in physics too.
casing("apt_cream", (3.50, 0, 1.45), (0.05, 3, 1.45))
casing("apt_cream", (0, -3, 1.45), (3.5, 0.05, 1.45))
for z, h, depth in [
    (0.073, 0.073, 0.024),
    (0.154, 0.009, 0.031),
    (2.67, 0.014, 0.019),
    (2.80, 0.06, 0.035),
    (2.865, 0.035, 0.057),
]:
    casing("trim", (0, -2.95 + depth, z), (3.45, depth, h), 0.004)
    for a, end in [(-2.95, 0.34), (1.44, 2.93)] if z < 1 else [(-2.95, 2.93)]:
        casing(
            "trim", (3.45 - depth, (a + end) / 2, z), (depth, (end - a) / 2, h), 0.004
        )
# Painted wall panels below the chair rail.
for wall in range(2):

    def molding(u, z, w, h, wall=wall):
        if wall:
            casing("trim", (3.442, u, z), (0.009, w, h), 0.003)
        else:
            casing("trim", (u, -2.942, z), (w, 0.009, h), 0.003)

    for left, right, n in (
        [(-2.95, 0.34, 3), (1.44, 2.93, 2)] if wall else [(-3.43, 3.45, 6)]
    ):
        molding((left + right) / 2, 0.977, (right - left) / 2, 0.024)
        width = (right - left) / n
        for i in range(n):
            mid = left + width * (i + 0.5)
            for sign in (-1, 1):
                molding(mid, 0.552 + sign * 0.302, width / 2 - 0.06, 0.012)
                molding(mid + sign * (width / 2 - 0.072), 0.552, 0.012, 0.294)
# Fixed entry door with a reveal, three inset panels, hinges and lever.
casing("ink", (3.434, 0.89, 1.075), (0.018, 0.482, 1.075))
casing("apt_sage", (3.414, 0.89, 1.074), (0.018, 0.475, 1.064), 0.004)
for side in (-1, 1):
    casing("trim", (3.417, 0.89 + 0.514 * side, 1.11), (0.034, 0.037, 1.11), 0.004)
    casing("trim", (3.38, 0.89 + 0.514 * side, 1.11), (0.006, 0.021, 1.11))
casing("trim", (3.417, 0.89, 2.185), (0.034, 0.48, 0.035), 0.004)
for a, end in [(0.15, 0.8), (0.93, 1.15), (1.28, 2.03)]:
    for side in (-1, 1):
        casing(
            "apt_sage",
            (3.389, 0.89 + 0.352 * side, (a + end) * 0.5),
            (0.009, 0.015, (end - a) * 0.5),
            0.004,
        )
        casing(
            "apt_sage",
            (3.389, 0.89, a if side < 0 else end),
            (0.009, 0.34, 0.015),
            0.004,
        )
for z in (0.28, 1.08, 1.87):
    casing("brass", (3.392, 1.369, z), (0.012, 0.009, 0.044), 0.007)
casing("brass", (3.388, 0.488, 1.02), (0.012, 0.024, 0.088), 0.007)
casing("brass", (3.356, 0.488, 1.061), (0.026, 0.015, 0.015), 0.009)
casing("brass", (3.327, 0.54, 1.061), (0.013, 0.066, 0.012), 0.01)
casing("ink", (3.373, 0.488, 0.982), (0.004, 0.005, 0.012), 0.003)


manifest = []
owners = []
for i, ((mat, tag), chunks) in enumerate(groups.items()):
    owners.append(tag)
    vals = (
        porcelain(int(tag[-1])) if tag.startswith("plate") else np.concatenate(chunks)
    )
    unique, inv = np.unique(vals, axis=0, return_inverse=True)
    xyz = unique[:, :3].copy()
    tex = unique[:, 3:].copy()
    if np.any(np.ptp(xyz, axis=0) < 0.0001):
        # A shallow back makes the convex hull well-defined for flat artwork.
        pt = xyz.mean(0)
        pt[np.argmin(np.ptp(xyz, axis=0))] -= 0.002
        xyz = np.vstack((xyz, pt))
        tex = np.vstack((tex, tex[0]))
    with (root / f"{i}.msh").open("wb") as f:
        np.array([len(xyz), 0, len(tex), len(inv) // 3], dtype="i").tofile(f)
        xyz.astype("f").tofile(f)
        tex.astype("f").tofile(f)
        inv.astype("i").tofile(f)
    bs = mat.node_tree.nodes.get("Principled BSDF")
    color = bs.inputs["Base Color"]
    rgb = [c ** (1 / 2.2) for c in color.default_value[:3]]
    image = None
    if color.links and color.links[0].from_node.type == "TEX_IMAGE":
        img = color.links[0].from_node.image
        image = img.name.split(".")[0] + ".png"
        img.file_format = "PNG"
        img.save(filepath=str(root / image))
        rgb = [1, 1, 1]
    rgb = {"night": [0.32, 0.405, 0.48], "saffron": [0.73, 0.365, 0.155]}.get(
        mat.name, rgb
    )
    manifest.append([mat.name, rgb, image])
(root / "owners.json").write_text(json.dumps(owners))
(root / "index.json").write_text(json.dumps(manifest))
# Convert packed JPEGs to PNG for the native texture loader on macOS.
import subprocess

for path in root.glob("*.png"):
    if path.read_bytes()[:2] == b"\xff\xd8":
        subprocess.run(
            [
                "sips",
                "-s",
                "format",
                "png",
                "-Z",
                "1024",
                str(path),
                "--out",
                str(path),
            ],
            check=True,
        )

export(root)
timber.export(root)
bindings.export(root)
backsplash.export(root)

tray.export(root)

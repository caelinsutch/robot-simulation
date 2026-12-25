"""Orbitable GPU renderer for the compiled MuJoCo apartment."""

import argparse
import json
import time
from pathlib import Path

import glfw
import moderngl as gl
import numpy as np
from PIL import Image

import backsplash
import curtains
import entry
import foliage
import hand_light
import humanoids
import landing_light
import mixer
import steel_sink
import wall_controls
from appliances import CANS, JARS, JOINTS, MATERIALS
from arms import LABELS, ROBOTS, gather, reach
from backsplash import LAMPS, STRIPS
from cushions import compress, drop
from drying import MAX_MARKS
from edge_finish import load_edges
from expert import motion
from faucet import TRAVEL
from furnishing import CENTERS, COLS, FOAM_COUNT, ROWS
from hardwood import rounded_block
from joinery import pull
from lived_in import LEVELS
from robot_finish import load_surfaces
from run import Apartment
from runoff import FILM
from sink_runoff import NX as BASIN_WIDTH
from sink_runoff import NY as BASIN_HEIGHT
from skylight import RADIANCE, WindowShadow
from skylight import SIZE as SKY_SIZE
from transport import LightTransfer
from wicking import SIZE as WICK_SIZE
from wicking import spill

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / "assets/live"
CURTAIN_MATERIAL = next(
    f"interior_{i}"
    for i, ((name, *_), owner) in enumerate(
        zip(
            json.loads((LIVE / "index.json").read_text()),
            json.loads((LIVE / "owners.json").read_text()),
        )
    )
    if name == "oat" and not owner
)
WOVEN_SURFACES = {
    f"interior_{i}": name
    for i, (name, *_) in enumerate(json.loads((LIVE / "index.json").read_text()))
    if name in ("rug", "wool", "wicker_basket_01")
}
SOFA_PANELS = {
    f"interior_{i}": int(owner[-1]) + (3 if owner.startswith("back") else 0)
    for i, owner in enumerate(json.loads((LIVE / "owners.json").read_text()))
    if owner.startswith(("seat", "back"))
}
SENSORS = {
    "head": "head_camera_left_optical_center_frame",
    "wrist": "right_gripper_camera_frame",
    "head_right": "head_camera_right_optical_center_frame",
    "wrist_left": "left_gripper_camera_frame",
}


def sensors(robot):
    if robot in humanoids.SENSORS:
        return humanoids.SENSORS[robot]
    return SENSORS if robot == "taku" else {"bench": "bench_cam", "wrist": "wrist_cam"}


VIEWS = [
    ((2.58, -2.48, 1.45), (-0.45, 0.14, 1.11), 26),
    ((0.08, -1.55, 1.17), (-2.66, -0.25, 0.98), 31),
    ((1.26, -0.67, 1.39), (-0.8, 2.45, 1.22), 28),
    ((1.7, -0.85, 1.04), (0.69, -0.12, 0.843), 51),
    ((0.25, 0.57, 1.47), (-0.23, 2.49, 1.28), 17),
    ((-0.88, -1.2, 1.22), (-2.4, -0.54, 0.67), 32),
    ((0.31, -1.12, 1.25), (0.935, -0.23, 0.92), 38),
    ((0.10, -1.52, 1.36), (0.89, -0.23, 1.0), 34),
    ((1.865,-2.05,1.39),(.38,-.07,.88),26),
]


def unit(x):
    return x / np.linalg.norm(x)


def matrix(m):
    return np.ascontiguousarray(m.T, "f").tobytes()


def lens(eye, target, tan, aspect, near=0.025, far=25):
    f = unit(np.subtract(target, eye))
    right = unit(np.cross(f, [0, 0, 1]))
    up = np.cross(right, f)
    return projection(eye, right, up, f, tan, aspect, near, far)


def projection(eye, right, up, f, tan, aspect, near, far):
    view = np.eye(4)
    view[:3, :3] = [right, up, -f]
    view[:3, 3] = -view[:3, :3] @ eye
    proj = np.array(
        [
            [1 / (tan * aspect), 0, 0, 0],
            [0, 1 / tan, 0, 0],
            [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
            [0, 0, -1, 0],
        ]
    )
    return proj @ view, np.column_stack([right * tan * aspect, up * tan, f])


PANE_X = -3.32
PANE_CORNERS = np.array(
    [[PANE_X, y, z, 1.0] for y in (-1.8, 0.2) for z in (0.89, 2.49)]
)


def glass_camera(eye, vp):
    """Off-axis view of the apartment through a mirror of the entrance pupil."""
    clip = PANE_CORNERS @ vp.T
    if (
        eye[0] <= PANE_X + 0.005
        or np.any(np.all(abs(clip[:, 3:4]) < clip[:, :3], axis=0))
        or np.any(np.all(clip[:, :3] < -abs(clip[:, 3:4]), axis=0))
        or max(clip[:, 3]) <= 0
    ):
        return None
    distance = eye[0] - PANE_X
    source = np.array([PANE_X - distance, *eye[1:]])
    # At the pane, map world y and z directly into [-1,1]. Scale the
    # projected rectangle with distance from the reflected eye beyond it.
    near = distance + 0.002
    far = distance + 10.0
    m = np.zeros((4, 4))
    m[3] = [1, 0, 0, -source[0]]
    m[0] = [0, distance, 0, -distance * eye[1]]
    m[1] = [0, 0, distance / 0.8, -distance * eye[2] / 0.8]
    m[0] += (eye[1] + 0.8) * m[3]
    m[1] += (eye[2] - 1.69) / 0.8 * m[3]
    m[2] = m[3] * (far + near) / (far - near)
    m[2, 3] -= 2 * far * near / (far - near)
    return source, m


HOB_CORNERS = np.array([[x, y, 0.964, 1.0] for x in (1.74, 2.72) for y in (2.28, 2.80)])


TABLE_CORNERS = np.array(
    [[x, y, 0.74, 1.0] for x in (0.54, 1.28) for y in (-0.78, 0.78)]
)

STONE_CORNERS = np.array(
    [[x, y, 0.94, 1.0] for x in (-1.85, 3.15) for y in (2.22, 2.94)]
)

FLOOR_CORNERS = np.array([[x, y, 0.0, 1.0] for x in (-3.5, 3.5) for y in (-3.0, 3.0)])


def hob_camera(eye, vp):
    return horizontal_camera(eye, vp, HOB_CORNERS)


def horizontal_camera(eye, vp, corners, clip_gap=0.0004):
    """Reflect the pupil through a horizontal rectangle. Clip below the plane."""
    z = corners[0, 2]
    clip = corners @ vp.T
    if (
        eye[2] <= z + 0.005
        or np.any(np.all(clip[:, :3] > clip[:, 3:], axis=0))
        or np.any(np.all(clip[:, :3] < -clip[:, 3:], axis=0))
    ):
        return None
    distance = eye[2] - z
    source = eye.copy()
    source[2] = z - distance
    near, far = distance + clip_gap, distance + 9.0
    m = np.zeros((4, 4))
    m[3] = [0, 0, 1, -source[2]]
    for i in range(2):
        center = corners[:, i].mean()
        span = np.ptp(corners[:, i]) * 0.5
        m[i, i] = distance / span
        m[i, 3] = -distance * source[i] / span
        m[i] += (eye[i] - center) / span * m[3]
    m[2] = m[3] * (far + near) / (far - near)
    m[2, 3] -= 2 * near * far / (far - near)
    return source, m


TILE_CORNERS = np.array(
    [
        [x, backsplash.FACE, z, 1.0]
        for x in (backsplash.LEFT, backsplash.RIGHT)
        for z in (backsplash.FOOT, backsplash.HEAD)
    ]
)
# Express the tile plane in horizontal-camera coordinates (x,z,-y).
TILE_FRAME = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])


def tile_camera(eye, vp):
    view = horizontal_camera(
        TILE_FRAME[:3, :3] @ eye,
        vp @ TILE_FRAME.T,
        TILE_CORNERS @ TILE_FRAME.T,
        clip_gap=0.0012,
    )
    if view is None:
        return None
    source, m = view
    return TILE_FRAME[:3, :3].T @ source, m @ TILE_FRAME


class Camera:
    def __init__(self, index=0, room=None):
        self.room = room
        self.daylight = True
        self.indirect = True
        self._task_lights = None
        self.local_bounce = True
        self.world_bounce = True
        self.preset(index)

    @property
    def task_lights(self):
        if self.room is not None:
            return self.room.task_lights
        return True if self._task_lights is None else self._task_lights

    @task_lights.setter
    def task_lights(self, on):
        if self.room is None:
            self._task_lights = bool(on)
        else:
            self.room.task_lights = bool(on)

    def preset(self, i):
        self.sensor = None
        pos, aim, self.mm = VIEWS[i]
        self.eye = np.array(pos)
        self.target = np.array(aim)

    def drag(self, x, y, pan):
        if self.sensor:
            return
        offset = self.eye - self.target
        right = unit(np.cross([0, 0, 1], offset))
        if pan:
            delta = (right * -x + unit(np.cross(offset, right)) * y) * 0.002
            self.eye += delta
            self.target += delta
        else:
            yaw = np.arctan2(offset[1], offset[0]) - x * 0.006
            pitch = np.clip(np.arcsin(unit(offset)[2]) + y * 0.005, -1.45, 1.45)
            self.eye = self.target + np.linalg.norm(offset) * np.array(
                [
                    np.cos(yaw) * np.cos(pitch),
                    np.sin(yaw) * np.cos(pitch),
                    np.sin(pitch),
                ]
            )

    def zoom(self, dy):
        if self.sensor:
            return
        self.mm = np.clip(self.mm * np.exp(dy * 0.045), 14, 105)


def mesh_data(m, i):
    """Read compiled mesh-local vertices. Pose transforms remain live."""
    name = ""
    if m.geom_matid[i] >= 0:
        name = m.material(m.geom_matid[i]).name
        if name == CURTAIN_MATERIAL:
            return curtains.mesh(m, i)
        if WOVEN_SURFACES.get(name) == "rug":
            from rug import mesh

            return mesh(m, i)
        if name in SOFA_PANELS:
            from upholstery import mesh

            return mesh(m, i, SOFA_PANELS[name])
    if m.geom(i).name == "block":
        return rounded_block()
    if m.geom(i).name == "weight_surface":
        from wicker import ball_mesh

        return ball_mesh(m.geom_size[i, 0])
    j = m.geom_dataid[i]
    if j < 0:
        # Floor and free cube
        xyz = (
            np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            * m.geom_size[i]
        )
        if m.geom_bodyid[i] == 0:
            xyz[:, 2] -= m.geom_size[i, 2]
        quads = np.array(
            [
                [0, 1, 3, 2],
                [4, 6, 7, 5],
                [0, 4, 5, 1],
                [2, 3, 7, 6],
                [0, 2, 6, 4],
                [1, 5, 7, 3],
            ]
        )
        return np.c_[xyz, xyz, xyz[:, :2] * 0.34], quads[:, [0, 1, 2, 0, 2, 3]]
    a = m.mesh_vertadr[j]
    xyz = m.mesh_vert[a : a + m.mesh_vertnum[j]]
    a = m.mesh_faceadr[j]
    faces = m.mesh_face[a : a + m.mesh_facenum[j]]
    a = m.mesh_normaladr[j]
    normals = m.mesh_normal[a : a + m.mesh_normalnum[j]]
    if len(normals) != len(xyz):
        normals = normals[
            m.mesh_facenormal[m.mesh_faceadr[j] : m.mesh_faceadr[j] + m.mesh_facenum[j]]
        ]
        xyz = xyz[faces].reshape(-1, 3)
        normals = normals.reshape(-1, 3)
        faces = np.arange(len(xyz))
    t = m.mesh_texcoordadr[j]
    uv = (
        m.mesh_texcoord[t : t + len(xyz)]
        if t >= 0 and m.mesh_texcoordnum[j] == len(xyz)
        else np.zeros((len(xyz), 2))
    )
    if WOVEN_SURFACES.get(name) == "wool":
        # The legacy flat stripes share a mesh with the paper lamp hoops.
        import mujoco as mj

        rot = np.empty(9)
        mj.mju_quat2Mat(rot, m.geom_quat[i])
        z = xyz @ rot[6:] + m.geom_pos[i, 2]
        faces = faces.reshape(-1, 3)
        faces = faces[(z[faces] > 0.04).all(axis=1)]
    if WOVEN_SURFACES.get(name) == "wicker_basket_01":
        from wicker import basket_mesh

        return basket_mesh(m, i, np.c_[xyz, normals, uv], faces)
    return np.c_[xyz, normals, uv], faces


class LampShadow:
    """Six perspective views from the paper lamp, packed in a 3 by 2 atlas."""

    size = 448
    center = np.array([-3.04, 1.58, 1.27])

    def __init__(self, ctx, surface, model, draws, pads, fabrics):
        self.maps = []
        for unit, name in enumerate(("fixedLamp", "movingLamp"), 1):
            depth = ctx.depth_texture((3 * self.size, 2 * self.size))
            depth.compare_func = ""
            depth.filter = (gl.NEAREST, gl.NEAREST)
            self.maps.append((depth, ctx.framebuffer(depth_attachment=depth)))
            surface[name] = unit
        self.views = []
        axes = np.eye(3)
        for row, sign in enumerate((1, -1)):
            for axis in range(3):
                f = sign * axes[axis]
                right = axes[(axis + 1) % 3]
                up = sign * axes[(axis + 2) % 3]
                # Overscan keeps the PCF footprint inside a single tile.
                vp, _ = projection(self.center, right, up, f, 1.25, 1.0, 0.18, 6.0)
                self.views.append(
                    (
                        (axis * self.size, row * self.size, self.size, self.size),
                        matrix(vp),
                        f,
                        right,
                        up,
                    )
                )
        self.fixed = []
        self.moving = []
        for i, _, caster, _, _, mode in draws:
            if mode == 4:
                continue
            moving = model.geom_bodyid[i] != 0 or i in pads or i in fabrics
            (self.moving if moving else self.fixed).append((i, caster))
        self.cached = False

    def update(self, renderer, poses):
        ctx, depth = renderer.ctx, renderer.depth
        m, d = renderer.env.m, renderer.env.d
        offsets = d.geom_xpos - self.center
        radius = m.geom_rbound
        for index, draws in enumerate((self.fixed, self.moving)):
            if index == 0 and self.cached:
                continue
            fb = self.maps[index][1]
            fb.use()
            fb.clear()
            for viewport, vp, f, right, up in self.views:
                ctx.viewport = viewport
                depth["vp"].write(vp)
                z = offsets @ f
                span = np.maximum(abs(offsets @ right), abs(offsets @ up))
                inside = (
                    (z + radius > 0.18)
                    & (z - radius < 6)
                    & (span < 1.25 * z + 1.61 * radius)
                )
                for i, caster in draws:
                    if i in renderer.fabrics:
                        if not renderer.fabrics[i][0].enabled:
                            continue
                    elif not inside[i] and i not in renderer.pads:
                        continue
                    depth["model"].write(poses[i])
                    depth["pad"] = renderer.pads.get(i, -1)
                    caster.render()
        self.cached = True

    def bind(self):
        for unit, (depth, _) in enumerate(self.maps, 1):
            depth.use(unit)


class Renderer:
    def __init__(self, ctx, env, size, capture=False):
        self.ctx = ctx
        self.env = env
        self.size = size

        emitters = (ROOT / "shaders/emitters.glsl").read_text() + "\n" + (ROOT / "shaders/landing.glsl").read_text()

        hardware = (ROOT / "shaders/hardware.glsl").read_text()

        def program(v, f):
            return ctx.program(
                vertex_shader=(ROOT / "shaders" / v).read_text(),
                fragment_shader=(ROOT / "shaders" / f)
                .read_text()
                .replace('#include "emitters.glsl"', emitters)
                .replace(
                    '#include "faucet.glsl"', (ROOT / "shaders/faucet.glsl").read_text()
                )
                .replace(
                    '#include "exterior.glsl"',
                    (ROOT / "shaders/exterior.glsl").read_text(),
                )
                .replace(
                    '#include "patina.glsl"', (ROOT / "shaders/patina.glsl").read_text()
                )
                .replace(
                    '#include "appliances.glsl"',
                    (ROOT / "shaders/appliances.glsl").read_text(),
                )
                .replace(
                    '#include "wicker.glsl"',
                    (ROOT / "shaders/wicker.glsl").read_text(),
                )
                .replace(
                    '#include "rug.glsl"',
                    (ROOT / "shaders/rug.glsl").read_text(),
                )
                .replace(
                    '#include "block.glsl"',
                    (ROOT / "shaders/block.glsl").read_text(),
                )
                .replace(
                    '#include "stools.glsl"',
                    (ROOT / "shaders/stools.glsl").read_text(),
                )
                .replace(
                    '#include "tray.glsl"',
                    (ROOT / "shaders/tray.glsl").read_text(),
                )
                .replace(
                    '#include "fruit.glsl"',
                    (ROOT / "shaders/fruit.glsl").read_text(),
                )
                .replace(
                    '#include "tableware.glsl"',
                    (ROOT / "shaders/spoon_rays.glsl").read_text()
                    + (ROOT / "shaders/tableware.glsl").read_text(),
                )
                .replace(
                    '#include "ceramic.glsl"',
                    (ROOT / "shaders/ceramic.glsl").read_text(),
                )
                .replace('#include "plaster.glsl"', (ROOT / "shaders/plaster.glsl").read_text())
                .replace('#include "sun.glsl"', (ROOT / "shaders/sun.glsl").read_text())
                .replace('#include "hardware.glsl"', hardware),
            )

        self.surface = program("surface.vert", "surface.frag")
        self.depth = ctx.program(
            vertex_shader=(ROOT / "shaders/surface.vert").read_text(),
            fragment_shader="""#version 410 core
                in vec2 uv;
                uniform bool masked;
                uniform sampler2D atlas;
                void main(){
                    if(masked && texture(atlas,uv).a<.5)discard;
                }""",
        )
        self.depth["atlas"] = 10
        self.finish = program("quad.vert", "finish.frag")
        self.resolve = program("quad.vert", "resolve.frag")
        self.pane = program("pane.vert", "pane.frag")
        self.pane["sky"] = 0
        self.pane["exterior"] = 10
        self.pane_quad = ctx.vertex_array(self.pane, [])
        self.wet = program("pane.vert","wet.frag")
        self.wet_quad = ctx.vertex_array(self.wet, [])
        self.wet["sky"] = 0
        self.wet["exterior"] = 10
        self.wet["mirror"] = 4
        self.wet["shower"] = 3
        self.pane["shower"] = 4
        self.wet["beads"] = self.pane["beads"] = 15
        self.make_program = program
        self.rain_map = None
        self.quad = ctx.vertex_array(self.finish, [])
        self.blit = ctx.vertex_array(self.resolve, [])
        self.finish["geometry"] = 1
        self.finish["sky"] = 2
        self.finish["diffuse"] = 5
        self.finish["baked"] = 15
        self.finish["pixel"] = self.resolve["pixel"] = tuple(1 / x for x in size)
        self.lights = []
        for i, (pos, aim) in enumerate(
            [
                ((1.55, -2.4, 2.65), (-0.45, 0.25, 0.65)),
                ((-3.05, -0.78, 1.88), (0.35, -0.2, 0.3)),
                ((1.45, 1.76, 2.71), (0.1, 0.35, 0.45)),
            ]
        ):
            shadow = ctx.depth_texture(SKY_SIZE if i == 1 else (1536, 1536))
            shadow.repeat_x = shadow.repeat_y = False
            shadow.compare_func = "<="
            fb = ctx.framebuffer(depth_attachment=shadow)
            light = matrix(lens(pos, aim, 1.5, 1, 0.18, 12)[0])
            self.surface[f"light{i}"].write(light)
            self.surface[f"map{i}"] = 3 + i
            self.lights.append((light, shadow, fb))
        # Parallel sun rays, with a light-space footprint centred on the window.
        # Shear along the direction used by daylight.py so the frame casts shadows.
        sun = matrix(
            np.array(
                [
                    [-0.14 / 1.1, 1 / 1.1, 0, (0.8 - 0.14 * 3.28) / 1.1],
                    [0.335 / 0.92, 0, 1 / 0.92, (0.335 * 3.28 - 1.69) / 0.92],
                    [0.25, 0, 0, 0],
                    [0, 0, 0, 1],
                ]
            )
        )
        # Partition the same sheared projection at the inside of the reveal.
        # Preserve both layers when a near prop eclipses part of the window.
        split = -3.215
        self.surface["sunVP"].write(sun)
        self.surface["solarSplit"] = split

        def slab(lo, hi, resolution, compare):
            transform = np.frombuffer(sun, "f").reshape(4, 4).T.copy()
            transform[2] = [2 / (hi - lo), 0, 0, -(hi + lo) / (hi - lo)]
            depth = ctx.depth_texture((resolution, resolution))
            depth.repeat_x = depth.repeat_y = False
            depth.compare_func = "<=" if compare else ""
            if not compare:
                depth.filter = (gl.NEAREST, gl.NEAREST)
            return matrix(transform), depth, ctx.framebuffer(depth_attachment=depth)

        self.aperture = slab(-4.0, split, 2048, True)
        self.aperture_ready = False
        self.surface["aperture"] = 6
        self.surface["blockers"] = 15
        self.lights.append(slab(split, 4.0, 4096, False))
        self.transfer = LightTransfer(
            ctx, program, sun, self.finish, env.m.geom("worktop"), self.lights
        )
        self.fields = [np.load(LIVE / file).astype("f") for _, file in curtains.BAKES]
        self.diffuse_fields = [
            np.load(LIVE / ("diffuse-" + file)).astype("f") for _, file in curtains.BAKES
        ]
        self.cover = None
        field = self.fields[0].astype("f2")
        self.closure = None
        self.previous_lights = None
        self.hand_light = hand_light.Volume(ctx, self.surface, env)
        self.hand_light.daylight(field)
        self.surface["bounce"] = 7
        self.surface["workshop"] = 11
        self.surface["kitchen"] = 12
        self.surface["capture"] = capture
        probes = (
            np.zeros((2, 2, 6, 1, 1, 3), "f2")
            if capture
            else np.load(LIVE / "reflections.npy", mmap_mode="r")
        )
        self.probes = []
        for lighting in probes:
            pair = []
            for faces in lighting:
                cube = ctx.texture_cube(
                    faces.shape[1:3], 3, faces.tobytes(), alignment=1, dtype="f2"
                )
                cube.build_mipmaps()
                pair.append(cube)
            self.probes.append(pair)
        self.textures = {}
        self.white = ctx.texture((1, 1), 3, b"\xff" * 3)
        sky = np.load(LIVE / "sky.npy")
        self.sky = ctx.texture(
            (sky.shape[1], sky.shape[0]), 4, sky.tobytes(), dtype="f2"
        )
        self.sky.build_mipmaps()
        day = np.load(LIVE / "day.npy")
        self.day = ctx.texture(
            (day.shape[1], day.shape[0]), 4, day.tobytes(), dtype="f2"
        )
        self.day.build_mipmaps()
        self.exteriors = []
        for key in ("sky", "day"):
            region = np.load(LIVE / f"{key}_window.npy", mmap_mode="r")
            tex = ctx.texture(region.shape[1::-1], 3, region, alignment=1)
            tex.repeat_x = tex.repeat_y = False
            tex.build_mipmaps()
            self.exteriors.append(tex)
        self.finish["exterior"] = 3
        self.finish["mirror"] = 4
        self.glass = ctx.texture((640, 512), 4, dtype="f2")
        self.glass.repeat_x = self.glass.repeat_y = False
        self.glass_frame = ctx.framebuffer(
            [self.glass], ctx.depth_renderbuffer(self.glass.size)
        )
        self.parquet = ctx.texture((768, 672), 4, dtype="f2")
        self.parquet.repeat_x = self.parquet.repeat_y = False
        self.parquet_frame = ctx.framebuffer(
            [self.parquet], ctx.depth_renderbuffer(self.parquet.size)
        )
        self.walnut = ctx.texture((592, 1248), 4, dtype="f2")
        self.walnut.repeat_x = self.walnut.repeat_y = False
        self.walnut_frame = ctx.framebuffer(
            [self.walnut], ctx.depth_renderbuffer(self.walnut.size)
        )
        self.stone = ctx.texture((2500, 360), 4, dtype="f2")
        self.stone.repeat_x = self.stone.repeat_y = False
        self.stone_frame = ctx.framebuffer(
            [self.stone], ctx.depth_renderbuffer(self.stone.size)
        )
        self.tile_view = ctx.texture((2000, 270), 4, dtype="f2")
        self.tile_view.repeat_x = self.tile_view.repeat_y = False
        self.tile_frame = ctx.framebuffer(
            [self.tile_view], ctx.depth_renderbuffer(self.tile_view.size)
        )
        self.hob = ctx.texture((960, 512), 4, dtype="f2")
        self.hob.repeat_x = self.hob.repeat_y = False
        self.hob_frame = ctx.framebuffer(
            [self.hob], ctx.depth_renderbuffer(self.hob.size)
        )
        self.lit = ctx.texture(size, 4, dtype="f2")
        self.lit.repeat_x = self.lit.repeat_y = False
        self.norm = ctx.texture(size, 4, dtype="f2")
        self.norm.filter = (gl.NEAREST, gl.NEAREST)
        self.diffuse = ctx.texture(size, 4)
        self.diffuse.filter = (gl.NEAREST, gl.NEAREST)
        self.baked = ctx.texture(size, 4)
        self.baked.filter = (gl.NEAREST, gl.NEAREST)
        self.frame = ctx.framebuffer(
            [self.lit, self.norm, self.diffuse, self.baked],
            ctx.depth_renderbuffer(size),
        )
        # During a pour the thin streams sample the opaque room behind them.
        # Only copy when tea is in flight, before drawing the liquid itself.
        self.opaque = ctx.framebuffer([self.lit])
        self.behind = ctx.texture(size, 4, dtype="f2")
        self.behind.repeat_x = self.behind.repeat_y = False
        self.behind_frame = ctx.framebuffer([self.behind])
        self.toned = ctx.texture(size, 4)
        self.toned.repeat_x = self.toned.repeat_y = False
        self.post = ctx.framebuffer([self.toned])
        self.flakes = ctx.buffer(reserve=65536, dynamic=True)
        self.flake_mesh = ctx.vertex_array(
            self.surface, [(self.flakes, "3f 3f 2f", "pos", "normal", "tex")]
        )
        self.flake_shadow = ctx.vertex_array(
            self.depth, [(self.flakes, "3f 20x", "pos")]
        )
        self.last_flakes = None
        self.liquid = ctx.buffer(reserve=65536, dynamic=True)
        self.tea_mesh = ctx.vertex_array(
            self.surface, [(self.liquid, "3f 3f 2f", "pos", "normal", "tex")]
        )
        self.draws = []
        self.fabrics = {}
        self.strain = {}
        self.fabric_shadows = {}
        self.shade_folds = True
        scans = ROOT / "assets/scans"
        self.maps = {}
        for idx, scan in enumerate(
            ("denim_fabric", "american_walnut_veneer", "herringbone_parquet")
        ):
            image = Image.open(scans / f"{scan}_nor_gl.jpg").convert("RGB")
            image.putalpha(Image.open(scans / f"{scan}_Rough.jpg").convert("L"))
            t = ctx.texture(image.size, 4, image.tobytes())
            t.build_mipmaps()
            t.anisotropy = 4
            self.maps[idx] = t
        for mode, scan in (
            (-6, "wooden_bowl_01"),
            (-7, "lemon"),
            (-11, "wicker_basket_01"),
        ):
            folder = ROOT / "assets" / scan / "textures"
            # Pack tangent XY, ambient occlusion and roughness into the
            # existing detail sampler. These scans have no metallic areas.
            normal = Image.open(folder / f"{scan}_nor_gl_1k.jpg").convert("RGB")
            arm = Image.open(folder / f"{scan}_arm_1k.jpg").convert("RGB")
            data = Image.merge("RGBA", (*normal.split()[:2], *arm.split()[:2]))
            t = ctx.texture(data.size, 4, data.tobytes())
            t.build_mipmaps()
            t.anisotropy = 4
            self.maps[mode] = t
        import vases

        self.vase_ids = [env.m.body(name).id for name in vases.PAIR]
        folder = ROOT / "assets/ceramic_vase_02/textures"
        normal = Image.open(folder / "ceramic_vase_02_nor_gl_1k.jpg").convert("RGB")
        normal.putalpha(Image.open(folder / "ceramic_vase_02_rough_1k.jpg").convert("L"))
        t = ctx.texture(normal.size, 4, normal.tobytes())
        t.build_mipmaps()
        t.anisotropy = 4
        self.maps[-25] = t
        for mode, data in foliage.details(ROOT / "assets"):
            t = ctx.texture(data.size, 4, data.tobytes())
            t.build_mipmaps()
            t.anisotropy = 4
            self.maps[mode] = t
        self.surface["detail"] = 10
        folder = ROOT / "assets/throw_pillows_01/textures"
        normal = Image.open(folder / "throw_pillows_01_nor_gl_1k.jpg").convert("RGB")
        normal.putalpha(
            Image.open(folder / "throw_pillows_01_rough_1k.jpg").convert("L")
        )
        self.pillow_map = ctx.texture(normal.size, 4, normal.tobytes())
        self.pillow_map.build_mipmaps()
        self.pillow_map.anisotropy = 4
        self.surface["cover"] = 13
        from rug import contact_map

        shade = contact_map()
        self.fringe_shadow = ctx.texture(shade.shape[::-1], 1, shade.tobytes())
        self.fringe_shadow.repeat_x = self.fringe_shadow.repeat_y = False
        self.fringe_shadow.build_mipmaps()
        import mug_rinse
        from dishwater import SIZE as DISH_SIZE
        from footprints import MAP_SIZE

        self.mug_map = ctx.texture((mug_rinse.WIDTH, mug_rinse.HEIGHT), 4, dtype="f4")
        self.mug_map.repeat_y = False
        self.block_map = ctx.texture((32,192), 2, dtype="f4")
        self.mug_state = None
        self.mug_geoms = set()
        with np.load(LIVE / "mug_shadow.npz") as shadow:
            mug_shadow = {mm: ctx.buffer(shadow[mm].astype("f")) for mm in shadow.files}
        self.dish_map = ctx.texture((DISH_SIZE, 5 * DISH_SIZE), 2, dtype="f4")
        self.dish_map.repeat_x = self.dish_map.repeat_y = False

        self.basin_map = ctx.texture((BASIN_WIDTH, BASIN_HEIGHT), 3, dtype="f4")
        self.basin_map.repeat_x = self.basin_map.repeat_y = False
        from steel_wipe import SIZE as steel_size
        from tray_flow import N as tray_size

        self.tray_map = ctx.texture((tray_size, tray_size), 1, dtype="f4")
        self.tray_map.repeat_x = self.tray_map.repeat_y = False
        self.steel_map = ctx.texture(steel_size, 1, dtype="f4")
        self.steel_state = None
        self.residue_map = ctx.texture(MAP_SIZE, 2, dtype="f4")
        self.residue_map.repeat_y = False
        from paper_wet import NX, NY
        self.paper_map = ctx.texture((NX, NY), 3, dtype="f4")
        self.paper_map.repeat_x = self.paper_map.repeat_y = False
        import book_film
        self.entry_parts = {}
        self.jackets = {}
        self.book_map = ctx.texture((book_film.NX, 4*book_film.NY), 3, dtype="f4")
        self.book_map.repeat_x = self.book_map.repeat_y = False
        self.wet_maps = {}
        for label in ("napkin", "towel"):
            tex = ctx.texture((WICK_SIZE, WICK_SIZE), 3, dtype="f4")
            tex.repeat_x = tex.repeat_y = False
            self.wet_maps[label] = tex
        # Four 4 mm depth tiles. Sample the covers from below and behind,
        # and the compressed upholstery from above and in front.
        # Sixteen downward views share the remaining atlas rows. Keep the
        # cloth sampling density independent of the kitchen light resolution.
        # Bottom-up cloth depth over the rug, 2 mm per texel. Keep
        # the first four rows of kitchen shadow tiles at their old offsets.
        self.rug_viewport = (0, 680 + 4 * 240, 960, 1580)
        view = np.diag([2 / 1.92, 2 / 3.16, 2 / 0.154, 1])
        view[:3, 3] = -view[:3, :3] @ [-1.55, -0.24, 0.077]
        self.rug_view = matrix(view)
        self.drape_depth = ctx.depth_texture((4 * 240, landing_light.HEIGHT))
        self.task_views = [
            matrix(
                projection(
                    pos[:3],
                    np.array([1.0, 0.0, 0.0]),
                    np.array([0.0, 1.0, 0.0]),
                    np.array([0.0, 0.0, -1.0]),
                    1.5,
                    1.0,
                    0.035,
                    1.1,
                )[0]
            )
            for pos in LAMPS
        ]
        for shader in (self.surface, self.transfer.patch):
            shader["taskSources"].write(LAMPS.tobytes())
            shader["drapeDepth"] = 14
        self.surface["strips"].write(np.array(STRIPS, "f").tobytes())
        self.drape_depth.compare_func = ""
        self.drape_depth.filter = (gl.NEAREST, gl.NEAREST)
        self.drape_frame = ctx.framebuffer(depth_attachment=self.drape_depth)
        self.drape_views = []
        for tile in range(4):
            # Center the same sofa volume in clip space in both projections.
            view = np.diag([2 / 0.96, 2 / 2.72, 2 / 0.96, 1])
            view[:3, 3] = -view[:3, :3] @ [-2.68, -0.25, 0.72]
            if tile % 2:
                view[[0, 2]] = view[[2, 0]]
            if tile >= 2:
                view[2] *= -1
            self.drape_views.append(matrix(view))
        self.drape_depth.repeat_x = self.drape_depth.repeat_y = False
        manifest = json.loads((LIVE / "index.json").read_text())
        m = env.m
        self.floor_id = m.geom("apt_floor").id
        self.rug_id = None
        parts = {} if env.humanoid else dict(load_surfaces(m, env.robot))
        self.finishes = {}
        owners = json.loads((LIVE / "owners.json").read_text())
        self.pads = {}
        from fruit import LEMONS
        from fruit import scan as fruit_scan

        self.rocker_id = m.geom(wall_controls.ROCKER).id
        self.surface["outletCenters"].value = wall_controls.CENTRES
        self.stool_ids = [m.geom(f"stool{i}_seat").id for i in range(2)]
        self.fruit_ids = [m.body(label).id for label in LEMONS]
        self.peels = [fruit_scan(label)[0] for label in LEMONS]
        self.peel_feet = np.empty((3, 3), "f")
        self.citrus = np.empty((6, 3), "f")
        ware = ["cup", "counter_cup", *(f"plate{i}" for i in range(5))]
        import cupboard

        self.shelf_feet = cupboard.Feet(m)
        self.ware_ids = np.array([m.body(name).id for name in ware])
        self.pantry_ids = np.array(
            [
                m.body(f"{kind}{i}").id
                for kind in ("pottery", "jar_lid")
                for i in range(len(JARS))
            ]
        )
        self.pantry = np.zeros((16, 4), "f")
        self.foot_radii = np.tile([j[2] for j in JARS], 2) * np.repeat([0.78, 0.753], 8)
        self.bases = np.r_[[j[3] * 0.5 for j in JARS], np.full(8, 0.007)]
        self.spoon_points = np.array(
            [[0, 0.011, -0.012], [0, 0.006, 0.041], [0, 0.004, 0.219]]
        )
        self.scoop = np.zeros((3, 4), "f")
        self.scoop[:, 3] = [0.017, 0.006, 0.007]
        self.pottery = np.zeros((14, 4), "f")
        self.pottery[::2, 3] = [0.037, 0.035, *([0.054] * 5)]
        self.pottery[1::2, 3] = [0.046, 0.044, *([0.112] * 5)]
        top = m.geom("worktop")
        self.surface["oakBounds"].value = tuple(
            np.r_[top.pos[:2] - top.size[:2], top.pos[:2] + top.size[:2]]
        )
        self.surface["oakTop"].value = float(top.pos[2] + top.size[2])
        self.foot_offset = np.array([0.046 * 1.04, 0.044 * 1.04, *([0.0069] * 5)])[
            :, None
        ]
        self.books = np.array(
            [
                int(m.body(f"{prefix}{i}").geomadr[0])
                for prefix, n in [("book", 2), ("cookbook", 8)]
                for i in range(n)
            ]
        )
        self.surface["bookHalf"].write(
            np.asarray(m.geom_size[self.books], "f").tobytes()
        )
        self.start = int(m.jnt_qposadr[m.joint("seat0_0_0").id])
        from upholstery_memory import H, W

        self.rug_nap = ctx.texture(env.rug.size, 3, dtype="f4")
        self.rug_nap.repeat_x = self.rug_nap.repeat_y = False
        self.nap = ctx.texture((W, 6 * H), 1, dtype="f4")
        self.nap.repeat_x = self.nap.repeat_y = False
        self.compression = ctx.texture((COLS, 6 * ROWS), 1, dtype="f4")
        self.compression.repeat_x = self.compression.repeat_y = False
        self.depth["compression"] = self.surface["compression"] = 8
        # Parquet and rug draws never sample seat displacement.
        with Image.open(LIVE / "floor_visibility.png") as atlas:
            self.ground = ctx.texture(atlas.size, 4, atlas.tobytes())
        self.ground.repeat_x = self.ground.repeat_y = False
        self.ground.build_mipmaps()
        self.surface["groundMap"] = 8
        import bench_mount

        self.mount = None
        if env.robot in bench_mount.TARGET:
            with Image.open(LIVE / f"{env.robot}_mount.png") as image:
                self.mount = ctx.texture(image.size, 1, image.tobytes())
            self.mount.repeat_x = self.mount.repeat_y = False
            self.mount.build_mipmaps()
        self.surface["mountSpan"] = bench_mount.SPAN if self.mount else 0.
        cloth = Image.open(scans / "denim_fabric_Diffuse.jpg").convert("L")
        self.cloth = ctx.texture(cloth.size, 1, cloth.tobytes())
        self.cloth.build_mipmaps()
        self.surface["cloth"] = 9
        for i in range(m.ngeom):
            mat = m.geom_matid[i]
            name = m.material(mat).name if mat >= 0 else ""
            path = None
            owner = ""
            fixture = m.geom(i).name
            if fixture in entry.DRAW:
                mode, origin = entry.DRAW[fixture]
                self.entry_parts[i] = (m.geom_bodyid[i], origin)
                rgb = (0.31, 0.45, 0.37) if mode == -29 else (0.93, 0.696, 0.366)
            elif fixture.startswith("molding_1_") or fixture in (
                "entry_spindle",
                "entry_outer_spindle",
                "entry_outer_lever",
            ):
                continue
            elif name.startswith("interior_"):
                owner = owners[int(name.split("_")[1])]
                if owner.startswith(("seat", "back")):
                    self.pads[i] = int(owner[-1]) + (
                        3 if owner.startswith("back") else 0
                    )

                name, rgb, file = manifest[int(name.split("_")[1])]
                if file:
                    path = (
                        scans / "american_walnut_veneer_Diffuse.jpg"
                        if name in ("apt_oak", "tray_walnut")
                        else LIVE / file
                    )
                mode = (
                    1
                    if name in ("night", "saffron", "oat", "wool", "rust")
                    else 4
                    if name == "paper"
                    else 5
                    if name in ("steel", "brass")
                    else 2
                    if name == "apt_oak"
                    else 0
                )
                if name.startswith("appliance_"):
                    mode = MATERIALS[name[10:]][1]
                if name == "steel":
                    mode = 14
                if name == "tea":
                    continue  # Live free surface replaces the static disc.
                if name == "trim":
                    mode = -27
                if name == "apt_cream":
                    mode = 16
                if name == "wool":
                    mode = 4
                if name.startswith(
                    ("potted", "ceramic", "lemon", "throw", "wooden", "wicker")
                ):
                    mode = 6
                if name.startswith("potted_plant_"):
                    mode = foliage.PLANTS[name.split(".")[0]]
                if owner == "basket":
                    mode = -11
                    rgb = (1.64, 1.59, 1.5)
                if owner == "tray":
                    mode = {"tray_walnut": -8, "tray_hide": -9, "tray_feet": -10}[name]
                if owner == "bowl":
                    mode = -6
                if owner.startswith("lemon"):
                    mode = -7
                if name == "glaze":
                    mode = -2
                if name == "rug":
                    self.rug_id = i
                    path = scans / "carpet-6761.jpg"
                    mode = 8
                if owner.startswith("pillow"):
                    mode = 13
                if name.startswith(("ceramic", "porcelain")):
                    mode = -25 if owner in vases.PAIR else 9
                if name == "apt_sage":
                    mode = 10
                if name.startswith(("binding", "spine")):
                    mode = 19
                    if owner in ("book0", "book1"):
                        self.jackets[i] = int(owner[-1])
                if name == "leaves":
                    mode = 20
            elif m.geom_bodyid[i] and m.body(m.geom_bodyid[i]).name.startswith("stool"):
                if not m.geom(i).name.endswith("_seat"):
                    continue
                owner = m.body(m.geom_bodyid[i]).name
                mode = -20
                rgb = (1.11, 1.03, 0.96)
                path = scans / "american_walnut_veneer_Diffuse.jpg"
            elif m.geom(i).name in wall_controls.PLATES or i == self.rocker_id:
                mode = -21
                rgb = (0.87, 0.84, 0.77)
            elif m.geom(i).name == "teaspoon":
                rgb = (0.31, 0.32, 0.34)
                mode = -19
            elif m.geom(i).name.startswith("slip"):
                if m.geom(i).name != "slip4":
                    continue
                from receipt import Paper

                self.receipt = Paper(ctx, m)
                mode = -26
                rgb = (1, 1, 1)
                path = "receipt"
                self.textures[path] = self.receipt.texture
            elif m.geom(i).name.startswith("shelf_"):
                owner = m.body(m.geom_bodyid[i]).name
                mode = -24 if owner.startswith(("tin", "cap")) else 21
                rgb = (1, 1, 1) if mode == -24 else (0.92, 0.86, 0.74)
                if owner.startswith("tin"):
                    path = owner
                    img = cupboard.label(int(owner[3:]))
                    tex = ctx.texture(img.size, 3, img.tobytes())
                    tex.build_mipmaps()
                    tex.anisotropy = 4
                    self.textures[path] = tex
                elif owner.startswith("stored_mug"):
                    rgb = ((0.91, 0.86, 0.76), (0.49, 0.72, 0.7), (0.81, 0.53, 0.36))[
                        int(owner[-1]) % 3
                    ]
            elif m.geom(i).name == "pillow_surface":
                owner = "pillow3"
                rgb = (0.81, 0.46, 0.25)
                mode = 17
            elif m.geom(i).name == "towel_surface":
                owner = "towel"
                rgb = (0.91, 0.855, 0.731)
                mode = -3
            elif m.geom(i).name == "napkin_surface":
                owner = "napkin"
                rgb = (0.42, 0.65, 0.63)
                mode = 12
            elif i == m.geom("apt_floor").id:
                path = scans / "herringbone_parquet_Diffuse.jpg"
                rgb = (1, 1, 1)
                mode = 2
            elif m.geom(i).name == "mixer_stem":
                mode = -13
                rgb = (0.73, 0.53, 0.31)
            elif m.geom(i).name == "mixer_hub":
                continue  # the hub is turned with the stem
            elif m.geom_bodyid[i] and m.geom_group[i] not in (3, 4):
                rgb = m.mat_rgba[mat, :3] if mat >= 0 else m.geom_rgba[i, :3]
                mode = (
                    7
                    if m.geom(i).name == "weight_surface"
                    else 3
                    if i != env.block
                    else 18
                )
            else:
                continue
            if env.robot == "s1" and name in ("M_head_link_2","M_torso_base_link","M_torso_link_2","M_torso_link_4"):
                texture = "astribot_" + name[2:].replace("torso_base_link","torso_base") + ".png"
                path = humanoids.FILES["s1"].parents[3] / "mesh/textures" / texture
            if i in parts and name == "chest_logo":
                # Use the albedo and UVs supplied by the robot description.
                j = m.tex("chest").id
                width, height, channels = map(
                    int, (m.tex_width[j], m.tex_height[j], m.tex_nchannel[j])
                )
                start = m.tex_adr[j]
                path = "chest_logo"
                tex = ctx.texture(
                    (width, height),
                    channels,
                    m.tex_data[start : start + width * height * channels].tobytes(),
                )
                tex.build_mipmaps()
                tex.anisotropy = 8
                self.textures[path] = tex
            if path and path not in self.textures:
                img = Image.open(path).convert("RGB")
                if mode in foliage.LEAVES:
                    foliage.cutout(img)
                tex = ctx.texture(img.size, len(img.getbands()), img.tobytes())
                tex.build_mipmaps()
                tex.anisotropy = 4
                self.textures[path] = tex
            fabric = env.fabrics.items.get(owner)
            if i in self.entry_parts:
                verts, faces = entry.mesh(fixture)
            elif fabric:
                verts, faces = fabric.draw(), fabric.faces
                if owner == "throw":
                    mode = 11
            elif i in parts:
                verts, faces, self.finishes[i] = parts.pop(i)
                if self.mount is not None and m.mesh(m.geom_dataid[i]).name == bench_mount.TARGET[env.robot]:
                    self.mount_body = m.geom_bodyid[i]
                    verts, faces = bench_mount.attach(m, i, env.robot, verts, faces)
            elif (
                (owner.startswith("door") and owner[-1].isdigit() and name == "apt_oak")
                or (owner.startswith("drawer") and name == "apt_sage")
                or (owner.startswith(("drawer", "door")) and name == "brass")
            ):
                from cabinet_finish import mesh

                verts, faces = mesh(m, i, owner, name)
                mode = {"brass": -4, "apt_sage": -5, "apt_oak": -23}[name]
            elif mode == -26:
                verts, faces = self.receipt.update(env), self.receipt.faces
            elif mode == 14:
                verts, faces = steel_sink.mesh(m, i)
            elif mode == -13:
                verts, faces = mixer.handle(m, i)
            elif mode == -21:
                verts, faces = wall_controls.mesh(m.geom(i).name)
            elif mode == -20:
                import stools

                verts, faces = stools.mesh(int(owner[-1]))
            elif m.geom(i).name.startswith("shelf_"):
                verts, faces = cupboard.mesh(owner)
            elif owner in ("cup", "counter_cup") or owner.startswith("plate"):
                from tableware import mesh

                verts, faces = mesh(m, i, owner)
                if owner in ("cup", "counter_cup"):
                    self.mug_geoms.add(i)
                mode = 21
            else:
                verts, faces = mesh_data(m, i)
                if mode == -25:
                    verts, faces = vases.finish(m, i, verts, faces)
                    if owner.endswith(".001"):
                        verts[:, 6] += 2
                elif mode == 5 and not m.geom_bodyid[i]:
                    verts, faces = mixer.refit(m, i, verts, faces)
                elif name == "ink" and not m.geom_bodyid[i]:
                    verts, faces = steel_sink.remove_disc(m, i, verts, faces)
                if name=="trim" and not m.geom_bodyid[i]:
                    import entry_finish
                    verts, faces = entry_finish.refit(m, i, verts, faces)
            if env.humanoid and 0 < m.geom_bodyid[i] < m.geom_bodyid[env.block] and mode == 3:
                # Use the live robot coating shader with the source mesh normals.
                self.finishes[i] = 3 if name == "M_rubber_wheel" else 6 if max(rgb)<.4 else 1
                verts = np.insert(verts, 6, 1., axis=1)
            vbo = ctx.buffer(np.ascontiguousarray(verts, "f"))
            if mode == -19:
                import spoon_rays

                shell = spoon_rays.shell(m, i, verts, faces)
                self.spoon_tree = spoon_rays.texture(ctx, shell)
            if mode == -26:
                self.receipt.buffer = vbo
            if name == "oat" and not owner:
                self.curtain_id = i
                self.curtain_buffer = vbo
                mode = -12
            if fabric:
                self.fabrics[i] = (fabric, vbo)
            ibo = ctx.buffer(np.ascontiguousarray(faces, "i"))
            fmt = "3f 4f 2f" if i in self.finishes else "3f 3f 2f"
            depth_fmt = "3f 24x" if i in self.finishes else "3f 20x"
            attributes = [(vbo, fmt, "pos", "normal", "tex")]
            if mode == 21 and (i in self.mug_geoms or owner.startswith("stored_mug")):
                shade = mug_shadow["46" if owner == "cup" else "44"]
                if shade.size != len(verts) * 4:
                    raise ValueError("Mug mesh changed. Rebuild visibility with tableware.py")
                attributes.append((shade, "1f", "fabricBlock"))
            if mode == -12:
                self.curtain_horizon = np.zeros((len(verts), 2), "f")
                self.horizon_buffer = ctx.buffer(self.curtain_horizon, dynamic=True)
                attributes.append((self.horizon_buffer, "2f", "foldSlope"))
            if fabric and (fabric.hemmed or fabric.name in ("throw", "pillow0", "pillow1", "pillow2")):
                occlusion = np.zeros(len(verts), "f")
                shadow_field = ctx.buffer(occlusion, dynamic=True)
                self.fabric_shadows[i] = occlusion, shadow_field
                attributes.append((shadow_field, "1f", "fabricBlock"))
            if fabric and fabric.body:
                field = fabric.strain
                folds = ctx.buffer(field.data, dynamic=True)
                self.strain[i] = field, folds
                attributes.append((folds, "4f", "compressionField"))
            main = ctx.vertex_array(self.surface, attributes, ibo)
            if mode in foliage.LEAVES:
                caster = ctx.vertex_array(
                    self.depth, [(vbo, "3f 12x 2f", "pos", "tex")], ibo
                )
                shadow = foliage.LeafShadow(self.depth, caster, self.textures[path])
            else:
                shadow = ctx.vertex_array(self.depth, [(vbo, depth_fmt, "pos")], ibo)
            moving = (
                bool(m.geom_bodyid[i] or fabric or i == self.rocker_id)
                and i not in self.pads
            )
            self.transfer.add(
                ctx,
                i,
                vbo,
                ibo,
                "3f 16x 2f" if i in self.finishes else "3f 12x 2f",
                moving,
                rgb,
                self.textures.get(path, self.white),
                self.finishes.get(i, 0),
                verts,
                faces,
                bool(fabric),
            )
            self.draws.append(
                (i, main, shadow, self.textures.get(path, self.white), tuple(rgb), mode)
            )

            if owner == "doorChillR" and name == "appliance_inox":
                from shopping_list import Note

                self.note = Note(self, m, i)

        self.transfer.allocate_points(ctx)
        self.edges = {} if env.humanoid else load_edges(ctx, m, env.robot, self.finishes)
        self.hall = landing_light.LandingLight(self, projection, matrix)
        self.hall_gain = 1.0
        self.sky_shadow = WindowShadow(self, projection, matrix)
        self.lamp = LampShadow(
            ctx, self.surface, m, self.draws, self.pads, self.fabrics
        )

    def kitchen_shadows(self, poses):
        m, d = self.env.m, self.env.d
        # Cull transformed mesh boxes before the sixteen small depth passes.
        basis = d.geom_xmat.reshape(-1, 3, 3)
        center = d.geom_xpos + np.einsum("ijk,ik->ij", basis, m.geom_aabb[:, :3])
        radius = np.einsum("ijk,ik->ij", abs(basis), m.geom_aabb[:, 3:])
        lo, hi = center - radius, center + radius
        valid = (
            (hi[:, 1] > 1.94)
            & (lo[:, 1] < 2.91)
            & (hi[:, 2] > 0.941)
            & (lo[:, 2] < 1.67)
        )
        casters = [
            (i, mesh)
            for i, _, mesh, _, _, mode in self.draws
            if valid[i] and mode != -2 and i not in self.fabrics
        ]
        self.depth["pad"] = -1
        for j, (view, source) in enumerate(zip(self.task_views, LAMPS, strict=True)):
            self.ctx.viewport = (240 * (j % 4), 680 + 240 * (j // 4), 240, 240)
            self.depth["vp"].write(view)
            for i, mesh in casters:
                if lo[i, 2] >= source[2] or abs(center[i, 0] - source[0]) > radius[
                    i, 0
                ] + 1.5 * (source[2] - lo[i, 2]):
                    continue
                self.depth["model"].write(poses[i])
                mesh.render()

    def draw(self, cam, dest, reuse_shadows=False, probe=None):
        ctx, d = self.ctx, self.env.d
        self.receipt.update(self.env)
        self.surface["slipCenters"].write(
            d.xpos[self.receipt.ids].astype("f").tobytes()
        )
        self.surface["slipAcross"].value = tuple(d.xmat[self.receipt.ids[0], ::3])
        if self.note.update(getattr(self.env, "note_flex", None)):
            reuse_shadows = False
        amount = self.env.curtains
        if amount != self.closure:
            v, _ = curtains.mesh(
                self.env.m, self.curtain_id, amount, self.curtain_horizon
            )
            self.horizon_buffer.write(self.curtain_horizon)
            self.curtain_buffer.write(v)
            self.aperture_ready = self.lamp.cached = self.transfer.cached = False
            reuse_shadows = False
        cover = self.env.clouds if cam.daylight else 0.0
        if cover != self.cover or amount != self.closure:
            # Unscattered sunlight falls faster than diffuse sky illumination.
            beam = (1 - cover) ** 2
            # A luminous cloud deck scatters a fraction of the lost beam
            # back into the diffuse hemisphere, with less blue than clear sky.
            gain = 1 + (1 - beam) * np.array([.61, .49, .29], "f")
            j = int(amount >= 0.5)
            t = 2 * amount - j
            field = (1 - t) * self.fields[j] + t * self.fields[j + 1]
            if cover:
                sky = (1 - t) * self.diffuse_fields[j] + t * self.diffuse_fields[j + 1]
                field = beam * field + (gain - beam) * sky
            self.hand_light.daylight(field)
            for shader in (self.surface, self.transfer.patch):
                shader["skyColor"].write((RADIANCE * gain).tobytes())
            for shader in (self.surface, self.transfer.scatter.program, self.finish):
                shader["beamWeight"] = beam
            self.surface["diffuseGain"] = tuple(gain)
            for shader in (self.finish, self.pane, self.wet):
                shader["cloudCover"] = cover
            reuse_shadows = False
            self.closure, self.cover = amount, cover
        for shader in (self.surface, self.transfer.patch):
            shader["curtainClosure"] = amount
        transforms = np.broadcast_to(
            np.eye(4, dtype="f"), (self.env.m.ngeom, 4, 4)
        ).copy()
        transforms[:, :3, :3] = d.geom_xmat.reshape(-1, 3, 3)
        transforms[:, :3, 3] = d.geom_xpos
        # Unbound study cameras can override room lighting for a matched exposure.
        lights = (
            self.env.task_lights
            if cam.room is None and cam._task_lights is None
            else cam.task_lights
        )
        if lights != self.previous_lights:
            reuse_shadows = False
            self.previous_lights = lights
        for shader in (self.surface, self.transfer.patch):
            shader["hallOpening"] = float(d.joint("entry").qpos[0])
            shader["hallGain"] = self.hall_gain
            shader["hallBounce"] = cam.indirect
        for idx, (bid, origin) in self.entry_parts.items():
            rotation = d.xmat[bid].reshape(3, 3)
            transforms[idx, :3, :3] = rotation
            transforms[idx, :3, 3] = d.xpos[bid] - rotation @ origin
        transforms[self.rocker_id, :3, :3] = wall_controls.rotation(lights)
        # MuJoCo rotates convex meshes into principal axes. The grain,
        # visible mesh and contact shadows use the original body frame.
        cube = d.body("cube")
        transforms[self.env.block, :3, :3] = cube.xmat.reshape(3, 3)
        transforms[self.env.block, :3, 3] = cube.xpos
        for i, (piece, buf) in self.fabrics.items():
            if not piece.enabled:
                continue
            if not reuse_shadows:
                vertices = piece.draw()
                buf.write(vertices)
                if i in self.fabric_shadows:
                    shade, field = self.fabric_shadows[i]
                    shade.fill(0)
                    if self.shade_folds:
                        for j in self.fabric_shadows:
                            other = self.fabrics[j][0]
                            # The closed linen shell has a distinct normal on each
                            # side. Only the inward faces see the opposing ply.
                            if not other.enabled or (i == j and not piece.hemmed):
                                continue
                            if i != j and (piece.hemmed or other.hemmed):
                                continue
                            piece.lib.fabricShade(
                                len(other.tri),
                                other.tri.ctypes.data,
                                other.p.ctypes.data,
                                not other.body,
                                len(vertices),
                                vertices.ctypes.data,
                                not piece.body and not piece.hemmed,
                                shade.ctypes.data,
                            )
                    field.write(shade)
                if i in self.strain:
                    field, folds = self.strain[i]
                    folds.write(field.data)
            transforms[i] = np.eye(4)
        poses = transforms.transpose(0, 2, 1).copy()
        tea = self.env.tea
        if not reuse_shadows:
            self.block_map.write(tea.block_finish.film)
            self.surface["blockWake"].write(tea.block_finish.wake)
            self.surface["entryAir"].write(tea.entry_air)
            self.book_map.write(np.concatenate([b.texture() for b in tea.boards]))
            self.paper_map.write(tea.paper.texture())
            self.basin_map.write(tea.tap.basin.texture().tobytes())
            for label, cloth in tea.linens.items():
                self.wet_maps[label].write(cloth.texture())
        self.surface["tapState"] = (
            tea.tap.time,
            tea.tap.impact,
            float(d.joint("mixer").qpos[0]),
            -tea.tap.jet_end if tea.tap.caught else tea.tap.jet_end,
        )
        # Mug-local frames for ceramic reflections and the bubbles at the wall.
        planes = np.zeros((2, 4), "f")
        frames = np.zeros((2, 4, 4), "f")
        for i, cup in enumerate(tea.cups):
            body = self.env.d.body(cup.name)
            frames[i, :3, :3] = body.xmat.reshape(3, 3)
            frames[i, 3, :3] = -body.xpos @ frames[i, :3, :3]
            frames[i, 3, 3] = cup.r
            planes[i, :3] = cup.normal @ frames[i, :3, :3]
            planes[i, 3] = cup.r * (cup.level - 1.045 * planes[i, 2])
        self.surface["liquidPlane"].write(planes.tobytes())
        self.surface["cupFrame"].write(frames.tobytes())
        self.surface["spoonFilm"].write(tea.spoon.film.shader().tobytes())
        self.surface["spoonWake"].write(tea.spoon.wake.tobytes())
        self.surface["teaAge"] = tea.time + tea.drying.skipped
        mesh = tea.mesh()
        if not reuse_shadows:
            self.tray_map.write(tea.tray.stain.astype("f"))
        self.tea_count = len(mesh)
        if mesh.size:
            if mesh.nbytes > self.liquid.size:
                self.liquid.orphan(mesh.nbytes * 2)
            self.liquid.write(mesh)
        self.surface["streakCount"] = len(tea.streaks)
        if tea.streaks:
            streaks = np.zeros((32, 4), "f")
            streaks[: len(tea.streaks)] = list(tea.streaks.values())
            self.surface["streaks"].write(streaks.tobytes())
            wet = np.zeros(32, "f")
            wet[: len(tea.streaks)] = [
                tea.drying.edge_wet.get(k, 1.0) for k in tea.streaks
            ]
            self.surface["edgeWet"].write(wet.tobytes())
        self.surface["rinsing"] = tea.tap.dishes.hit
        if not reuse_shadows:
            self.dish_map.write(tea.tap.dishes.texture())
            state = tuple((cup.rinse, cup.rinse.version) for cup in tea.cups)
            if state != self.mug_state:
                self.mug_map.write(np.dstack([c.rinse.cleaned for c in tea.cups]).tobytes())
                self.mug_state = state
        state = (tea.steel, tea.steel.version)
        if state != self.steel_state:
            self.steel_map.write(tea.steel.texture())
            self.steel_state = state
        prints = tea.feet
        self.surface["wipeMap"] = prints is not None
        if prints is not None and not reuse_shadows:
            self.residue_map.write(prints.texture())
        self.surface["printCount"] = len(prints.marks) if prints else 0
        if prints and prints.marks:
            self.surface["footprints"].write(prints.shader().tobytes())
        marks = tea.drying.marks
        self.surface["traceCount"] = len(marks)
        if marks:
            traces = np.zeros((MAX_MARKS, 4), "f")
            traces[: len(marks)] = marks
            self.surface["traces"].write(traces.tobytes())
        films = tea.pools + tea.clear_pools
        self.surface["poolCount"] = len(films)
        self.surface["teaCount"] = len(tea.pools)
        self.surface["impacts"].write(tea.ripples.tobytes())
        self.surface["liquidTime"] = tea.time
        if films:
            pools = np.zeros((64, 4), "f")
            pools[: len(films)] = np.array(films)[:, [0, 1, 2, 4]]
            self.surface["pools"].write(pools.tobytes())
            depth = np.zeros(64, "f")
            depth[: len(films)] = [
                min(1.25, t[3] / (np.pi * t[4] ** 2 * FILM)) for t in films
            ]
            self.surface["filmDepth"].write(depth.tobytes())
        angle = max(d.joint(name).qpos[0] for name in ("doorChillL", "doorChillR"))
        self.surface["refrigeratorOpen"] = float(np.clip((angle - 0.012) / 0.12, 0, 1))
        self.surface["drinks"].write(
            np.array(
                [d.body(f"seltzer{i}").xpos for i in range(len(CANS))], "f"
            ).tobytes()
        )
        if self.last_flakes is not self.env.crumbs:
            self.last_flakes = self.env.crumbs
            self.surface["crustGroup"] = (
                len(self.env.fragments.state) // 2 if self.last_flakes.size else 0
            )
            if self.last_flakes.size:
                state = self.env.fragments.state
                feet = np.zeros((50, 4), "f")
                feet[: len(state)] = state[:, (0, 1, 2, 6)]
                groups = state[:, :2].reshape(2, -1, 2)
                low, high = groups.min(1), groups.max(1)
                bounds = np.hstack(((high + low) * 0.5, (high - low) * 0.5 + 0.02))
                self.surface["crustBounds"].write(bounds.astype("f").tobytes())
                self.surface["crustFeet"].write(feet.tobytes())
                crust = self.env.fragments.render_mesh()
                self.flake_count = len(crust)
                if crust.nbytes > self.flakes.size:
                    self.flakes.orphan(crust.nbytes)
                self.flakes.write(crust)
        axes = d.xmat[self.pantry_ids, 2::3]
        self.pantry[:, :3] = d.xpos[self.pantry_ids] - axes * self.bases[:, None]
        self.pantry[:, 3] = self.foot_radii * np.maximum(axes[:, 2], 0) ** 4
        self.surface["pantry"].write(self.pantry.tobytes())
        spoon = d.body("spoon")
        self.scoop[:, :3] = self.spoon_points @ spoon.xmat.reshape(3, 3).T + spoon.xpos
        self.surface["scoop"].write(self.scoop.tobytes())
        axes = d.xmat[self.ware_ids, 2::3]
        self.pottery[::2, :3] = d.xpos[self.ware_ids] - axes * self.foot_offset
        self.pottery[1::2, :3] = axes
        self.surface["vaseCenters"].write(d.xpos[self.vase_ids].astype("f").tobytes())
        self.surface["vaseUp"].write(d.xmat[self.vase_ids,2::3].astype("f").tobytes())
        self.surface["shelfFeet"].write(self.shelf_feet.update(d))
        self.surface["mugSide"].write(d.xmat[self.ware_ids[:2], 0::3].astype("f").tobytes())
        self.surface["pottery"].write(self.pottery.tobytes())
        self.surface["marks"].write(self.env.marks.tobytes())
        # Centers of equal-area patches on the live fabric grids. Bound their
        # influence before evaluating near-field occlusion on the work surfaces.
        bounds = np.zeros((2, 4), "f")
        patches = np.zeros((2, 25, 3), "f")
        for k, label in enumerate(("napkin", "towel")):
            cloth = self.env.fabrics.items[label]
            if cloth.enabled:
                xyz = cloth.p.reshape(cloth.n, cloth.n, 3)
                centers = np.linspace(0, cloth.n - 1, 11)[1::2].round().astype(int)
                patches[k] = xyz[np.ix_(centers, centers)].reshape(-1, 3)
                center = cloth.p.mean(0)
                bounds[k, :3] = center
                bounds[k, 3] = np.linalg.norm(cloth.p - center, axis=1).max() + 0.09
        self.surface["linenBounds"].write(bounds.tobytes())
        self.surface["linenPatch"].write(patches.tobytes())
        self.hand_light.update(d)
        tray = d.body(self.env.tray_body)
        pose = np.eye(4, dtype="f")
        pose[:3, :3] = tray.xmat.reshape(3, 3)
        pose[:3, 3] = tray.xpos
        self.surface["trayPose"].write(pose.T.tobytes())
        spoon = d.body("teaspoon")
        pose[:3, :3] = spoon.xmat.reshape(3, 3)
        pose[:3, 3] = spoon.xpos
        self.surface["teaspoonPose"].write(pose.T.tobytes())
        basket = d.body("basket")
        pose[:3, :3] = basket.xmat.reshape(3, 3)
        pose[:3, 3] = basket.xpos
        self.surface["stoolPose"].write(poses[self.stool_ids].tobytes())
        self.surface["basketPose"].write(pose.T.tobytes())
        self.surface["cubePose"].write(poses[self.env.block].tobytes())
        self.surface["cubeDye"] = tuple(self.env.m.geom_rgba[self.env.block,:3]**2.2)
        self.citrus[::2] = d.xpos[self.fruit_ids]
        self.citrus[1::2] = d.xmat[self.fruit_ids, 2::3]
        self.surface["citrus"].write(self.citrus.tobytes())
        # Average the lowest millimetre to avoid snapping the contact
        # shadow between single peel vertices as the fruit rolls.
        for k, (bid, peel) in enumerate(zip(self.fruit_ids, self.peels, strict=True)):
            rotation = d.xmat[bid].reshape(3, 3)
            heights = peel @ rotation[2]
            low = heights.min()
            weights = np.maximum(0.0, 0.001 + low - heights)
            self.peel_feet[k] = d.xpos[bid] + rotation @ (
                weights @ peel / weights.sum()
            )
            self.peel_feet[k, 2] = d.xpos[bid, 2] + low
        self.surface["peelFeet"].write(self.peel_feet.tobytes())
        bowl = d.body("bowl")
        self.surface["bowlFoot"].value = tuple(bowl.xpos - 0.039 * bowl.xmat[2::3])
        self.surface["bowlUp"].value = tuple(bowl.xmat[2::3])
        self.surface["bookPose"].write(poses[self.books].tobytes())
        rain = self.env.rain
        self.pane["raining"] = rain is not None
        self.wet["showerRate"] = self.pane["showerRate"] = rain.rate if rain else 0.0
        if rain is not None:
            from rain import RainMap
            if self.rain_map is None:
                self.rain_map = RainMap(ctx, self.make_program)
            ctx.disable(gl.DEPTH_TEST)
            self.rain_map.update(rain)
        ctx.enable(gl.DEPTH_TEST)
        self.surface["daylight"] = cam.daylight
        self.surface["taskLights"] = lights
        self.transfer.patch["taskLights"] = lights
        self.surface["indirect"] = cam.indirect
        self.finish["daylight"] = cam.daylight
        self.hand_light.texture.use(7)
        for unit, cube in enumerate(self.probes[int(cam.daylight)], 11):
            cube.use(unit)
        self.rug_nap.write(self.env.rug.field)
        self.nap.write(self.env.upholstery.nap)
        self.compression.write(
            np.ascontiguousarray(d.qpos[self.start : self.start + FOAM_COUNT], "f")
        )
        for program in (self.surface, self.depth, self.transfer.flux):
            program["ball"] = tuple(d.body("weight").xpos)
        self.compression.use(8)
        self.cloth.use(9)
        self.white.use(10)  # Valid atlas for opaque shadow draws before the first leaf.
        self.pillow_map.use(13)
        if not reuse_shadows:
            self.drape_frame.use()
            ctx.viewport = (0, 0, 960, 680)
            self.drape_frame.clear()
            for tile, view in enumerate(self.drape_views):
                ctx.viewport = (tile * 240, 0, 240, 680)
                self.depth["vp"].write(view)
                for i, _, caster, *_ in self.draws:
                    pad = self.pads.get(i, -1)
                    if tile < 2:
                        if i not in self.fabrics or not self.fabrics[i][0].enabled:
                            continue
                    elif pad < 0 or pad // 3 != tile - 2:
                        continue
                    self.depth["model"].write(poses[i])
                    self.depth["pad"] = pad
                    caster.render()
            ctx.viewport = self.rug_viewport
            self.depth["vp"].write(self.rug_view)
            self.depth["pad"] = -1
            for i, _, caster, *_ in self.draws:
                if i in self.fabrics and self.fabrics[i][0].enabled:
                    self.depth["model"].write(poses[i])
                    caster.render()
            if lights:
                self.kitchen_shadows(poses)
            self.hall.update(self, poses)
            self.lamp.update(self, poses)
            if cam.daylight:
                self.sky_shadow.update(self, poses)
            if cam.daylight and not self.aperture_ready:
                vp, _, fb = self.aperture
                fb.use()
                fb.clear()
                self.depth["vp"].write(vp)
                self.depth["pad"] = -1
                for i, _, caster, *_ in self.draws:
                    if (
                        not self.env.m.geom_bodyid[i]
                        and i not in self.fabrics
                        and i not in self.pads
                    ):
                        self.depth["model"].write(poses[i])
                        caster.render()
                self.aperture_ready = True

        self.drape_depth.use(14)
        for light, _, fb in (
            [] if reuse_shadows else self.lights if cam.daylight else self.lights[:3]
        ):
            if cam.daylight and fb is self.lights[1][2]:
                continue
            self.depth["vp"].write(light)
            fb.use()
            fb.clear()
            for i, _, caster, *_rest in self.draws:
                if i in self.fabrics and not self.fabrics[i][0].enabled:
                    continue
                self.depth["model"].write(poses[i])
                self.depth["pad"] = self.pads.get(i, -1)
                caster.render()
            if len(self.last_flakes):
                self.depth["model"].write(np.eye(4, dtype="f"))
                self.depth["pad"] = -1
                self.flake_shadow.render(vertices=self.flake_count)
        if not reuse_shadows:
            self.transfer.update(self, poses, cam.daylight)
        self.lamp.bind()
        self.frame.use()
        self.frame.clear()
        if self.env.robot == "taku":
            left, right = (
                self.env.m.cam(SENSORS[name]).id for name in ("head", "head_right")
            )
            camera = np.eye(4)
            camera[:3, :3] = d.cam_xmat[left].reshape(3, 3).T
            camera[:3, 3] = -camera[:3, :3] @ d.cam_xpos[left]
            self.surface["headView"].write(matrix(camera))
            self.surface["stereo"] = float(
                np.linalg.norm(d.cam_xpos[right] - d.cam_xpos[left])
            )
        if cam.sensor:
            # MuJoCo optical frames use +X right, +Y up, -Z forward. Retain roll.
            idx = self.env.m.cam(sensors(self.env.robot)[cam.sensor]).id
            eye = d.cam_xpos[idx]
            right, up, back = d.cam_xmat[idx].reshape(3, 3).T
            width, height = self.env.m.cam_resolution[idx]
            aspect = width / height
            tan = np.tan(np.radians(self.env.m.cam_fovy[idx]) * 0.5)
            # The head optics sit behind an opaque cosmetic lens shell.
            near = 0.05 if cam.sensor.startswith("head") else 0.004
            vp, rays = projection(eye, right, up, -back, tan, aspect, near, 25.0)
            focus = 0.0
        else:
            eye = cam.eye
            aspect = self.size[0] / self.size[1]
            vp, rays = lens(eye, cam.target, 10.125 / cam.mm, aspect)
            focus = float(np.linalg.norm(eye - cam.target))
        if probe is not None:
            vp = probe
        base_pose = np.eye(4, dtype="f")
        if self.env.robot == "taku":
            base = d.body("agv_base_link")
            base_pose[:3, :3] = base.xmat.reshape(3, 3)
            base_pose[:3, 3] = base.xpos
        else:
            base_pose[0, 3] = 20.
        self.surface["basePose"].write(matrix(base_pose))
        if self.mount is not None:
            mount = d.body(self.mount_body)
            # Project world coordinates onto the fixed base's local X/Y.
            pose = np.eye(4)
            pose[:3, :3] = mount.xmat.reshape(3, 3)
            pose[:3, 3] = mount.xpos
            self.surface["mountPose"].write(matrix(pose))
        for j, (_, shadow, _) in enumerate(self.lights[:3]):
            shadow.use(3 + j)
        self.aperture[1].use(6)
        self.lights[3][1].use(15)
        for key in (
            "floorMirror",
            "stoneMirror",
            "tableMirror",
            "tileMirror",
            "hobMirror",
        ):
            self.surface[key] = False

        # Alpha records world height for horizontal surfaces, separation
        # from the wall for tiles, and coverage for the black glass.
        def reflection_pass(view, frame, image, depth=(0.0, 0.0, 1.0, 0.0), levels=6):
            if probe is not None or view is None:
                return False
            frame.use()
            frame.clear(0.0, 0.0, 0.0, 0.0)
            self.surface["mirrorDepth"] = depth
            self.render_surfaces(poses, *view, mirror=True)
            self.render_pane(*view, cam.daylight, depth)
            self.lights[1][1].use(4)
            image.build_mipmaps(0, levels)
            self.lights[3][1].use(15)
            self.frame.use()
            return True

        floor = reflection_pass(
            horizontal_camera(eye, vp, FLOOR_CORNERS), self.parquet_frame, self.parquet
        )
        table = reflection_pass(
            horizontal_camera(eye, vp, TABLE_CORNERS), self.walnut_frame, self.walnut
        )
        stone = reflection_pass(
            horizontal_camera(eye, vp, STONE_CORNERS), self.stone_frame, self.stone
        )
        tile = reflection_pass(
            tile_camera(eye, vp),
            self.tile_frame,
            self.tile_view,
            (0.0, -1.0, 0.0, backsplash.FACE),
        )
        hob = reflection_pass(
            hob_camera(eye, vp), self.hob_frame, self.hob, (0.0, 0.0, 0.0, 1.0), 5
        )
        self.surface["mirrorDepth"] = (0.0, 0.0, 0.0, 0.0)
        reflected = None if probe is not None else glass_camera(eye, vp)
        if reflected is not None:
            self.glass_frame.use()
            self.glass_frame.clear(0.11, 0.09, 0.07)
            self.render_surfaces(poses, *reflected, mirror=True)
            self.frame.use()
        self.surface["floorMirror"] = floor
        self.surface["stoneMirror"] = stone
        self.surface["tableMirror"] = table
        self.surface["hobMirror"] = hob
        self.surface["tileMirror"] = tile
        self.render_surfaces(poses, eye, vp)
        if probe is None:
            # Build bloom from the room before adding the background, as
            # on a dry day. Rain must not brighten interior silhouettes.
            self.post.use()
            self.lit.build_mipmaps(0, 7)
        if rain is not None and reflected is not None:
            self.frame.use()
            self.wet["raining"] = True
            self.wet["focus"] = focus
            self.wet["vp"].write(matrix(vp))
            self.wet["eye"] = tuple(eye)
            self.wet["daylight"] = cam.daylight
            (self.day if cam.daylight else self.sky).use(0)
            self.exteriors[int(cam.daylight)].use(10)
            self.glass.use(4)
            self.rain_map.project(eye, 3, focus)
            self.rain_map.tex.use(15)
            self.wet_quad.render(mode=gl.TRIANGLE_STRIP, vertices=4)
        ctx.disable(gl.DEPTH_TEST)
        if probe is not None:
            return
        self.post.use()
        self.lit.use(0)
        self.norm.use(1)
        (self.day if cam.daylight else self.sky).use(2)
        self.exteriors[int(cam.daylight)].use(3)
        self.glass.use(4)
        self.diffuse.use(5)
        self.transfer.bind()
        self.baked.use(15)
        self.finish["solar"] = cam.daylight and self.transfer.sun
        self.finish["eye"] = tuple(eye)
        self.finish["glazing"] = reflected is not None
        self.finish["rays"].write(matrix(rays))
        self.resolve["geometry"] = 1
        self.resolve["focus"] = focus
        self.finish["sensor"] = bool(cam.sensor)
        self.resolve_view(cam, dest, aspect)

    def resolve_view(self, cam, dest, aspect=None):
        """Recompose the current view before moving the camera or updating geometry."""
        ctx = self.ctx
        self.post.use()
        self.lit.use(0)
        self.finish["transfer"] = cam.indirect and cam.world_bounce
        self.finish["indirect"] = cam.indirect and cam.local_bounce
        self.quad.render(vertices=3)
        dest.use()
        self.toned.use(0)
        if dest is ctx.screen:
            assert aspect is not None
            width, height = glfw.get_framebuffer_size(glfw.get_current_context())
            w, h = (
                min(width, round(height * aspect)),
                min(height, round(width / aspect)),
            )
            dest.clear()
            ctx.viewport = ((width - w) // 2, (height - h) // 2, w, h)
        self.blit.render(vertices=3)

    def render_pane(self, eye, vp, daylight, depth):
        """Finish the virtual view at the pane without a recursive mirror."""
        if eye[0] <= PANE_X:
            return
        self.pane["vp"].write(matrix(vp))
        self.pane["eye"] = tuple(eye)
        self.pane["daylight"] = daylight
        self.pane["mirrorDepth"] = depth
        (self.day if daylight else self.sky).use(0)
        self.exteriors[int(daylight)].use(10)
        if self.env.rain is not None:
            self.rain_map.project(eye, 4)
            self.rain_map.tex.use(15)
        self.pane_quad.render(mode=gl.TRIANGLE_STRIP, vertices=4)

    def render_surfaces(self, poses, eye, vp, mirror=False):
        self.surface["vp"].write(matrix(vp))
        self.surface["eye"] = tuple(eye)
        for i, main, _, tex, rgb, mode in self.draws:
            if i in self.fabrics and not self.fabrics[i][0].enabled:
                continue
            self.surface["model"].write(poses[i])
            self.surface["pad"] = -2 if mode == 8 else self.pads.get(i, -1)
            self.surface["material"] = mode
            self.surface["moving"] = i in self.transfer.dynamic
            self.surface["finishID"] = self.finishes.get(i, 0)
            self.surface["color"] = rgb
            if i in self.edges:
                edge, field, tiles = self.edges[i]
                self.surface["edgeGrid"] = field
                self.surface["edgeTile"] = tiles
                edge.use(10)
            elif mode in self.maps and mode < 0:
                self.maps[mode].use(10)
            elif i in self.finishes:
                self.surface["edgeGrid"] = (0.0, 0.0, 0.0, 0.0)
            else:
                self.maps[
                    2 if i == self.floor_id else 1 if mode in (2, -8, -20,-23) else 0
                ].use(10)
            tex.use(0)
            if mode == 18:
                self.block_map.use(13)
            if mode == 19:
                self.surface["jacket"] = self.jackets.get(i,-1)
                self.book_map.use(13)
            if mode == -26:
                self.paper_map.use(13)
            if mode in (12, -3):
                self.wet_maps[self.fabrics[i][0].name].use(13)
            floor = i == self.floor_id
            bench = self.mount is not None and mode == 2 and not floor
            if bench:
                self.mount.use(8)
            elif floor or i == self.rug_id:
                self.ground.use(8)
            if mode == 25 and not mirror:
                self.hob.use(10)
            if mode == 14:
                self.basin_map.use(13)
            if mode == 21:
                (self.mug_map if i in self.mug_geoms else self.dish_map).use(13)
            if mode == -9:
                self.tray_map.use(13)
            if mode == 22:
                self.steel_map.use(13)
            if mode in (2, 16, 25):
                self.residue_map.use(13)
            if i in self.pads:
                self.nap.use(13)
            if i == self.rug_id:
                self.rug_nap.use(13)
            if floor:
                self.fringe_shadow.use(13)
                if not mirror:
                    self.parquet.use(9)
            elif mode == -2 and not mirror:
                self.tile_view.use(9)
            elif mode == 16 and not mirror:
                self.stone.use(9)
            elif mode == 2 and not mirror:
                self.walnut.use(9)
            main.render()
            if bench or floor or i == self.rug_id:
                self.compression.use(8)
            if (floor or mode in (-2, 2, 16)) and not mirror:
                self.cloth.use(9)
            if (
                floor
                or i == self.rug_id
                or i in self.pads
                or mode in (18, 19, -26, 12, -3, 2, 16, 25, 21, 14, 22, -9)
            ):
                self.pillow_map.use(13)
        if len(self.last_flakes):
            self.surface["model"].write(np.eye(4, dtype="f"))
            self.surface["pad"] = -1
            self.surface["material"] = -1
            self.surface["moving"] = False
            self.surface["finishID"] = 0
            self.surface["color"] = (1.0, 1.0, 1.0)
            self.white.use(0)
            self.flake_mesh.render(vertices=self.flake_count)
        if self.tea_count:
            self.surface["model"].write(np.eye(4, dtype="f"))
            self.surface["pad"] = -1
            self.surface["material"] = 15
            self.surface["moving"] = True
            self.surface["finishID"] = 0
            self.surface["color"] = (0.19, 0.08, 0.027)
            if (
                self.env.tea.air
                or self.env.tea.tray.active
                or self.env.tea.spoon.volume
                or self.env.tea.tap.flight
                or self.env.tea.tap.basket.volume
                or self.env.tea.tap.spray
                or self.env.tea.tap.delivered
                or self.env.tea.tap.dishes.active
            ) and not mirror:
                self.ctx.copy_framebuffer(self.behind_frame, self.opaque)
                self.frame.use()
                self.behind.use(0)
            else:
                self.white.use(0)
            self.spoon_tree.use(13)
            self.tea_mesh.render(vertices=self.tea_count)
            self.pillow_map.use(13)


def window(visible):
    if not glfw.init():
        raise RuntimeError("GLFW needs a graphical session")
    for hint, val in [
        (glfw.VISIBLE, visible),
        (glfw.CONTEXT_VERSION_MAJOR, 4),
        (glfw.CONTEXT_VERSION_MINOR, 1),
        (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE),
        (glfw.OPENGL_FORWARD_COMPAT, 1),
        (glfw.RESIZABLE, 1),
    ]:
        glfw.window_hint(hint, val)
    w = glfw.create_window(1120, 630, "Habitat", None, None)
    if not w:
        raise RuntimeError("Cannot create OpenGL context")
    glfw.make_context_current(w)
    glfw.swap_interval(int(visible))
    return w, gl.create_context()


# Leave physics running with the last joint targets after retraction so a
# freely rolling pillow can finish rocking, including in interactive replays.
SETTLE_TICKS = 30
PILLOW_TICKS = {"so101": 530, "piper": 490, "taku": 567}


def settling(controls):
    for stage, target in controls:
        yield stage, target
    for _ in range(SETTLE_TICKS):
        yield "settle", target


class Playback:
    def __init__(self, env, mess="tidy", layout=0, serving=None, closure=0.0, household=False, clouds=0.0, rain=0.0):
        self.rain = rain
        self.clouds = clouds
        self.random_curtains = closure == "random"
        self.pads = {}  # The live renderer supplies sofa hit regions when attached.
        self.closure = closure
        self.serving = serving
        self.mess, self.layout = mess, layout
        self.env = env
        self.next_robot = None
        self.next_pillow = env.bench_pillow
        self.next_flat = env.flat
        self.next_cloth = self.next_wet = False
        self.next_sofa = self.next_household = False
        self.home_view = 8 if env.humanoid else {"taku": 0, "so101": 6, "piper": 7}[env.robot]
        self.camera = Camera(self.home_view, room=env)
        self.reset(cloth=env.bench_pillow, household=household)
        self.paused = False
        self.cursor = None

    def reset(self, cushion=False, cloth=False, pillow=False, sofa=False, wet=False, household=False):
        household = household or self.env.humanoid
        self.household = household
        self.drive_key = None
        self.gesture = None
        self.guided_spoon = None
        self.pad_sweep = False
        self.cooling_ticks = 0
        self.wet = wet
        self.env.reset(
            seed=3,
            options={
                "cloth": cloth,
                "sofa": sofa,
                "stage_sofa": pillow or cushion,
                "household": household,
                "mess": self.mess,
                "rain": self.rain,
                "clouds": self.clouds,
                "curtains": "random" if self.random_curtains else self.closure,
                **({"serving": self.serving} if self.serving is not None else {}),
                "task_lights": self.env.task_lights,
                "layout": self.layout,
            },
        )
        self.closure = self.env.curtains
        self.cloud_elapsed = 2.0
        self.sofa = sofa
        self.grab = None
        self.squeeze = False
        self.held_piece = None
        self.manual = household
        if household:
            self.hold = self.env.normalize(self.env.d.ctrl)
        self.selected_joint = (
            self.env.m.actuator("astribot_arm_right_joint_1").id if self.env.humanoid else 0
        )
        self.cushion = cushion
        self.pillow = pillow
        self.cloth = cloth
        self.controls = (
            iter(())
            if household
            else drop(self.env)
            if cushion
            else reach(self.env)
            if self.env.robot != "taku"
            else motion(self.env, cloth)
        )
        if cloth:
            if self.env.robot != "taku":
                self.controls = gather(self.env)
            if self.env.bench_pillow:
                self.controls = settling(self.controls)
            elif wet:
                self.controls = spill(self.env, self.controls)
            self.camera.sensor = None
            self.camera.eye = np.array([1.23, -0.66, 1.066])
            self.camera.target = np.array([0.748, -0.29, 0.834])
            self.camera.mm = 35
            if self.env.robot != "taku":
                x = 0.85 if self.env.robot == "so101" else 0.69
                self.camera.eye = np.array([x - 0.35, -0.985, 1.085])
                self.camera.target = np.array([x + 0.06, -0.21, 0.878])
                self.camera.mm = 33
        if sofa:
            from sofa_robot import carry

            self.controls = carry(self.env)
            self.camera.sensor = None
            self.camera.eye = np.array([-0.93, -1.91, 1.32])
            self.camera.target = np.array([-2.37, 0.28, 0.765])
            self.camera.mm = 41
        if pillow:
            self.controls = compress(self.env)
            self.camera.sensor = None
            self.camera.eye = np.array([-1.548, -0.73, 1.015])
            self.camera.target = np.array([-2.71, -1.327, 0.804])
            self.camera.mm = 37
        if cushion:
            self.camera.sensor = None
            self.camera.eye = np.array([-1.26, 0.13, 1.02])
            self.camera.target = np.array([-2.45, 0.64, 0.685])
            self.camera.mm = 34
        self.finished = False
        self.accumulator = 0.0

    def step(self):
        if self.manual:
            self.env.d.xfrc_applied[:] = 0
            self.env.d.qfrc_applied[:] = 0
            if self.guided_spoon is not None and (
                self.grab or next(self.guided_spoon, None) is None
            ):
                self.guided_spoon = None
            if self.cooling_ticks:
                for key in JOINTS:
                    pull(
                        self.env.d,
                        key,
                        (0.434 if key == "drawerIce" else 1.47) if self.opening else 0,
                    )
                self.cooling_ticks -= 1
            if self.grab:
                bid, anchor, start, scale = self.grab
                m, d = self.env.m, self.env.d
                name = m.body(bid).name
                dx, dy = np.subtract(self.cursor, start)
                if self.held_piece:
                    self.held_piece.target[:] = self.pick_point + scale @ np.array(
                        [dx, -dy]
                    )
                if name in ("entry", "lever"):
                    entry.pull(d, name, anchor, dx, dy)
                elif name == "mixer":
                    self.env.tea.tap.setting = np.clip(
                        (anchor + dy * 0.009) / TRAVEL, 0, 1
                    )
                elif name.startswith("blade"):
                    target = anchor + scale @ np.array([dx, -dy])
                    point = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ self.blade_point
                    # Scale the force to each stalk's spring and lever arm.
                    gain, limit = 6.0, 0.38
                    if name.startswith("blade_"):
                        spring = m.jnt_stiffness[m.body_jntadr[bid]]
                        arm = max(0.02, np.linalg.norm(self.blade_point))
                        gain = min(gain, 1.8 * spring / arm**2)
                        limit = min(limit, 0.48 * spring / arm)
                    force = (target - point) * gain
                    force *= min(1.0, limit / max(1e-9, np.linalg.norm(force)))
                    d.xfrc_applied[bid, :3] = force
                    d.xfrc_applied[bid, 3:] = np.cross(point - d.xipos[bid], force)
                elif name.startswith(("drawer", "door")):
                    slide = name.startswith("drawer")
                    goal = np.clip(
                        anchor + dy * (0.003 if slide else 0.009),
                        0,
                        0.44 if slide else 1.52,
                    )
                    pull(d, name, goal)
                elif self.held_piece and not bid:
                    pass
                elif self.held_piece and self.squeeze:
                    piece = self.held_piece
                    shift = piece.target - self.pick_point
                    load = shift * 155
                    d.xfrc_applied[self.corner, :3] = load / max(
                        1, np.linalg.norm(load) / 16
                    )
                    d.xfrc_applied[bid, :3] = -d.xfrc_applied[self.corner, :3]
                elif name.startswith("receipt"):
                    import receipt

                    receipt.pull(m, d, bid, anchor + scale @ np.array([dx, -dy]))
                elif name.startswith(("seat", "back")):
                    # Reproject onto the unloaded face, so the point of
                    # pressure stays under the cursor at oblique angles.
                    panel = self.env.upholstery.panel[bid]
                    delta = anchor + scale @ np.array([dx, -dy]) - self.camera.eye
                    axis = 0 if panel >= 3 else 2
                    if abs(delta[axis]) > 1e-6:
                        t = (anchor[axis] - self.camera.eye[axis]) / delta[axis]
                        if t > 0:
                            self.env.upholstery.press(
                                d, panel, self.camera.eye + t * delta
                            )
                else:
                    target = anchor + scale @ np.array([dx, -dy])
                    if self.squeeze and name.startswith("cap"):
                        # Lift vertically off the bead before allowing lateral
                        # motion. Keep the forces bounded like other grab targets.
                        across = scale[:, 0].copy()
                        across[2] = 0.0
                        target = (
                            anchor
                            + across * dx
                            + [0, 0, np.clip(-dy * 0.001, -0.2, 0.25)]
                        )
                    elif self.squeeze and name.startswith(("plate", "stored_plate")):
                        # Support the centre while tipping slowly about world Y.
                        angle = np.clip(dx * 0.0015, -0.8, 0.8)
                        desired = np.array([np.sin(angle), 0.0, np.cos(angle)])
                        omega = d.cvel[bid, :3]
                        d.xfrc_applied[bid, 3:] = np.clip(
                            1.12 * np.cross(d.xmat[bid, 2::3], desired) - 0.034 * omega,
                            -0.32,
                            0.32,
                        )
                        target = anchor + [0, 0, np.clip(-dy * 0.001, 0, 0.36)]
                    elif self.squeeze and name in ("cup", "counter_cup"):
                        from tea import tip

                        target = tip(d, bid, anchor, dx, dy)
                    acc = (
                        112 * (target - d.xpos[bid])
                        - 19 * d.joint("free_" + name).qvel[:3]
                        + [0, 0, 9.81]
                    )
                    d.xfrc_applied[bid, :3] = (
                        m.body_subtreemass[bid]
                        * acc
                        / max(1.0, np.linalg.norm(acc) / 22.0)
                    )
                if self.held_piece and bid:
                    # Let the hand lead the filling slightly without stretching
                    # a single node across the shell during a fast cursor move.
                    piece = self.held_piece
                    node = piece.grab
                    origin = (
                        piece.base[node] @ d.xmat[bid].reshape(3, 3).T
                        + piece.weights[node] @ d.xpos[piece.cells]
                    )
                    stretch = piece.target - origin
                    piece.target[:] = origin + stretch / max(
                        1.0, np.linalg.norm(stretch) / 0.018
                    )
            if self.gesture is not None:
                self.hold = next(self.gesture, None)
                if self.hold is None:
                    self.gesture = None
                    self.hold = self.env.normalize(self.env.m.key("home").ctrl)
            self.env.step(self.hold)
            return
        if not self.finished:
            control = next(self.controls, None)
            if control is None:
                self.finished = True
            else:
                _, u = control
                _, _, done, timeout, self.info = self.env.step(self.env.normalize(u))
                self.finished = done or timeout
            if self.finished and (self.env.tea.tap.setting or self.env.tea.tap.flight):
                self.hold = self.env.normalize(self.env.d.ctrl)
                self.manual = True
                self.finished = False

    def on_key(self, w, key, scan, action, mods):
        if self.env.robot == "s1" and key in (glfw.KEY_Z, glfw.KEY_COMMA, glfw.KEY_PERIOD):
            if action == glfw.PRESS:
                self.gesture = None
                self.drive_key = key
                self.paused = False
                if key == glfw.KEY_Z:
                    sign = -1 if mods & glfw.MOD_SHIFT else 1
                    speeds = sign * np.array([-1., 1., -1., 1.])
                elif mods & glfw.MOD_SHIFT:
                    speeds = (1 if key == glfw.KEY_PERIOD else -1) * np.array([1., 1., -1., -1.])
                else:
                    speeds = np.full(4, 1 if key == glfw.KEY_PERIOD else -1)
                self.hold[:4] = speeds / self.env.hi[:4]
            elif key == self.drive_key and action == glfw.RELEASE:
                self.drive_key = None
                self.hold[:4] = 0
            return
        if (
            self.env.robot != "taku"
            and action in (glfw.PRESS, glfw.REPEAT)
            and key in (glfw.KEY_LEFT, glfw.KEY_RIGHT, glfw.KEY_UP, glfw.KEY_DOWN)
        ):
            if key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
                self.selected_joint = (
                    self.selected_joint + (1 if key == glfw.KEY_RIGHT else -1)
                ) % self.env.m.nu
            else:
                if not self.manual:
                    self.hold = self.env.normalize(self.env.d.ctrl)
                self.manual = True
                self.paused = self.finished = False
                self.gesture = None
                step = 0.004 if mods & glfw.MOD_SHIFT else 0.02
                j = self.selected_joint
                self.hold[j] = np.clip(
                    self.hold[j] + (step if key == glfw.KEY_UP else -step), -1, 1
                )
            if w:
                glfw.set_window_title(
                    w,
                    f"Habitat   ·   {LABELS[self.env.robot]}   ·   {self.env.names[self.selected_joint]}      ← → Select      ↑ ↓ Move      Tab  Switch robot",
                )
            return
        if action != glfw.PRESS:
            return
        if self.env.humanoid and key == glfw.KEY_R:
            self.reset(household=True)
            self.gesture = humanoids.gesture(self.env)
            self.paused = False
            return
        if self.env.humanoid and (
            key in (glfw.KEY_G, glfw.KEY_H, glfw.KEY_C, glfw.KEY_P)
            or (key == glfw.KEY_T and mods & glfw.MOD_SHIFT)
        ):
            if w:
                glfw.set_window_title(w, "Humanoid exploration   ·   Use arrows for joints or Tab for grasp demos")
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(w, True)
        elif (
            key == glfw.KEY_H
            and (
                not self.env.bench_pillow
                or self.env.flat != bool(mods & glfw.MOD_SHIFT)
            )
        ) or (self.env.bench_pillow and key in (glfw.KEY_G, glfw.KEY_R, glfw.KEY_E)):
            self.next_robot = self.env.robot
            self.next_household = key == glfw.KEY_E
            self.next_pillow = key == glfw.KEY_H
            self.next_flat = self.next_pillow and bool(mods & glfw.MOD_SHIFT)
            self.next_cloth = key == glfw.KEY_G
            self.next_wet = self.next_cloth and bool(mods & glfw.MOD_SHIFT)
            glfw.set_window_should_close(w, True)
        elif key == glfw.KEY_TAB:
            self.next_household = self.household
            self.next_cloth = self.cloth
            self.next_wet = self.wet
            self.next_robot = ROBOTS[
                (ROBOTS.index(self.env.robot) + (-1 if mods & glfw.MOD_SHIFT else 1))
                % len(ROBOTS)
            ]
            if self.next_robot in humanoids.FILES:
                self.next_pillow = self.next_flat = self.next_cloth = self.next_wet = False
                self.next_household = True
            glfw.set_window_should_close(w, True)
        elif key == glfw.KEY_Q:
            self.camera.sensor = None
            close = bool(mods & glfw.MOD_SHIFT)
            self.camera.eye = np.array(
                [2.984, 0.189, 1.22] if close else [1.33, 0.36, 1.33]
            )
            self.camera.target = np.array(
                [3.391, 0.528, 1.035] if close else [3.26, 0.91, 1.11]
            )
            self.camera.mm = 43 if close else 20
        elif key == glfw.KEY_X:
            self.env.tea.dry(3600 * (12 if mods & glfw.MOD_SHIFT else 1))
            if w:
                self.title(w)
        elif key == glfw.KEY_D and mods & glfw.MOD_SHIFT:
            self.camera.daylight = True
            level = self.env.clouds if self.clouds == "random" else self.clouds
            self.clouds = (np.floor(2 * level) + 1) % 3 / 2
            self.cloud_start = self.env.clouds
            self.cloud_elapsed = 0.0
            if w:
                self.title(w)
        elif key == glfw.KEY_D:
            self.camera.daylight = not self.camera.daylight
        elif key == glfw.KEY_U and mods & glfw.MOD_SHIFT:
            self.camera.sensor = None
            self.camera.target = np.array(wall_controls.PIVOT)
            self.camera.eye = self.camera.target + [-0.116, -0.484, 0.047]
            self.camera.mm = 42
        elif key == glfw.KEY_U:
            self.camera.task_lights = not self.camera.task_lights
        elif key == glfw.KEY_B:
            self.camera.indirect = not self.camera.indirect
        elif key == glfw.KEY_V:
            self.random_curtains = False
            if mods & glfw.MOD_SHIFT:
                self.closure = (np.ceil(self.closure * 2) - 1) % 3 / 2
            else:
                self.closure = (np.floor(self.closure * 2) + 1) % 3 / 2
        elif key == glfw.KEY_W and mods & glfw.MOD_SHIFT:
            self.rain = 0.0 if self.env.rain else 1.0
            self.env.set_rain(self.rain)
            if w:
                self.title(w)
        elif key == glfw.KEY_W:
            self.camera.sensor = None
            self.camera.eye = np.array([-0.93, -1.23, 1.55])
            self.camera.target = np.array([-3.32, -0.8, 1.62])
            self.camera.mm = 28
        elif key == glfw.KEY_M:
            if mods & glfw.MOD_SHIFT:
                self.mess = LEVELS[(LEVELS.index(self.mess) + 1) % len(LEVELS)]
            else:
                self.layout += 1
                if self.mess == "tidy":
                    self.mess = "slight"
            # Keep the inspection view even for tasks with a camera preset.
            view = self.camera
            self.camera = Camera(room=self.env)
            self.reset(self.cushion, self.cloth, self.pillow, self.sofa, self.wet, self.household)
            self.camera = view
            if w:
                self.title(w)
        elif key == glfw.KEY_O:
            self.camera.sensor = None
            self.camera.eye = np.array([2.92, -1.13, 1.20])
            self.camera.target = np.array([1.15, 0.0, 0.46])
            self.camera.mm = 29
        elif key == glfw.KEY_Y and mods & glfw.MOD_SHIFT:
            self.camera.sensor = None
            self.camera.eye = np.array([2.25, 1.78, 1.54])
            self.camera.target = np.array([2.23, 2.54, 0.95])
            self.camera.mm = 27
        elif key == glfw.KEY_T and mods & glfw.MOD_SHIFT and not self.env.bench_pillow:
            from pad_sweep import closeup, desktop, mobile

            self.mess, self.layout = "busy", 7
            self.reset()
            self.controls = (mobile if self.env.robot == "taku" else desktop)(self.env)
            self.pad_sweep = True
            self.paused = False
            closeup(self.camera, self.env)
            if w:
                self.title(w)
        elif key in (glfw.KEY_T, glfw.KEY_Y):
            self.camera.sensor = None
            table = key == glfw.KEY_T
            self.camera.eye = np.array(
                [0.14, -1.09, 1.54] if table else [0.33, 1.35, 1.676]
            )
            self.camera.target = np.array(
                [0.875, -0.242, 0.765] if table else [0.869, 2.51, 1.005]
            )
            self.camera.mm = 32 if table else 30
        elif key == glfw.KEY_A and mods & glfw.MOD_SHIFT:
            self.camera.sensor = None
            self.camera.eye = np.array([-0.17, 1.46, 1.44])
            self.camera.target = np.array([-0.435, 2.58, 1.11])
            self.camera.mm = 47
        elif key == glfw.KEY_A:
            self.camera.sensor = None
            self.camera.eye = np.array([-0.45, 1.81, 1.42])
            self.camera.target = np.array([-0.51, 2.34, 1.0])
            self.camera.mm = 46
        elif key == glfw.KEY_N:
            self.camera.sensor = None
            x = -1.20 if mods & glfw.MOD_SHIFT else -.08
            self.camera.eye = np.array([x, 1.20, 1.82])
            self.camera.target = np.array([x, 2.68, 2.04])
            self.camera.mm = 26
        elif key == glfw.KEY_L:
            self.camera.sensor = None
            shelf = bool(mods & glfw.MOD_SHIFT)
            self.camera.eye = np.array(
                [-1.85, 1.877, 1.364] if shelf else [0.723, -0.854, 1.16]
            )
            self.camera.target = np.array(
                [-1.52, 2.603, 1.092] if shelf else [1.054, -0.548, 0.775]
            )
            self.camera.mm = 39 if shelf else 37
        elif key == glfw.KEY_F:
            self.camera.sensor = None
            self.camera.eye = np.array([-2.21, 0.44, 1.52])
            self.camera.target = np.array([-2.27, 2.42, 1.026])
            self.camera.mm = 15.2
            if mods & glfw.MOD_SHIFT:
                self.hold = self.env.normalize(self.env.d.ctrl)
                self.manual = True
                self.paused = self.finished = False
                self.opening = (
                    not self.opening
                    if self.cooling_ticks
                    else self.env.d.joint("doorChillL").qpos[0] < 0.72
                )
                self.cooling_ticks = 84
        elif key == glfw.KEY_I:
            import mujoco as mj

            self.mess, self.layout = "busy", 18
            self.reset()
            self.env.d.joint("free_plate4").qpos[:] = [0.23, 2.53, 0.770, 1, 0, 0, 0]
            mj.mj_forward(self.env.m, self.env.d)
            self.hold = self.env.normalize(self.env.d.ctrl)
            self.manual = True
            self.paused = False
            self.camera.sensor = None
            self.camera.eye = np.array([0.40, 2.24, 1.167])
            self.camera.target = np.array([0.23, 2.53, 0.776])
            self.camera.mm = 52
        elif key == glfw.KEY_K and mods & glfw.MOD_SHIFT:
            tap = self.env.tea.tap
            tap.setting = 0.0 if tap.setting else 1.0
            if self.finished:
                self.manual = True
                self.finished = False
                self.hold = self.env.normalize(self.env.d.ctrl)
            self.paused = False
        elif key == glfw.KEY_K:
            self.camera.sensor = None
            self.camera.eye = np.array([0.78, 1.76, 1.51])
            self.camera.target = np.array([0.22, 2.51, 1.045])
            self.camera.mm = 28
        elif key in (glfw.KEY_9, glfw.KEY_0):
            self.camera.preset(4 if key == glfw.KEY_9 else 5)
        elif key == glfw.KEY_J:
            if self.env.bench_pillow or self.env.robot != "taku":
                self.next_robot = "taku"
                self.next_pillow = self.next_flat = False
                self.next_sofa = True
                glfw.set_window_should_close(w, True)
            else:
                self.reset(sofa=True)
                self.paused = False
        elif key == glfw.KEY_P:
            self.reset(pillow=True)
            self.paused = False
        elif key in (glfw.KEY_G, glfw.KEY_H):
            self.reset(
                cloth=True, wet=key == glfw.KEY_G and bool(mods & glfw.MOD_SHIFT)
            )
            self.paused = False
        elif key == glfw.KEY_C:
            self.reset(True)
            self.paused = False
        elif key == glfw.KEY_S:
            from scoop_demo import guide

            self.mess, self.layout, self.serving = "busy", 7, 1.0
            self.reset()
            self.hold = self.env.normalize(self.env.d.ctrl)
            self.manual = True
            self.paused = False
            self.guided_spoon = guide(self.env, bool(mods & glfw.MOD_SHIFT))
            self.camera.sensor = None
            center = self.env.d.body("cup").xpos
            self.camera.target = center + [-0.018, 0.025, 0.045]
            self.camera.eye = self.camera.target + [-0.265, -0.179, 0.341]
            self.camera.mm = 48
        elif key == glfw.KEY_SPACE:
            if self.finished and self.pad_sweep:
                self.on_key(w, glfw.KEY_T, 0, glfw.PRESS, glfw.MOD_SHIFT)
            elif self.finished:
                self.reset(self.cushion, self.cloth, self.pillow, self.sofa, self.wet, self.household)
                self.paused = False
            else:
                self.paused = not self.paused
        elif key == glfw.KEY_E:
            self.reset(household=True)
            self.paused = False
            if w:
                self.title(w)
        elif key == glfw.KEY_R:
            if self.cushion or self.cloth or self.pillow or self.sofa:
                self.camera.preset(self.home_view)
            self.reset()
            self.paused = False
        elif glfw.KEY_5 <= key <= glfw.KEY_8:
            names = tuple(sensors(self.env.robot))
            if key - glfw.KEY_5 < len(names):
                self.camera.sensor = names[key - glfw.KEY_5]
        elif glfw.KEY_1 <= key <= glfw.KEY_4:
            self.camera.preset(
                self.home_view
                if key == glfw.KEY_4 and self.home_view
                else key - glfw.KEY_1
            )

    def pick(self, w, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if action == glfw.RELEASE:
            if self.held_piece:
                self.held_piece.grab = -1
            self.held_piece = None
            self.grab = None
            return
        if self.camera.sensor or not mods & glfw.MOD_ALT:
            return
        width, height = glfw.get_window_size(w)
        if min(width, height) <= 0:
            return
        self.cursor = glfw.get_cursor_pos(w)
        self.squeeze = bool(mods & glfw.MOD_SHIFT)
        self.select(self.cursor, (width, height))

    def select(self, cursor, size):
        import mujoco as mj

        cam = self.camera
        m, d = self.env.m, self.env.d
        _, rays = lens(cam.eye, cam.target, 10.125 / cam.mm, 16 / 9)
        h = min(size[1], size[0] * 9 / 16)
        pixel = rays[:, :2] * 2 / np.array([h * 16 / 9, h])
        ray = rays[:, 2] + pixel @ ((np.array(cursor) - np.array(size) / 2) * [1, -1])
        index = np.array([-1], dtype=np.int32)
        t = mj.mj_ray(
            m, d, cam.eye, ray, np.array([1, 1, 1, 0, 0, 0], np.uint8), 1, -1, index
        )
        for piece in self.env.fabrics.items.values():
            dist, node = piece.hit(cam.eye, ray)
            if np.isfinite(dist) and (t < 0 or dist < t):
                self.held_piece = piece
                t = dist
                selected = node
        if self.held_piece:
            piece = self.held_piece
            if self.env.fabrics.pinch.piece is piece:
                self.env.fabrics.pinch.release()
            piece.grab = selected
            self.pick_point = piece.p[selected].copy()
            bid = piece.body
            if bid:
                self.corner = piece.cells[np.argmax(piece.weights[selected])]
            piece.target[:] = self.pick_point
            self.hold = self.env.normalize(d.ctrl)
            self.grab = bid, d.xpos[bid].copy(), cursor, pixel * t
            self.manual = True
            self.finished = self.paused = False
            return
        if t < 0:
            return
        geom = index[0]
        if m.geom(geom).name == wall_controls.ROCKER:
            self.camera.task_lights = not self.camera.task_lights
            return
        bid = m.geom_bodyid[geom]
        panel = self.pads.get(geom, -1)
        if panel >= 0:
            x, y, z = cam.eye + t * ray
            back = panel >= 3
            row = np.clip(int((z - 0.55) / 0.13 if back else (x + 2.95) / 0.175), 0, 3)
            col = np.clip(round((y - CENTERS[panel % 3]) / 0.176) + 2, 0, 4)
            bid = m.body(f"{'back' if back else 'seat'}{panel % 3}_{row}_{col}").id
        elif (
            bid == 0
            or m.body_jntadr[bid] < 0
            or not m.joint(m.body_jntadr[bid]).name.startswith(
                ("free_", "door", "drawer", "mixer", "bend", "fold", "entry", "lever")
            )
        ):
            return
        self.hold = self.env.normalize(d.ctrl)
        name = m.body(bid).name
        if name in JOINTS:
            self.cooling_ticks = 0
        anchor = (
            d.joint(name).qpos[0]
            if name.startswith(("door", "drawer", "mixer", "entry", "lever"))
            else d.xpos[bid].copy()
        )
        if panel >= 0 or name.startswith("blade"):
            anchor = cam.eye + t * ray
        if name.startswith("blade"):
            self.blade_point = d.xmat[bid].reshape(3, 3).T @ (anchor - d.xpos[bid])
        self.grab = bid, anchor, cursor, pixel * t
        self.manual = True
        self.finished = self.paused = False

    def mouse(self, w, x, y):
        if self.cursor is not None and not self.grab:
            dx, dy = x - self.cursor[0], y - self.cursor[1]
            pan = glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_RIGHT) or glfw.get_key(
                w, glfw.KEY_LEFT_SHIFT
            )
            if glfw.get_mouse_button(
                w, glfw.MOUSE_BUTTON_LEFT
            ) or glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_RIGHT):
                self.camera.drag(dx, dy, pan)
        self.cursor = (x, y)

    def advance_clouds(self, seconds):
        if self.cloud_elapsed >= 2:
            return
        self.cloud_elapsed += seconds
        t = min(1.0, self.cloud_elapsed / 2.0)
        blend = t * t * (3 - 2 * t)
        self.env.clouds = (1 - blend) * self.cloud_start + blend * self.clouds

    def title(self, w):
        if self.env.humanoid:
            drive = "   Z Drive   , . Turn" if self.env.robot == "s1" else ""
            glfw.set_window_title(
                w, f"Habitat  ·  {LABELS[self.env.robot]}   ·   {self.mess} #{self.layout}"
                f"    R Reach   E Reset   4 Body   5 Head   6 / 7 Wrists   Arrows Joints{drive}   Tab Robot"
            )
            return
        weather = self.env.clouds if self.clouds == "random" else self.clouds
        hours = self.env.tea.drying.skipped / 3600
        dry = f"Drying +{hours:g}h" if hours else "X Dry"
        glfw.set_window_title(
            w,
            f"Habitat  ·  {LABELS[self.env.robot]}   ·   {self.mess} #{self.layout}     ⇧W {'Rain' if self.env.rain else 'Dry'}   ⇧D Clouds {weather:.0%}   E Explore   R Demo   ⇧K Tap   V Curtains   M Shuffle   ⇧M Mess   T Table   Y Kitchen   {dry}   Tab Robot   H Pillow   G Napkin",
        )

    def loop(self, w, r, seconds):
        self.pads = r.pads
        glfw.set_mouse_button_callback(w, self.pick)
        glfw.set_cursor_pos_callback(w, self.mouse)
        glfw.set_scroll_callback(w, lambda _, x, y: self.camera.zoom(y))
        glfw.set_key_callback(w, self.on_key)
        self.title(w)
        glfw.show_window(w)
        start = last = time.perf_counter()
        count = 0
        while not glfw.window_should_close(w):
            glfw.poll_events()
            if glfw.window_should_close(w):
                break
            now = time.perf_counter()
            self.advance_clouds(now - last)
            self.env.curtains += np.clip(
                self.closure - self.env.curtains,
                -0.65 * (now - last),
                0.65 * (now - last),
            )
            if not self.paused and not self.finished:
                self.accumulator += min(now - last, 0.15)
                while self.accumulator >= 0.02:
                    self.step()
                    self.accumulator -= 0.02
            last = now
            r.draw(self.camera, r.ctx.screen)
            if seconds and count == 15:
                snapshot(r.ctx.screen, "outputs/window.png")
            glfw.swap_buffers(w)
            count += 1
            if seconds and now - start >= seconds:
                break
            if (self.paused or self.finished) and not seconds:
                glfw.wait_events()
                last = time.perf_counter()
                continue
            remaining = (1 / 60) - (time.perf_counter() - now)
            if remaining > 0:
                time.sleep(remaining)
        print(
            "Presented",
            count,
            "frames at",
            round(count / (time.perf_counter() - start), 1),
            "fps,",
            self.env.task.steps,
            "control ticks",
        )


def snapshot(fb, path):
    Image.frombytes("RGB", fb.size, fb.read()).transpose(
        Image.Transpose.FLIP_TOP_BOTTOM
    ).save(path)


def verify(r, play):
    out = r.ctx.simple_framebuffer(r.size)
    for _ in range(384):
        play.step()
    for i in range(4):
        play.on_key(None, glfw.KEY_1 + i, 0, glfw.PRESS, 0)
        np.testing.assert_allclose(play.camera.eye, VIEWS[i][0])
        r.draw(play.camera, out)
        snapshot(out, f"outputs/gpu{i}.png")
    play.camera.preset(0)
    play.on_key(None, glfw.KEY_B, 0, glfw.PRESS, 0)
    r.draw(play.camera, out)
    snapshot(out, "outputs/direct.png")
    play.on_key(None, glfw.KEY_B, 0, glfw.PRESS, 0)
    play.on_key(None, glfw.KEY_D, 0, glfw.PRESS, 0)
    r.draw(play.camera, out)
    snapshot(out, "outputs/night.png")
    play.on_key(None, glfw.KEY_D, 0, glfw.PRESS, 0)
    play.on_key(None, glfw.KEY_W, 0, glfw.PRESS, 0)
    for day in (True, False):
        play.camera.daylight = day
        r.draw(play.camera, out)
        snapshot(out, "outputs/Window.png" if day else "outputs/Twilight.png")
    play.camera.daylight = True
    # The virtual camera must project the four physical corners exactly
    # onto the reflection buffer, even at grazing incidence.
    for pos in (play.camera.eye, np.array([-0.48, 1.63, 1.12])):
        vp, _ = lens(pos, np.array([-3.32, -0.8, 1.69]), 0.6, 1.6)
        virtual, plane = glass_camera(pos, vp)
        points = PANE_CORNERS @ plane.T
        np.testing.assert_allclose(
            points[:, :2] / points[:, 3:],
            [[-1, -1], [-1, 1], [1, -1], [1, 1]],
            atol=1e-6,
        )
        np.testing.assert_allclose((virtual[0] + pos[0]) / 2, PANE_X)
    play.on_key(None, glfw.KEY_K, 0, glfw.PRESS, 0)
    r.draw(play.camera, out)
    snapshot(out, "outputs/Basin.png")
    play.camera.drag(30, -20, False)
    play.camera.drag(10, 20, True)
    play.camera.zoom(3)
    r.draw(play.camera, out)
    assert np.isfinite(play.camera.eye).all()
    play.camera.preset(0)
    r.ctx.finish()
    start = time.perf_counter()
    for _ in range(120):
        play.step()
        r.draw(play.camera, out)
        out.read(viewport=(r.size[0] // 2, r.size[1] // 2, 1, 1))
    r.ctx.finish()
    rate = 120 / (time.perf_counter() - start)
    for _ in range(50):
        play.step()
    assert play.info["success"]
    play.on_key(None, glfw.KEY_R, 0, glfw.PRESS, 0)
    assert not play.finished and play.env.task.steps == 0
    play.on_key(None, glfw.KEY_SPACE, 0, glfw.PRESS, 0)
    assert play.paused
    assert r.ctx.error == "GL_NO_ERROR"
    print(
        r.ctx.info["GL_RENDERER"],
        r.size,
        round(rate, 1),
        "fps offscreen,",
        r.ctx.error,
        play.info,
    )


def resting_seat(play, start):
    """Measure the reference with the loose pillows resting on the springs."""
    play.reset()
    e = play.env
    hold = e.normalize(e.d.ctrl)
    for _ in range(60):
        e.step(hold)
    return e.d.qpos[start : start + ROWS * COLS].copy()


def movie(r, play, cushion=False):
    import subprocess

    out = r.ctx.simple_framebuffer(r.size)
    if cushion:
        start = int(play.env.m.jnt_qposadr[play.env.m.joint("seat2_0_0").id])
        resting = resting_seat(play, start)
        play.reset(True)
        play.step()
        readings = []
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{r.size[0]}x{r.size[1]}",
            "-framerate",
            "25",
            "-i",
            "-",
            "-vf",
            "vflip",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "outputs/Cushions.mp4" if cushion else "outputs/Realtime.mp4",
        ],
        stdin=subprocess.PIPE,
    ) as ff:
        for j in range(150 if cushion else 280):
            if cushion:
                if j == 75:
                    play.camera.eye = np.array([-1.54, 0.93, 0.804])
                    play.camera.target = np.array([-2.39, 0.64, 0.68])
                    play.camera.mm = 28
                readings.append(
                    (play.env.d.qpos[start : start + ROWS * COLS] - resting) * 1000
                )
            elif j in (0, 55, 106, 161, 219):
                play.camera.preset({0: 1, 55: 0, 106: 3, 161: 0, 219: 3}[j])
            if not cushion and j < 55:
                play.camera.drag(-0.72, 0, False)
            r.draw(play.camera, out)
            if cushion and j in (1, 35, 110):
                snapshot(out, f"outputs/cushion-{j}.png")
            ff.stdin.write(out.read())
            play.step()
            play.step()
    if ff.returncode:
        raise RuntimeError("Video encoding failed")
    if cushion:
        peak, settled, recovery = (
            np.max(readings[:42]),
            np.mean(np.max(readings[35:42], axis=1)),
            np.max(np.abs(readings[50:75])),
        )
        print(
            f"Seat compression (mm): peak {peak:.1f}, loaded {settled:.1f}, unloaded {recovery:.1f}"
        )
        assert 60 < peak < 100 and 30 < settled < 70 and recovery < 4
        assert not play.env.d.warning.number.any()
    else:
        assert play.info["success"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=ROBOTS, default="taku")
    parser.add_argument("--mess", choices=LEVELS)
    parser.add_argument("--household", action="store_true", help="Start with tea on the tray and the robot at rest")
    parser.add_argument(
        "--serving",
        type=float,
        default=None,
        help="Starting fraction of the usual tea serving in both mugs (0 to 1)",
    )
    parser.add_argument("--layout", type=int)
    parser.add_argument(
        "--rain",
        type=lambda x: x if x == "random" else float(x),
        default=0.0,
        help="0 dry to 1 rainy or random per layout",
    )
    parser.add_argument(
        "--clouds",
        type=lambda x: x if x == "random" else float(x),
        default=0.0,
        help="0 clear to 1 overcast or random per layout",
    )
    parser.add_argument(
        "--curtains",
        type=lambda x: x if x == "random" else float(x),
        default=0.0,
        help="Curtain closure, 0 open to 1 drawn or random per layout",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--cushions", action="store_true")
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--width", type=int, default=1920)
    args = parser.parse_args()
    if args.rain != "random" and not 0 <= args.rain <= 1:
        parser.error("Use rain intensity between 0 and 1.")
    if args.clouds != "random" and not 0 <= args.clouds <= 1:
        parser.error("Use cloud cover between 0 and 1.")
    if args.curtains != "random" and not 0 <= args.curtains <= 1:
        parser.error("Use a curtain closure between 0 and 1.")
    if args.serving is not None and not 0 <= args.serving <= 1:
        parser.error("Use a serving between 0 and 1.")
    if args.width < 320 or args.width % 32:
        parser.error("Use a width of at least 320 and a multiple of 32.")
    Path("outputs").mkdir(exist_ok=True)
    interactive = not (args.check or args.movie or args.cushions)
    if args.household and not interactive:
        parser.error("--household is for interactive exploration")
    household = args.household
    mess = args.mess or ("slight" if interactive else "tidy")
    layout = (
        args.layout
        if args.layout is not None
        else int(np.random.default_rng().integers(10000))
        if interactive
        else 0
    )
    if layout < 0:
        parser.error("Choose a nonnegative layout number")
    robot = args.robot
    pillow = cloth = flat = sofa = wet = False
    while robot:
        with Apartment(
            look_at_table=True, robot=robot, bench_pillow=pillow, flat=flat
        ) as e:
            play = Playback(e, mess, layout, args.serving, args.curtains, household, args.clouds, args.rain)
            if cloth or sofa:
                play.reset(cloth=cloth, sofa=sofa, wet=wet)
            w, ctx = window(False)
            try:
                r = Renderer(ctx, e, (args.width, args.width * 9 // 16))
                if e.humanoid and (args.movie or args.check):
                    from humanoid_check import capture

                    capture(r, play, args.movie)
                elif (args.movie or args.check) and robot != "taku":
                    from arm_demo import capture

                    capture(r, play, args.movie)
                elif args.check:
                    verify(r, play)
                elif args.movie or args.cushions:
                    movie(r, play, args.cushions)
                else:
                    glfw.swap_interval(1)
                    play.loop(w, r, args.seconds)
            finally:
                glfw.set_key_callback(w, None)
                glfw.set_mouse_button_callback(w, None)
                glfw.set_cursor_pos_callback(w, None)
                glfw.set_scroll_callback(w, None)
                ctx.release()
                glfw.terminate()
            args.rain = play.rain
            args.clouds = play.clouds
            args.curtains = "random" if play.random_curtains else play.closure
            mess, layout = play.mess, play.layout
            household = play.next_household
            robot = play.next_robot
            pillow = play.next_pillow
            flat = play.next_flat
            cloth = play.next_cloth
            wet = play.next_wet
            sofa = play.next_sofa
            del r, play


if __name__ == "__main__":
    main()

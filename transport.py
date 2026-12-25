"""Diffuse light transfer for moving objects in the live apartment."""

import moderngl as gl
import numpy as np


class SurfaceSamples:
    """Stable barycentric quadrature on the render mesh, with rest-area weights."""

    def __init__(self, ctx, program, i, vertices, faces, fabric):
        ids = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        a, b, c = vertices[ids, :3].transpose(1, 0, 2)
        areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        cumulative = areas.cumsum(dtype=float)
        area = cumulative[-1]
        self.count = int(np.clip(np.ceil(area / 0.00065), 64, 480))
        self.area = area / self.count
        rng = np.random.default_rng(i)
        samples = (np.arange(self.count) + rng.random(self.count)) * self.area
        self.idx = ids[np.searchsorted(cumulative, samples)]
        u, v = rng.random((2, self.count))
        u = np.sqrt(u)
        self.weights = np.stack([1 - u, u * (1 - v), u * v], axis=1).astype("f")
        self.buf = ctx.buffer(self.evaluate(vertices), dynamic=fabric)
        self.mesh = ctx.vertex_array(
            program, [(self.buf, "3f 3f 2f", "pos", "normal", "tex")]
        )

    def evaluate(self, vertices):
        samples = np.einsum("ij,ijk->ik", self.weights, vertices[self.idx])
        return np.ascontiguousarray(
            np.column_stack((samples[:, :6], samples[:, -2:])), dtype="f"
        )


class LightTransfer:
    sky = 1.0
    fixtures = 1.0
    sun = True
    # Eight by six XY tiles, each 6.25 cm layer spans the whole apartment.
    grid = (112, 96, 48)
    tiles = (8, 8)
    spacing = 0.0625
    reach = 8
    resolution = 120
    fine_spacing = 0.01875
    fine_layers = 16

    def __init__(self, ctx, program, sun, finish, worktop, lights):
        self.flux = program("surface.vert", "flux.frag")
        self.flux["vp"].write(sun)
        self.flux["albedo"] = 0
        self.flux["compression"] = 8
        self.dynamic = set()
        self.patches = [[], []]
        self.maps = []
        size = (self.resolution,) * 2
        for _ in range(2):
            self.maps.append(
                ctx.framebuffer(
                    [ctx.texture(size, 4, dtype=t) for t in ("f4", "f2")],
                    ctx.depth_renderbuffer(size),
                )
            )
        scatter = program("transfer.vert", "transfer.frag")
        self.scatter = ctx.vertex_array(scatter, [])
        for i, name in enumerate(
            ("fixedPosition", "fixedColor", "livePosition", "liveColor")
        ):
            scatter[name] = i
        scatter["area"] = (
            (2.2 * 1.84) / np.linalg.norm([1, 0.14, 0.335]) / self.resolution**2
        )
        finish["area"] = scatter["area"].value
        finish["sunVP"].write(sun)
        finish["movingPoint"] = 12
        finish["movingPigment"] = 13
        finish["fixedPoint"] = 14
        scatter["reach"] = self.reach
        scatter["table"] = tuple(worktop.pos)
        scatter["halfSize"] = tuple(worktop.size[:2])
        assert self.grid[2] + self.fine_layers == self.tiles[0] * self.tiles[1]
        for p in (scatter, finish):
            p["grid"] = self.grid
            p["tiles"] = self.tiles
            p["spacing"] = self.spacing
        shape = tuple(a * b for a, b in zip(self.grid, self.tiles))
        textures = []
        for i, name in enumerate(("posX", "posY", "posZ", "negX", "negY", "negZ")):
            tex = ctx.texture(shape, 4, dtype="f2")
            tex.repeat_x = tex.repeat_y = False
            textures.append(tex)
            finish[name] = 6 + i
        self.field = ctx.framebuffer(textures)
        self.samples = {}
        self.patch = program("patch.vert", "patch.frag")
        self.patch["albedo"] = 0
        self.patch["fixedLamp"] = 1
        self.patch["movingLamp"] = 2
        for j, (vp, _, _) in enumerate(lights[:3]):
            self.patch[f"light{j}"].write(vp)
            self.patch[f"map{j}"] = 3 + j
        self.room_reach = 5
        room = program("patch_transfer.vert", "transfer.frag")
        for j, name in enumerate(("positions", "directions", "powers")):
            room[name] = j
        for name in ("grid", "tiles", "spacing", "table", "halfSize"):
            room[name] = scatter[name].value
        # Pack a second, finer light volume around the table into the
        # last two rows of tiles. Both grids have the same XY resolution.
        origin = tuple(
            worktop.pos + [0.0, 0.0, worktop.size[2] - 1.5 * self.fine_spacing]
        )
        for p in (room, scatter, finish):
            p["fineSpacing"] = self.fine_spacing
            p["fineOrigin"] = origin
            p["fineLayers"] = self.fine_layers
        room["reach"] = self.room_reach
        room["contact"] = False
        scatter["contact"] = True
        self.room = ctx.vertex_array(room, [])
        self.cached = False

    def add(
        self, ctx, i, vbo, ibo, fmt, moving, rgb, tex, finish, vertices, faces, fabric
    ):
        if moving:
            self.dynamic.add(i)
            self.samples[i] = SurfaceSamples(
                ctx, self.patch, i, vertices, faces, fabric
            )
        mesh = ctx.vertex_array(self.flux, [(vbo, fmt, "pos", "tex")], ibo)
        # Exclude the specular lobe of polished metal and optical covers.
        scale = 0.23 if finish == 2 else 0.09 if finish in (4, 8) else 1.0
        self.patches[int(moving)].append((i, mesh, tex, tuple(np.array(rgb) * scale)))

    def allocate_points(self, ctx):
        """Reserve one texel per moving sample after assembling this scene."""
        count = sum(sample.count for sample in self.samples.values())
        size = (256, max(1, (count + 255) // 256))
        self.patch["size"] = size
        self.points = ctx.framebuffer(
            [ctx.texture(size, 4, dtype=fmt) for fmt in ("f4", "f2", "f4")]
        )

    def sun_maps(self, renderer, poses):
        for index, fb in enumerate(self.maps):
            if index == 0 and self.cached:
                continue
            fb.use()
            # World X beyond the far wall denotes an empty texel.
            fb.clear(4.0, 0.0, 0.0, 0.0)
            for i, mesh, tex, color in self.patches[index]:
                if i in renderer.fabrics and not renderer.fabrics[i][0].enabled:
                    continue
                self.flux["model"].write(poses[i])
                self.flux["pad"] = renderer.pads.get(i, -1)
                self.flux["color"] = color
                self.flux["rug"] = i == renderer.rug_id
                tex.use(0)
                mesh.render()
        self.cached = True

    def update(self, renderer, poses, daylight):
        ctx = renderer.ctx
        if daylight:
            self.sun_maps(renderer, poses)
        renderer.lamp.bind()
        for j, (_, shadow, _) in enumerate(renderer.lights[:3]):
            shadow.use(3 + j)
        ctx.disable(gl.DEPTH_TEST)
        self.points.use()
        self.points.clear()
        self.patch["daylight"] = daylight
        self.patch["skyWeight"] = self.sky
        self.patch["fixtureWeight"] = self.fixtures
        count = 0
        for i, _, tex, color in self.patches[1]:
            points = self.samples[i]
            if i in renderer.fabrics:
                piece = renderer.fabrics[i][0]
                if not piece.enabled:
                    continue
                points.buf.write(points.evaluate(piece.vbo))
            self.patch["model"].write(poses[i])
            self.patch["color"] = color
            self.patch["area"] = points.area
            self.patch["offset"] = count
            tex.use(0)
            points.mesh.render(mode=gl.POINTS)
            count += points.count
        assert count <= np.prod(self.points.size)
        self.field.use()
        self.field.clear()
        ctx.enable(gl.BLEND | gl.PROGRAM_POINT_SIZE)
        ctx.blend_func = (gl.ONE, gl.ONE)
        for j, tex in enumerate(self.points.color_attachments):
            tex.use(j)
        for fine in (False, True):
            self.room.program["fine"] = fine
            self.room.render(
                mode=gl.POINTS,
                vertices=count * (2 * self.room_reach + 1),
            )
        if daylight and self.sun:
            for j, fb in enumerate(self.maps):
                for k, tex in enumerate(fb.color_attachments):
                    tex.use(2 * j + k)
            self.scatter.render(
                mode=gl.POINTS,
                vertices=2 * self.resolution**2 * (2 * self.reach + 1),
            )
        ctx.disable(gl.BLEND | gl.PROGRAM_POINT_SIZE)
        ctx.enable(gl.DEPTH_TEST)

    def bind(self):
        self.maps[1].color_attachments[0].use(12)
        self.maps[1].color_attachments[1].use(13)
        self.maps[0].color_attachments[0].use(14)
        for unit, tex in enumerate(self.field.color_attachments, 6):
            tex.use(unit)

"""Area light sampled from within the window reveal."""

import numpy as np

# Linear radiance entering the room below and above the transom.
RADIANCE = np.array([[1.38, 1.54, 1.79], [2.45, 3.34, 4.78]], "f")
TILE = 896
SIZE = (4 * TILE, 2 * TILE)
SOURCES = np.array(
    [[-3.30, -1.55 + 0.5 * x, 1.29 + 0.8 * y] for y in range(2) for x in range(4)], "f"
)
# Horizontal and vertical half slopes, near and far in metres.
FRUSTUM = (1.35, 0.035, 9.0)


class WindowShadow:
    def __init__(self, renderer, projection, matrix):
        ctx = renderer.ctx
        self.fixed = ctx.framebuffer(depth_attachment=ctx.depth_texture(SIZE))
        self.fixed.depth_attachment.compare_func = ""
        # Refill all eight depth tiles explicitly. A framebuffer blit of a
        # depth-only atlas can leave cleared tiles on Apple OpenGL.
        copy = ctx.program(
            vertex_shader="""#version 410 core
            void main(){
                vec2 corner=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
                gl_Position=vec4(corner*2.-1.,0.,1.);
            }""",
            fragment_shader="""#version 410 core
            uniform sampler2D cached;
            void main(){
                gl_FragDepth=texelFetch(cached,ivec2(gl_FragCoord.xy),0).r;
            }""",
        )
        self.copy = ctx.vertex_array(copy, [])
        self.cached = False
        self.views = []
        f, right, up = np.eye(3)
        slope, near, far = FRUSTUM
        for j, source in enumerate(SOURCES):
            vp, _ = projection(source, right, up, f, slope, 1.0, near, far)
            self.views.append(((j % 4 * TILE, j // 4 * TILE, TILE, TILE), matrix(vp)))
        for shader in (renderer.surface, renderer.transfer.patch):
            shader["skySources"].write(SOURCES.tobytes())
            shader["skyCone"] = FRUSTUM
            shader["skyColor"].write(RADIANCE.tobytes())
        self.groups = [[], []]
        for i, _, mesh, *_ in renderer.draws:
            # Linen transmission is integrated across each sky tile in emitters.glsl.
            if i == renderer.curtain_id:
                continue
            moving = (
                renderer.env.m.geom_bodyid[i] != 0
                or i in renderer.fabrics
                or i in renderer.pads
            )
            self.groups[int(moving)].append((i, mesh))

    def update(self, renderer, poses):
        ctx, depth = renderer.ctx, renderer.depth
        atlas = renderer.lights[1][2]
        # Probe captures may deliberately omit loose objects and robots.
        enabled = {row[0] for row in renderer.draws}
        for moving, casters in enumerate(self.groups):
            if moving:
                atlas.use()
                ctx.viewport = (0, 0, *SIZE)
                atlas.clear()
                self.fixed.depth_attachment.use(0)
                self.copy.render(vertices=3)
            elif self.cached:
                continue
            else:
                self.fixed.use()
                self.fixed.clear()
            active = [
                (i, mesh, renderer.pads.get(i, -1))
                for i, mesh in casters
                if i in enabled
                and (i not in renderer.fabrics or renderer.fabrics[i][0].enabled)
            ]
            for viewport, vp in self.views:
                ctx.viewport = viewport
                depth["vp"].write(vp)
                for i, mesh, pad in active:
                    depth["model"].write(poses[i])
                    depth["pad"] = pad
                    mesh.render()
        # At dusk this texture returns to one full-frame perspective.
        ctx.viewport = (0, 0, *SIZE)
        self.cached = True

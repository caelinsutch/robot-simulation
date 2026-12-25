"""Close views of the tea surface from the live renderer."""

import sys
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window


def check_surface(e):
    from tea import GRID

    error = 0.0
    for cup in e.tea.cups:
        body = e.d.body(cup.name)
        axis = body.xmat.reshape(3, 3)
        bottom = body.xpos - 1.045 * cup.r * axis[:, 2]
        for serving in (0.05, 0.35, 0.65, 1.0):
            cup.volume = cup.initial * serving
            for angle in (0.0, 0.03, 0.06, 0.2, 0.35, 0.55, 0.85, 1.2):
                cup.normal = axis @ np.array([np.sin(angle), 0, np.cos(angle)])
                cup.level = cup.solve_level(np.cos(angle))
                mesh = cup.surface(e.d)
                assert np.isfinite(mesh).all()
                if len(mesh) != len(GRID):
                    assert angle > 0.06
                    continue
                np.testing.assert_allclose(
                    np.linalg.norm(mesh[:, 3:6], axis=1), 1, atol=1e-6
                )
                tri = mesh[:, :3].astype(float).reshape(-1, 3, 3)
                a, b, c = tri.transpose(1, 0, 2)
                area = np.cross(b - a, c - a) @ cup.normal * 0.5
                assert area.min() > 0
                rise = (tri - bottom) @ cup.normal - cup.level * cup.r
                error = max(error, abs(area @ rise.mean(axis=1)))
                assert 0 < rise.max() < 0.002 and rise.min() < 0
                if angle == 0:
                    expected = min(0.00195, 0.44 * cup.r * (cup.level - 0.25))
                    assert 0.8 * expected < rise.max() < expected
    # Float32 vertices near y=2.5 m resolve about 0.24 micrometres.
    assert error < 1e-9, error  # under one microlitre
    print("Largest volume difference (mL)", error * 1e6, flush=True)


def optical_paths(ctx):
    """Compare the live cone intersection with a binary search in double precision."""
    import moderngl as gl

    shaders = Path(__file__).parent / "shaders"
    source = (shaders / "tableware.glsl").read_text()
    fn = source[source.index("const float wallSlope") : source.index("vec3 clayNormal")]
    program = ctx.program(
        vertex_shader=(shaders / "quad.vert").read_text(),
        fragment_shader="""#version 410 core
        uniform sampler2D rays;
        out float path;
        """
        + fn
        + """
        void main(){
            int x=int(gl_FragCoord.x);
            path=clayPath(texelFetch(rays,ivec2(x,0),0),texelFetch(rays,ivec2(x,1),0).xyz);
        }""",
    )
    count = 4096
    rng = np.random.default_rng(7)
    radius = rng.choice([0.044, 0.046], count)
    h = rng.uniform(0.005, 1.829, count)
    r = (0.87 + 0.04 * h / 1.83) * radius * rng.uniform(0, 0.999, count)
    start = np.column_stack([r, np.zeros(count), (h - 0.795) * radius, radius])
    ray = rng.normal(size=(count, 3))
    ray[:, 2] = -abs(ray[:, 2])
    ray[::64] = [0, 0, -1]
    ray[1::64] = [-1e-6, 0, -1]
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    tex = ctx.texture(
        (count, 2),
        4,
        np.stack([start, np.column_stack([ray, np.zeros(count)])]).astype("f"),
        dtype="f4",
    )
    tex.use(0)
    target = ctx.simple_framebuffer((count, 1), components=1, dtype="f4")
    target.use()
    ctx.disable(gl.DEPTH_TEST)
    ctx.vertex_array(program, []).render(vertices=3)
    result = np.frombuffer(target.read(components=1, dtype="f4"), np.float32)
    lo, hi = np.zeros(count), np.full(count, 0.2)
    for _ in range(40):
        mid = (lo + hi) / 2
        point = start[:, :3] + ray * mid[:, None]
        depth = point[:, 2] / radius + 0.795
        inside = (depth >= 0) & (
            np.linalg.norm(point[:, :2], axis=1) < radius * (0.87 + 0.04 * depth / 1.83)
        )
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    print(
        "Maximum optical path error (micrometres)",
        abs(result - lo).max() * 1e6,
        flush=True,
    )
    np.testing.assert_allclose(result, lo, atol=1e-6)
    assert ctx.error == "GL_NO_ERROR"


def capture(e, label):
    outdir = Path("outputs/infusion")
    outdir.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    try:
        optical_paths(ctx)
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        for i, (idx, offset, serving) in enumerate(
            [
                (0, [0.157, -0.188, 0.196], 1),
                (0, [0.056, -0.107, 0.287], 0.54),
                (1, [0.16, -0.24, 0.236], 1),
                (0, [0.21, -0.59, 0.48], 1),
            ]
        ):
            e.reset(
                seed=3,
                options={
                    "mess": "busy",
                    "layout": 18,
                    "serving": serving,
                    "cloth": True,
                },
            )
            cup = e.tea.cups[idx]
            c.target = cup.pos + [0, 0, 0.025]
            c.eye = c.target + offset
            c.mm = 45 if i < 3 else 37
            r.draw(c, out)
            snapshot(out, outdir / f"{label}-{i}.png")
            if i == 0:
                cup.water[:, 7] = -1.0
                r.draw(c, out)
                snapshot(out, outdir / f"{label}-water.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def sensors():
    """Replace tea with clear water at fixed volume and restore the original pixels."""
    from PIL import Image

    from arms import MODELS
    from vision import VisionApartment

    folder = Path("outputs/infusion")
    folder.mkdir(exist_ok=True, parents=True)
    for robot in MODELS:
        with VisionApartment(robot=robot) as env:
            opts = {"mess": "busy", "layout": 18}
            first, _ = env.reset(seed=3, options=opts)
            cup = env.unwrapped.tea.cups[0]
            original = cup.water[:, 7].copy()
            cup.water[:, 7] = -1
            clear = env.observation(None)
            cup.water[:, 7] = original
            replay = env.observation(None)
            for name in first:
                np.testing.assert_array_equal(first[name], replay[name])
            name = env.sensors[0]
            delta = abs(first[name].astype(int) - clear[name]).max(axis=2)
            print(robot, name, (delta > 5).sum(), "changed pixels", flush=True)
            for kind, obs in [("tea", first), ("water", clear)]:
                assert env.observation_space.contains(obs)
                Image.fromarray(obs[name]).save(folder / f"{robot}-{kind}.png")
            assert (delta > 5).sum() > 10
            assert env.ctx.error == "GL_NO_ERROR"


if __name__ == "__main__":
    if "--cameras" in sys.argv:
        sensors()
        sys.argv.remove("--cameras")
    with Apartment(look_at_table=True) as e:
        e.reset(seed=3)
        check_surface(e)
        capture(e, sys.argv[1] if len(sys.argv) > 1 else "after")

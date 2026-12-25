"""Fixed camera paths for comparing the exterior and pane reflections."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Playback, Renderer, snapshot, window


def measure(ctx, renderer):
    """Measure feature motion in fixed angular coordinates on the GPU."""
    shaders = Path(__file__).resolve().parent / "shaders"
    exterior = (shaders / "exterior.glsl").read_text()
    program = ctx.program(
        vertex_shader=(shaders / "quad.vert").read_text(),
        fragment_shader="""#version 410 core
    uniform sampler2D exterior,mirror;
    uniform vec3 eye;
    uniform bool daylight;
    out vec4 frag;
    """
        + exterior
        + """
    void main(){
        vec2 a=(gl_FragCoord.xy+vec2(1900.,1260.)-raster*.5)*3.14159265/4096.;
        vec3 r=vec3(-cos(a.x)*cos(a.y),sin(a.x)*cos(a.y),sin(a.y));
        frag=vec4(skyline(r,vec3(0.),1.),1.);
    }""",
    )
    quad = ctx.vertex_array(program, [])
    out = ctx.simple_framebuffer((500, 220), dtype="f4")
    out.use()
    renderer.exteriors[1].use(0)
    views = []
    for y in (-1.18, -0.42):
        program["eye"].value = (-2.1, y, 1.69)
        quad.render(vertices=3)
        views.append(
            np.frombuffer(out.read(components=4, dtype="f4"), np.float32).reshape(
                220, 500, 4
            )[:, :, 0]
        )

    def motion(start, end):
        a, b = views
        ref = a[:60, start:end]
        return min(
            range(min(110, start + 1)),
            key=lambda dx: np.mean(abs(ref - b[:60, start - dx : end - dx])),
        )

    pole = motion(247, 288)
    wall = motion(80, 110)
    mountain = np.max(abs(views[0][:, 330:] - views[1][:, 330:]))
    print(
        f"76 cm camera translation, pole {pole}px, facade {wall}px, mountain max delta {mountain:.6f}"
    )
    assert 68 <= pole <= 84 and 23 <= wall <= 32 and mountain < 1e-4
    for obj in [out, quad, program]:
        obj.release()


def movie(ctx, r, c):
    from grip_demo import encoder

    out = ctx.simple_framebuffer(r.size)
    ff = encoder(out, "Parallax")
    try:
        for i in range(150):
            t = i / 149
            c.eye = np.array([-0.93, -0.8 - 0.64 * np.cos(2 * np.pi * t), 1.55])
            c.target = np.array([-3.32, -0.8, 1.69])
            c.mm = 28
            c.daylight = i < 75
            r.draw(c, out, reuse_shadows=i not in (0, 75))
            ff.stdin.write(out.read())
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("ffmpeg failed")


def capture(e, label, record):
    path = Path("outputs/parallax")
    path.mkdir(exist_ok=True, parents=True)
    p = Playback(e)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1600, 1000))
        measure(ctx, r)
        out = ctx.simple_framebuffer(r.size)
        for _ in range(18):
            p.step()
        c = p.camera
        for i, (x, y, z, mm) in enumerate(
            [
                (-0.93, -1.23, 1.55, 28),
                (-0.93, -0.47, 1.55, 28),
                (-1.83, -0.85, 1.97, 22),
                (-0.16, 0.81, 1.25, 34),
                (-0.14, -2.12, 1.06, 35),
                (-1.2, -0.77, 1.37, 34),
                (-0.93, -1.23, 1.55, 28),
            ]
        ):
            c.eye = np.array([x, y, z])
            c.target = np.array([-3.32, -0.80, 1.69])
            c.mm = mm
            c.daylight = i < 6
            r.draw(c, out)
            snapshot(out, path / f"{label}-{i}.png")
            assert ctx.error == "GL_NO_ERROR"
        if record:
            movie(ctx, r, c)
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    with Apartment(look_at_table=True) as e:
        capture(e, args.label, args.movie)

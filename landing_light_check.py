"""Sample the real lighting shader over a fixed receiver plane and compare RGB."""

from pathlib import Path

import glfw
import moderngl as gl
import mujoco as mj
import numpy as np

from landing_light import GLOBE, return_power
from realtime import ROOT, Apartment, Camera, Renderer, snapshot, window
from stools import HEIGHT

FOLDER = Path("outputs/landing-light")
N = 384
# Horizontal floor patch in front of the door, in metres.
CENTER = np.array([2.77, 0.82])
SPAN = 1.28


def sampler(r):
    ctx = r.ctx
    frag = (
        """#version 410 core
    in vec2 uv;
    uniform sampler2D drapeDepth;
    uniform vec2 center;
    uniform float span;
    vec3 P,n;
    out vec4 color;
    """
        + (ROOT / "shaders/landing.glsl").read_text()
        + """
    void main(){
        P=vec3(center+(uv-.5)*span,.001);
        n=vec3(0.,0.,1.);
        color=vec4(landingSpill(),1.);
    }"""
    )
    p = ctx.program(
        vertex_shader=(ROOT / "shaders/quad.vert").read_text(), fragment_shader=frag
    )
    r.hall.bind(p)
    p["drapeDepth"] = 14
    p["center"].value = tuple(CENTER)
    p["span"] = SPAN
    p["hallGain"] = 1.0
    quad = ctx.vertex_array(p, [])
    out = ctx.framebuffer([ctx.texture((N, N), 4, dtype="f4")])

    def read(bounce):
        p["hallOpening"] = float(r.env.d.joint("entry").qpos[0])
        p["hallBounce"] = bounce
        r.drape_depth.use(14)
        out.use()
        ctx.disable(gl.DEPTH_TEST)
        quad.render(vertices=3)
        return (
            np.frombuffer(out.read(components=4, dtype="f4"), "f")
            .reshape(N, N, 4)[:, :, :3]
            .copy()
        )

    return read


def test(e):
    FOLDER.mkdir(parents=True, exist_ok=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    m, d = e.m, e.d
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1152, 720))
        read = sampler(r)
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        c.sensor = None
        c.daylight = False
        c.eye = np.array([1.82, -0.21, 1.36])
        c.target = np.array([3.05, 0.79, 0.45])
        c.mm = 24
        stool = d.joint("free_stool1").qpos
        home = stool.copy()
        u, v = np.meshgrid(*[(np.arange(N) + 0.5) / N - 0.5] * 2)
        xy = CENTER + np.stack([u, v], axis=-1) * SPAN
        seat = np.array([3.084, 0.817, HEIGHT + 0.016])
        # Trace through the upper seat plane. Points near the projected
        # silhouette can see part of the 196 mm diameter globe.
        hit = xy + (GLOBE[:2] - xy) * seat[2] / GLOBE[2]
        dist = np.linalg.norm(hit - seat[:2], axis=-1)
        center = dist < 0.12
        # Exclude the separate shadows of the legs and foot rails.
        clear = (abs(xy[..., 1] - seat[1]) > 0.30) & (dist < 0.36)
        samples = {}
        for tag, angle, atdoor in [
            ("closed", 0, False),
            ("ajar", 0.54, False),
            ("open", 1.48, False),
            ("stool", 1.48, True),
            ("restored", 1.48, False),
        ]:
            d.joint("entry").qpos[0] = angle
            stool[:] = [seat[0], seat[1], HEIGHT, 1, 0, 0, 0] if atdoor else home
            mj.mj_forward(m, d)
            r.draw(c, out)
            snapshot(out, FOLDER / f"{tag}.png")
            direct = read(False)
            bounced = read(True) - direct
            samples[tag] = (direct[:, :, 0], bounced[:, :, 0])
            print(
                tag,
                "direct and reflected red",
                direct[center, 0].mean(),
                bounced[center, 0].mean(),
                flush=True,
            )
            assert ctx.error == "GL_NO_ERROR" and np.isfinite(bounced).all()
        full, wall = samples["open"]
        dark, under = samples["stool"]
        assert np.max(samples["closed"]) < 1e-6
        assert full[center].mean() > 0.13
        assert dark[center].mean() < 0.05 * full[center].mean()
        assert wall[center].mean() > 0.003 and under[center].mean() > 0.002
        assert full[clear].mean() > 0.05
        assert np.abs(dark[clear] - full[clear]).mean() < 0.01
        assert 0 < samples["ajar"][0].mean() < full.mean()
        np.testing.assert_allclose(samples["restored"], samples["open"], atol=1e-6)
        print("wall coefficients", return_power().round(4))
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        test(e)

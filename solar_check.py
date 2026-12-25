"""Record matched views of contact shadows and indirect daylight in the live apartment."""

import argparse
import time
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Playback, Renderer, snapshot, window


def validate(r, e, c, out, folder, label):
    """Compare the live shadow function to an independent angular ray integral."""
    import moderngl as gl
    import mujoco as mj
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene
    from PIL import Image

    from daylight import SUN
    from realtime import ROOT, mesh_data, rounded_block

    ctx = r.ctx
    body = (ROOT / "shaders/sun.glsl").read_text().split("vec3 sunLight(")[0]
    prog = ctx.program(
        vertex_shader=(ROOT / "shaders/quad.vert").read_text(),
        fragment_shader="""#version 410 core
        uniform sampler2DShadow aperture;
        uniform sampler2D blockers;
        uniform float solarSplit;
        uniform mat4 sunVP;
        in vec2 uv;
        out float value;
        vec3 P;
        """
        + body
        + """
        void main(){
            P=vec3(.96,mix(-.36,-.11,uv.x),.74);
            value=sunlightCoverage(vec3(0.,0.,1.),normalize(vec3(-1.,-.14,.335)));
        }""",
    )
    prog["sunVP"].write(r.surface["sunVP"].read())
    prog["solarSplit"] = r.surface["solarSplit"].value
    prog["aperture"] = 0
    prog["blockers"] = 1
    quad = ctx.vertex_array(prog, [])
    samples = 1000
    target = ctx.simple_framebuffer((samples, 1), components=1, dtype="f4")
    # Include the current arm pose, props and cloth in the ray scene.
    scene_triangles = [e.crumbs[:, :3].reshape(-1, 3, 3)]
    for i, *_ in r.draws:
        if i == e.block:
            continue
        if i in r.fabrics:
            f = r.fabrics[i][0]
            if not f.enabled:
                continue
            xyz = f.draw()[:, :3]
            idx = f.faces
        else:
            vtx, idx = mesh_data(e.m, i)
            xyz = vtx[:, :3] @ e.d.geom_xmat[i].reshape(3, 3).T + e.d.geom_xpos[i]
        scene_triangles.append(xyz[idx.reshape(-1, 3)])
    static = np.concatenate(scene_triangles).astype("f")
    verts, faces = rounded_block()
    # Golden-angle quadrature on a 0.533 degree disc perpendicular to the sun vector.
    n = 1024
    j = np.arange(n)
    a = j * 2.39996323
    u = np.cross(SUN, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(SUN, u)
    rays = (
        SUN
        + 0.00465
        * np.sqrt((j + 0.5) / n)[:, None]
        * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    ).astype("f")
    y = -0.36 + 0.25 * (np.arange(samples) + 0.5) / samples
    pts = np.c_[np.full(samples, 0.96), y, np.full(samples, 0.74001)].astype("f")
    rows = []
    for case, cy in enumerate([0.08, -0.30, -0.284, *np.linspace(-0.317, -0.213, 10)]):
        pos = [0.84, cy, 0.765]
        if not case:
            pos = [0.72, cy, 0.786]
        e.d.joint("object_pose").qpos[:] = [*pos, 1, 0, 0, 0]
        mj.mj_forward(e.m, e.d)
        c.eye = np.array([1.141, -0.472, 1.002])
        c.target = np.array([0.93, -0.248, 0.743])
        c.mm = 48
        r.draw(c, out)
        if case < 3:
            snapshot(out, folder / f"{label}-edge{case}.png")
        target.use()
        ctx.disable(gl.DEPTH_TEST)
        r.aperture[1].use(0)
        r.lights[3][1].use(1)
        quad.render(vertices=3)
        actual = np.frombuffer(target.read(components=1, dtype="f4"), "f")
        assert ctx.error == "GL_NO_ERROR"
        scene = EmbreeScene()
        mesh = TriangleMesh(
            scene, np.concatenate([static, verts[faces, :3] + pos]).astype("f")
        )
        hits = scene.run(
            np.repeat(pts, n, axis=0), np.tile(rays, (samples, 1)), output=1
        )
        expected = (hits["tfar"] > 5.0).reshape(samples, n).mean(axis=1)
        del mesh
        err = abs(expected - actual)
        print(
            case,
            "visibility MAE",
            round(err.mean(), 5),
            "p95",
            round(np.percentile(err, 95), 4),
            "max",
            round(err.max(), 4),
            flush=True,
        )
        # Check mean and tail separately. Keep a sub-millimetre edge
        # displacement from being hidden by the fully lit regions.
        assert expected.min() < 0.01 and expected.max() > 0.99
        assert np.isfinite(actual).all() and actual.min() >= 0 and actual.max() <= 1.0
        assert err.mean() < 0.008 and np.percentile(err, 95) < 0.04, case
        rows.extend([expected, actual, np.minimum(1, err * 4)])
        np.savez(folder / f"{label}-{case}.npz", expected=expected, actual=actual, y=y)
    Image.fromarray((np.repeat(rows, 24, axis=0) * 255).astype("uint8")).save(
        folder / f"{label}-coverage.png"
    )


def record(label):
    folder = Path("outputs/solar")
    folder.mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True) as e:
        p = Playback(e, "busy", 18)
        p.reset(cloth=True)
        for _ in range(22):
            p.step()
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1600, 900))
            out = ctx.simple_framebuffer(r.size)
            c = p.camera
            p.on_key(None, ord("T"), 0, glfw.PRESS, 0)
            views = [
                (c.eye, c.target, c.mm),
                ((0.41, -0.97, 1.04), (0.746, -0.564, 0.736), 52),
                ((1.35, -0.26, 1.22), (0.95, -0.218, 0.74), 57),
                ((0.88, -0.89, 1.1), (0.81, -0.511, 0.74), 60),
                ((-0.62, 1.61, 1.51), (0.84, -0.5, 0.47), 22),
            ]
            for i, (eye, target, mm) in enumerate(views):
                c.eye = np.array(eye)
                c.target = np.array(target)
                c.mm = mm
                r.draw(c, out)
                snapshot(out, folder / f"{label}-{i}.png")
                assert ctx.error == "GL_NO_ERROR"
            p.on_key(None, ord("T"), 0, glfw.PRESS, 0)
            ctx.finish()
            start = time.perf_counter()
            for _ in range(24):
                r.draw(c, out)
            ctx.finish()
            print(
                label, "ms/frame", round((time.perf_counter() - start) * 1000 / 24, 2)
            )
            validate(r, e, c, out, folder, label)
        finally:
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    record(parser.parse_args().label)

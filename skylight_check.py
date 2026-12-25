"""Compare the same pose and camera in daylight and at dusk."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Playback, Renderer, snapshot, window


def validate(r, e, folder, label):
    """Measure diffuse visibility separately from material or tone mapping."""
    import moderngl as gl
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    from realtime import ROOT, mesh_data
    from skylight import FRUSTUM, RADIANCE, SOURCES
    from tableware import mesh as pottery

    ctx = r.ctx
    geom = []
    for i, _, _, _, _, mode in r.draws:
        if i in r.fabrics:
            f = r.fabrics[i][0]
            if not f.enabled:
                continue
            xyz, faces = f.draw()[:, :3], f.faces
        else:
            owner = e.m.body(e.m.geom_bodyid[i]).name
            verts, faces = pottery(e.m, i, owner) if mode == 21 else mesh_data(e.m, i)
            xyz = verts[:, :3] @ e.d.geom_xmat[i].reshape(3, 3).T + e.d.geom_xpos[i]
        geom.append(xyz[faces.reshape(-1, 3)])
    scene = EmbreeScene()
    triangles = TriangleMesh(scene, np.concatenate(geom).astype("f"))
    source = (
        (ROOT / "shaders/emitters.glsl").read_text().split("// Perspective views")[1]
    )
    prog = ctx.program(
        vertex_shader=(ROOT / "shaders/quad.vert").read_text(),
        fragment_shader="""#version 410 core
    uniform sampler2DShadow map1;
    in vec2 uv;
    out vec3 light;
    vec3 P,n;
    // Perspective views"""
        + source
        + """
    void main(){
        P=vec3(.56+.70*uv.x,-.75+1.5*uv.y,.741);
        n=vec3(0.,0.,1.);
        light=skyIrradiance();
    }""",
    )
    prog["map1"] = 0
    prog["skySources"].write(SOURCES.tobytes())
    prog["skyColor"].write(RADIANCE.tobytes())
    prog["skyCone"] = FRUSTUM
    w, h = 112, 240
    target = ctx.simple_framebuffer((w, h), components=3, dtype="f4")
    target.use()
    ctx.disable(gl.DEPTH_TEST)
    r.lights[1][1].use(0)
    ctx.vertex_array(prog, []).render(vertices=3)
    actual = np.frombuffer(target.read(components=3, dtype="f4"), "f").reshape(-1, 3)
    y, x = np.indices((h, w), dtype="f").reshape(2, -1) + 0.5
    p = np.stack(
        [0.56 + 0.70 * x / w, -0.75 + 1.50 * y / h, np.full_like(y, 0.741)], axis=1
    )
    delta = SOURCES[None, :, :] - p[:, None, :]
    ray = delta.reshape(-1, 3)
    hits = scene.run(np.repeat(p, 8, axis=0), ray, output=1)
    visible = hits["tfar"].reshape(-1, 8) >= 1.0
    weights = (
        -0.4
        * delta[:, :, 0]
        * delta[:, :, 2]
        / (np.pi * ((delta**2).sum(2) + 0.1273) ** 2)
    )
    colors = RADIANCE.repeat(4, axis=0)
    expected = (weights * visible) @ colors
    unblocked = weights @ colors
    error = np.abs((expected - actual) / unblocked).mean(1)
    print(
        "Window error",
        error.mean(),
        np.percentile(error, [50, 90, 95, 99]),
        "fraction partial",
        np.mean((visible.sum(1) > 0) & (visible.sum(1) < 8)),
        flush=True,
    )
    # Also integrate the whole opening on a finer grid. Compare with a
    # single shadow ray, holding the sky radiance and wall geometry fixed.
    row, col = np.indices((16, 24), dtype="f").reshape(2, -1)
    points = np.stack(
        [np.full_like(row, -3.30), -1.8 + (col + 0.5) / 12, 0.89 + (row + 0.5) / 10],
        axis=1,
    )
    radiance = RADIANCE[(row >= 8).astype(int)]
    reference, full = [], []
    for batch in np.array_split(p, 48):
        d = points[None, :, :] - batch[:, None, :]
        hit = scene.run(
            np.repeat(batch, len(points), axis=0), d.reshape(-1, 3), output=1
        )
        projected = (
            -3.2 * d[:, :, 0] * d[:, :, 2] / (np.pi * len(points) * (d * d).sum(2) ** 2)
        )
        clear = hit["tfar"].reshape(len(batch), -1) >= 1.0
        reference.append((projected * clear) @ radiance)
        full.append(projected @ radiance)
    reference = np.concatenate(reference)
    full = np.concatenate(full)
    old = scene.run(p, np.array([-3.05, -0.78, 1.88], "f") - p, output=1)
    single = (0.35 + 0.65 * (old["tfar"] >= 1.0))[:, None] * full
    new_error = np.abs(reference - actual) / full
    single_error = np.abs(reference - single) / full
    print(
        "Whole opening, mean absolute error",
        new_error.mean(),
        "single ray",
        single_error.mean(),
        flush=True,
    )
    from PIL import Image

    comparison = np.hstack(
        [
            (a / full).reshape(h, w, 3)[::-1]
            for a in (single, reference, actual, np.abs(reference - actual))
        ]
    )
    Image.fromarray(np.clip(255 * comparison, 0, 255).astype("uint8")).save(
        folder / f"{label}-visibility.png"
    )
    assert new_error.mean() < 0.08 and new_error.mean() < single_error.mean()
    assert np.isfinite(actual).all()
    assert error.mean() < 0.05 and np.percentile(error, 95) < 0.21
    assert ctx.error == "GL_NO_ERROR"
    del triangles


def capture(label):
    folder = Path("outputs/sky")
    folder.mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True) as e:
        p = Playback(e, "busy", 18)
        p.reset(cloth=True)
        for _ in range(30):
            p.step()
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1600, 900))
            out = ctx.simple_framebuffer(r.size)
            c = p.camera
            for i in range(6):
                if i < 4:
                    c.preset(i)
                elif i == 4:
                    c.sensor = "head"
                else:
                    c.preset(0)
                    c.daylight = False
                r.draw(c, out, reuse_shadows=i in (1, 2, 3, 4))
                snapshot(out, folder / f"{label}-{i}.png")
                if i == 0:
                    daylight = out.read()
                if i == 4:
                    validate(r, e, folder, label)
                assert ctx.error == "GL_NO_ERROR"
            # The same room must render identically after a full night/day cycle.
            assert out.read() != daylight
            c.daylight = True
            r.draw(c, out)
            assert out.read() == daylight
            assert ctx.error == "GL_NO_ERROR"
        finally:
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    capture(parser.parse_args().label)

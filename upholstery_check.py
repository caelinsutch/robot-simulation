import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Playback, Renderer, mesh_data, snapshot, window


def topology(m, d, r):
    from upholstery import cover

    assert sorted(r.pads.values()) == list(range(6))
    for i, panel in r.pads.items():
        p, n, uv, f = cover(panel)
        a, b, c = p[f].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)
        assert ((n[f] * area[:, None, :]).sum(2) > 0).all()
        assert (area * a).sum() > 0
        # A closed oriented shell has one of each directed half-edge.
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        keys = edges[:, 0] * len(p) + edges[:, 1]
        assert len(np.unique(keys)) == len(keys)
        np.testing.assert_array_equal(
            np.sort(keys), np.sort(edges[:, 1] * len(p) + edges[:, 0])
        )
        v, _ = mesh_data(m, i)
        world = v[:, :3] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
        np.testing.assert_allclose(world, p, atol=1e-6)
        assert np.isfinite(v).all()
        assert (uv[:, 0] == 0).sum() > 400
    print("All six shells closed with consistent normals and world poses", flush=True)


def load_test(e, r, p, out, path, label, movie):
    from grip_demo import encoder
    from realtime import ROOT, resting_seat
    from upholstery import cover

    # Compare with the pillow load present. The reset state has zero spring
    # displacement before the loose pillows actually settle onto the seat.
    j = e.m.jnt_qposadr[e.m.joint("seat2_0_0").id]
    baseline = resting_seat(p, j)
    print("Resting compression under pillows (mm)", 1000 * baseline.max(), flush=True)
    p.reset(cushion=True)
    c = p.camera
    c.eye = np.array([-1.63, 0.11, 0.828])
    c.target = np.array([-2.402, 0.613, 0.561])
    c.mm = 43
    # Read back the actual GPU deformation, including normal transport.
    ctx = r.ctx
    prog = ctx.program(
        vertex_shader=(ROOT / "shaders/surface.vert").read_text(), varyings=["P", "N"]
    )
    prog["vp"].write(np.eye(4, dtype="f"))
    prog["model"].write(np.eye(4, dtype="f"))
    prog["compression"] = 8
    prog["pad"] = 2
    base, n, _uv, _ = cover(2)
    inputs = ctx.buffer(np.c_[base, n].astype("f"))
    vao = ctx.vertex_array(prog, [(inputs, "3f 3f", "pos", "normal")])
    result = ctx.buffer(reserve=len(base) * 24)
    ff = encoder(out, "Upholstery") if movie else None
    peak = 0
    loaded = False
    try:
        for k in range(140):
            p.step()
            load = e.d.qpos[j : j + 20].max()
            sample = (load > peak and load > 0.025) or k in (0, 65, 128)
            peak = max(peak, load)
            if not sample and not (movie and k % 2 == 0):
                continue
            r.draw(c, out)
            if ff and k % 2 == 0:
                ff.stdin.write(out.read())
            if sample:
                out.use()
                r.compression.use(8)
                prog["ball"] = tuple(e.d.body("weight").xpos)
                vao.transform(result, vertices=len(base))
                data = np.frombuffer(result.read(), np.float32).reshape(-1, 6)
                assert np.isfinite(data).all()
                np.testing.assert_allclose(
                    np.linalg.norm(data[:, 3:], axis=1), 1.0, atol=1e-5
                )
                move = data[:, :3] - base
                sag = -move[:, 2].min()
                bulge = move[:, 0].max()
                print(
                    k,
                    "spring, rendered sag, front bulge (mm)",
                    np.round(np.array([load, sag, bulge]) * 1000, 2),
                    flush=True,
                )
                # The smooth spring field and the local spherical contact
                # correction are independent. Measure each against its input.
                prog["ball"] = (0.0, 0.0, -5.0)
                vao.transform(result, vertices=len(base))
                raw = np.frombuffer(result.read(), np.float32).reshape(-1, 6)[:, :3]
                assert abs((base[:, 2] - raw[:, 2]).max() - load) < 0.004
                radii = np.linalg.norm(raw - e.d.body("weight").xpos, axis=1)
                outside = radii > 0.1235
                np.testing.assert_allclose(data[outside, :3], raw[outside], atol=1e-6)
                assert np.linalg.norm(data[:, :3] - raw, axis=1).max() < 0.015
                assert bulge < 0.020
                gap = (
                    np.linalg.norm(data[:, :3] - e.d.body("weight").xpos, axis=1).min()
                    - 0.12
                )
                print(
                    "Ball to upholstery clearance (mm)",
                    round(gap * 1000, 2),
                    flush=True,
                )
                assert gap >= 0
                if k == 65:
                    assert gap < 0.001
                    assert 0.03 < sag < 0.07 and bulge > 0.001
                    loaded = True
                if k == 128:
                    residual = abs(e.d.qpos[j : j + 20] - baseline).max()
                    print("Peak residual compression (mm)", 1000 * residual, flush=True)
                    assert residual < 0.004 and bulge < 0.001
                if k in (0, 65, 128):
                    snapshot(out, path / f"{label}-load-{k}.png")
                assert ctx.error == "GL_NO_ERROR"
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
    assert loaded and 0.06 < peak < 0.10 and not e.d.warning.number.any()


def views(e, label, movie):
    path = Path("outputs/upholstery")
    path.mkdir(parents=True, exist_ok=True)
    p = Playback(e)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1728, 1080))
        out = ctx.simple_framebuffer(r.size)
        m, d = e.m, e.d
        topology(m, d, r)
        for _ in range(35):
            p.step()
        c = p.camera
        for view, eye, target, mm in [
            ("wide", (-0.54, -1.17, 1.27), (-2.76, -0.24, 0.81), 24),
            ("seat", (-1.59, -0.42, 0.94), (-2.43, -1.082, 0.535), 44),
            ("back", (-1.88, -0.84, 1.29), (-2.925, -0.406, 0.88), 47),
            ("front", (-1.41, -0.81, 0.53), (-2.33, -0.73, 0.454), 42),
        ]:
            c.eye = np.array(eye)
            c.target = np.array(target)
            c.mm = mm
            r.draw(c, out)
            snapshot(out, path / f"{label}-{view}.png")
            assert ctx.error == "GL_NO_ERROR"
        load_test(e, r, p, ctx.simple_framebuffer((1280, 800)), path, label, movie)
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    with Apartment(look_at_table=True) as env:
        views(env, args.label, args.movie)

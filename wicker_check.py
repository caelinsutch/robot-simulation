"""Inspect the basket in the apartment and test loaded contacts."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Camera, Renderer, snapshot, window
from run import Apartment


def views(e, label):
    e.reset(seed=3, options={"mess": "tidy"})
    a = e.normalize(e.d.ctrl)
    for _ in range(10):
        e.step(a)
    _, ctx = window(False)
    folder = Path("outputs/wicker")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        r = Renderer(ctx, e, (1500, 1000))
        out = ctx.simple_framebuffer(r.size)
        for i, (eye, target, mm) in enumerate(
            [
                ((-0.85, -2.27, 0.733), (-1.86, -1.219, 0.145), 44),
                ((-1.48, -1.67, 0.418), (-1.71, -1.504, 0.186), 54),
                ((-1.651, -1.433, 0.476), (-1.86, -1.219, 0.176), 43),
                ((-1.86, -2.01, 0.324), (-1.946, -1.46, 0.171), 49),
                ((-1.231, -1.653, 0.11), (-1.54, -1.423, 0.067), 44),
                ((-1.84, -1.228, 1.302), (-1.86, -1.219, 0.0), 41),
            ]
        ):
            cam = Camera()
            cam.eye = np.array(eye) + [0.18, -0.074, 0]
            cam.target = np.array(target) + [0.18, -0.074, 0]
            cam.mm = mm
            r.draw(cam, out)
            snapshot(out, folder / f"{label}-{i}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def push(e, record=None):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    m, d = e.m, e.d
    basket = d.body("basket")
    ball = d.body("weight")
    surface = m.geom("weight_surface").id
    walls = {m.geom(f"woven_side{i}").id for i in range(20)}
    start = basket.xpos.copy()
    hit = False
    try:
        for k in range(950):
            basket.xfrc_applied[0] = 138 if 180 <= k < 270 else 0
            mj.mj_step(m, d)
            if k % 10 == 9:
                hit |= any(
                    surface in c.geom and any(g in walls for g in c.geom)
                    for c in d.contact
                )
                local = basket.xmat.reshape(3, 3).T @ (ball.xpos - basket.xpos)
                assert (
                    np.all(abs(local) < [0.236, 0.16, 0.054]) and basket.xmat[8] > 0.98
                )
                if record:
                    record(k // 10)
    finally:
        basket.xfrc_applied[:] = 0
    print(
        "Travel (m)",
        basket.xpos - start,
        "side contact",
        hit,
        "ball speed",
        np.linalg.norm(ball.cvel[3:]),
        flush=True,
    )
    assert (
        hit
        and basket.xpos[0] - start[0] > 0.18
        and np.linalg.norm(ball.cvel[3:]) < 0.01
    )
    assert not d.warning.number.any()


def film(e):
    from grip_demo import encoder

    e.reset(seed=3)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        ff = encoder(out, "Basket-slide")

        def record(k):
            cam.eye = np.array([-0.94 - 0.28 * k / 94, -2.56, 1.08])
            cam.target = np.array([-1.53, -1.34, 0.142])
            cam.mm = 36
            r.draw(cam, out)
            ff.stdin.write(out.read())
            if k in [7, 29, 90]:
                snapshot(out, Path(f"outputs/wicker/push-{k}.png"))
            assert ctx.error == "GL_NO_ERROR"

        try:
            push(e, record)
        finally:
            ff.stdin.close()
            assert ff.wait() == 0
    finally:
        ctx.release()
        glfw.terminate()


def gap(shell, faces, center):
    """Distance from the nominal sphere to the closest point on the woven bed."""
    tri = shell[faces] - center
    a, b, c = tri[tri[:, :, 2].max(axis=1) < -0.08].transpose(1, 0, 2)

    def dot(x, y):
        return (x * y).sum(axis=1)

    # Test all segments, including endpoints, then projections onto face interiors.
    def segment(p, q):
        v = q - p
        t = np.clip(-dot(p, v) / np.maximum(dot(v, v), 1e-18), 0, 1)
        h = p + t[:, None] * v
        return dot(h, h)

    axis = np.cross(b - a, c - a)
    inside = (
        (dot(np.cross(a, b), axis) >= 0)
        & (dot(np.cross(b, c), axis) >= 0)
        & (dot(np.cross(c, a), axis) >= 0)
        & (dot(axis, axis) > 1e-22)
    )
    plane = dot(a, axis) ** 2 / np.maximum(dot(axis, axis), 1e-22)
    dist = np.minimum.reduce(
        (segment(a, b), segment(b, c), segment(c, a), np.where(inside, plane, np.inf))
    )
    return np.sqrt(dist.min()) - 0.12


def check(e):
    import wicker
    from appliance_check import check_selection
    from lived_in import arrange
    from realtime import Playback, mesh_data
    from rug import CENTER, HALF

    p = Playback(e, "tidy", 0)
    m, d = e.m, e.d
    basket = d.body("basket")
    ball = d.body("weight")
    p.camera.eye = np.array([-0.92, -2.7, 0.76])
    p.camera.target = basket.xpos.copy()
    p.camera.mm = 34
    check_selection(p, ball.xpos, "weight")
    check_selection(p, basket.xpos + [0.105, -0.284, 0.031], "basket")
    assert np.isclose(m.body_mass[basket.id], 1.08)
    i = int(m.body_geomadr[basket.id] + m.body_geomnum[basket.id] - 1)
    vertices, faces = mesh_data(m, i)
    shell = (
        vertices[:, :3] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
    ) - basket.xpos
    assert faces.max() < len(vertices)
    # The convex outline suffices to bound all reed samples in each pose.
    directions = np.arange(128) * np.pi / 64
    dirs = np.stack([np.cos(directions), np.sin(directions)], axis=1)
    hull = shell[(shell[:, :2] @ dirs.T).argmax(0)]
    rim = wicker.contour(0.382, 0.291, 0.075)
    error = abs((hull[:, :2] @ dirs.T).max(0) - (rim @ dirs.T).max(0))
    print("Largest rim support error mm", error.max() * 1e3, flush=True)
    assert error.max() < 0.017
    for seed in range(400):
        mj.mj_resetDataKeyframe(m, d, m.key("home").id)
        arrange(e, "busy" if seed % 2 else "slight", seed)
        mj.mj_forward(m, d)
        edges = hull @ basket.xmat.reshape(3, 3).T + basket.xpos
        assert (abs(edges[:, :2] - CENTER) < HALF).all() and edges[:, 0].min() > -2.2
        for c in d.contact:
            if any(k in (basket.id, ball.id) for k in m.geom_bodyid[c.geom]):
                assert c.dist >= -0.0001, (seed, c.geom, c.dist)
    print("400 basket starts clear", flush=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    mj.mj_step(m, d, nstep=250)
    start = ball.xpos.copy()
    mj.mj_step(m, d, nstep=1000)
    drift = np.linalg.norm(ball.xpos - start)
    print("Settled drift mm over 1s", drift * 1000, flush=True)
    assert drift < 0.001 and not d.warning.number.any()
    distances = []
    for opts in (
        {"mess": "busy", "layout": 18},
        {"mess": "tidy"},
        {"mess": "slight", "layout": 7},
    ):
        if distances:
            e.reset(seed=3, options=opts)
            mj.mj_step(m, d, nstep=300)
        center = (ball.xpos - basket.xpos) @ basket.xmat.reshape(3, 3)
        distances.append(gap(shell, faces, center))
    print("Visual gaps (mm)", 1000 * np.array(distances), flush=True)
    assert max(abs(np.array(distances))) < 0.002
    push(e)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    Path("outputs/wicker").mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True) as e:
        if args.check:
            check(e)
        elif args.movie:
            film(e)
        else:
            views(e, args.label)

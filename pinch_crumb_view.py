"""Close the PiPER fingers over a line of flakes by prescribing joint positions."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from arms import solve
from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window


def view(e, movie=False):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    m, d = e.m, e.d
    d.joint("object_pose").qpos[:3] = [0.916, 0.14, 0.765]
    d.qpos[:7] = solve("piper", cloth=True)[0]
    d.qpos[7] = -d.qpos[6]
    ids = e.fragments.pads

    def pose():
        mj.mj_forward(m, d)
        return (
            d.geom_xpos[ids, 2] - (abs(d.geom_xmat[ids, 6:]) * m.geom_size[ids]).sum(1)
        ).min()

    for _ in range(6):
        z = pose()
        J = np.empty(3)
        for i, k in enumerate([1, 2, 4]):
            d.qpos[k] += 0.00001
            J[i] = (pose() - z) / 0.00001
            d.qpos[k] -= 0.00001
        d.qpos[[1, 2, 4]] += J * (0.74014 - z) / (J @ J)
    print("low", pose(), d.geom_xpos[ids], flush=True)
    f = e.fragments
    f.poses(d)
    x = d.geom_xpos[ids[:2], 0].mean()
    print("mid", x, flush=True)
    rng = np.random.default_rng(7)
    f.state[:25, :2] = [
        (x + rng.uniform(-0.009, 0.009), -0.235 + (i - 12) * 0.0021) for i in range(25)
    ]
    old = f.state.copy()
    ff = None
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([x - 0.164, -0.287, 0.84])
        cam.target = np.array([x, -0.235, 0.75])
        cam.mm = 54
        folder = Path("outputs/jaw-crumbs")
        folder.mkdir(exist_ok=True)
        path = np.linspace(0.034, 0.006, 35)
        if movie:
            ff = encoder(out, "Gather-crumbs")
            path = np.r_[path, np.full(7, path[-1]), path[::-1]]
        for i, g in enumerate(path):
            d.qpos[6:8] = [g, -g]
            assert 0.74 < pose() < 0.7403
            f.step(e)
            if movie or i in (0, 17, 34):
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
            if movie:
                ff.stdin.write(out.read())
            if i in (0, 17, 34, 76):
                snapshot(out, folder / f"grip-{i}.png")
        shift = np.abs(f.state[:25, 1] - old[:25, 1])
        print("shift", shift, flush=True)
        assert np.count_nonzero(shift > 0.002) > 8
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    import sys

    with Apartment(robot="piper") as e:
        view(e, "--movie" in sys.argv)

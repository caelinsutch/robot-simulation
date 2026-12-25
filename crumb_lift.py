"""Prescribe a PiPER joint path. The crumb is free after staging."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from arms import solve
from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window
from robot_finish import load_surfaces


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def path(e):
    m, d = e.m, e.d
    d.qpos[:7] = solve("piper", cloth=True)[0]
    d.qpos[6:8] = [0.011, -0.011]
    ids = e.fabrics.pinch.tips[0]
    axes = [1, 2, 4]

    def pose():
        mj.mj_kinematics(m, d)
        b = d.body("link6")
        return np.r_[d.xpos[m.geom_bodyid[ids]].mean(0)[[0, 2]], 0.1 * b.xmat[2]]

    fingers = [
        (i, vertices[:, :3])
        for i, (vertices, _, _) in load_surfaces(m, e.robot)
        if m.body(m.geom_bodyid[i]).name in ("link7", "link8")
    ]
    assert len(fingers) == 2
    result = []
    for i in range(105):
        target = np.array(
            [
                0.692 + 0.031 * smooth((i - 39) / 27),
                0.74018 + 0.041 * smooth((i - 25) / 24),
                0.0,
            ]
        )
        for _ in range(5):
            orig = d.qpos[axes].copy()
            err = target - pose()
            if np.linalg.norm(err) < 1e-7:
                break
            jac = []
            for j in axes:
                d.qpos[j] += 0.00001
                jac.append((pose() - target + err) * 1e5)
                d.qpos[j] -= 0.00001
            d.qpos[axes] = orig + np.linalg.solve(np.array(jac).T, err)
        assert np.linalg.norm(target - pose()) < 0.00001
        mj.mj_forward(m, d)
        for i, pts in fingers:
            z = (pts @ d.geom_xmat[i, 6:]).min() + d.geom_xpos[i, 2]
            assert abs(z - target[1]) < 0.00001, (z, target)
        result.append(d.qpos[:6].copy())
    return result


def trial(e, poses, initial, ratio, draw=None):
    f, d = e.fragments, e.d
    f.state[:] = initial
    index = f.state[:25, 6].argmax()
    row = f.state[index]
    hist = []
    for i, q in enumerate(poses):
        half = 0.011 + (ratio * row[6] - 0.011) * (
            smooth(i / 21) - smooth((i - 73) / 15)
        )
        d.qpos[:6] = q
        d.qpos[6:8] = [half, -half]
        mj.mj_forward(e.m, d)
        if i == 0:
            f.poses(d)
            mid = d.geom_xpos[e.fabrics.pinch.tips[0]].mean(0)
            row[:2] = mid[:2] + [-0.007, 0.001]
            print("start", mid, row, flush=True)
        f.step(e)
        if i == 72 and ratio < 0.9:
            mesh = f.render_mesh().reshape(len(initial), -1, 8)[index]
            assert np.isfinite(mesh).all()
            assert abs(np.ptp(mesh[:, 1]) - 2 * half) < 0.00001
        hist.append(row.copy())
        if draw:
            draw(i)
    assert not f.compression[index].any()
    h = np.array(hist)
    print(ratio, h[::10, :3], flush=True)
    return h


def test(e, film):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    e.d.joint("object_pose").qpos[:3] = [0.916, 0.14, 0.765]
    poses = path(e)
    initial = e.fragments.state.copy()
    for ratio in (1.2, 0.99):
        h = trial(e, poses, initial, ratio)
        assert h[:, 2].max() < 0.743
    ff = None
    if film:
        folder = Path("outputs/jaw-crumbs")
        folder.mkdir(exist_ok=True, parents=True)
        _, ctx = window(False)
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        ff = encoder(out, "Crumb-lift")
        cam = Camera()
        cam.eye = np.array([0.541, -0.241, 0.792])
        cam.target = np.array([0.698, -0.236, 0.761])
        cam.mm = 54

        def draw(i):
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            ff.stdin.write(out.read())
            if i in (0, 21, 49, 72, 78, 100):
                snapshot(out, folder / f"lift-{i}.png")

    try:
        h = trial(e, poses, initial, 0.81, draw if film else None)
        assert 0.779 < h[72, 2] < 0.783 and abs(h[72, 0] - h[0, 0] - 0.031) < 0.001
        np.testing.assert_allclose(np.diff(h[76:79, 5]) / 0.02, -9.81, atol=0.01)
        assert abs(h[-1, 2] - 0.74) < 1e-6 and h[78, 5] < 0
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    with Apartment(robot="piper") as e:
        test(e, "--movie" in sys.argv)

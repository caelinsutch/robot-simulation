"""Close and wide views of articulated kitchen fittings."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from joinery import check, parts, pull
from realtime import Camera, Renderer, snapshot, window
from run import Apartment


def contacts(e):
    """Probe each actual collision grip and compare with the turned midsection."""
    from cabinet_finish import hardware

    e.reset(seed=3)
    for opened in (False, True):
        for name in parts()[0]:
            slide = name.startswith("drawer")
            e.d.joint(name).qpos[0] = (0.28 if slide else 0.91) if opened else 0.0
        mj.mj_forward(e.m, e.d)
        for name in parts()[0]:
            slide = name.startswith("drawer")
            g = e.m.geom(name + "_grip")
            pose = e.d.geom(g.id)
            body = e.d.body(name)
            axis = 0 if slide else 2
            rot = body.xmat.reshape(3, 3)
            local = rot.T @ (pose.xpos - body.xpos)
            v, f = hardware(name)
            assert np.all(
                np.linalg.norm(
                    np.cross(
                        v[f[:, 1], :3] - v[f[:, 0], :3], v[f[:, 2], :3] - v[f[:, 0], :3]
                    ),
                    axis=1,
                )
                > 1e-12
            )
            barrel = v[abs(abs(v[:, 6]) - 1) < 0.02, :3] - local
            assert len(barrel)
            np.testing.assert_allclose(
                np.linalg.norm(np.delete(barrel, axis, 1), axis=1), 0.00845, atol=0.0005
            )
            for theta in (0.0, 0.6, 1.25):
                direction = np.array([0.0, np.cos(theta), np.sin(theta)])
                if not slide:
                    direction = direction[::-1]
                direction = rot @ direction
                hit = mj.mju_rayGeom(
                    pose.xpos,
                    pose.xmat,
                    g.size,
                    pose.xpos - 0.03 * direction,
                    direction,
                    g.type[0],
                )
                assert abs(hit - 0.02155) < 1e-6
            if slide:
                field = e.m.geom(name + "_field")
                gap = (
                    e.d.geom(field.id).xpos[1]
                    - field.size[1]
                    - pose.xpos[1]
                    - g.size[0]
                )
                assert abs(gap - 0.04855) < 1e-6
    print("26 open and closed grips passed radius and placement checks", flush=True)


def head():
    from PIL import Image

    from vision import VisionApartment

    with VisionApartment(sensors=("head",)) as v:
        v.reset(seed=3, options={"mess": "busy", "layout": 18})
        e = v.unwrapped
        for _ in range(24):
            e.step(e.normalize(e.d.ctrl))
        e.d.joint("head_yaw_joint").qpos[0] = 1.04
        e.d.joint("head_pitch_joint").qpos[0] = 0.0
        mj.mj_forward(e.m, e.d)
        obs = v.observation(None)
        assert v.observation_space.contains(obs)
        Image.fromarray(obs["head"]).save("outputs/joinery/head.png")


def views(e, label):
    folder = Path("outputs/joinery")
    folder.mkdir(parents=True, exist_ok=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    a = e.normalize(e.d.ctrl)
    for _ in range(20):
        e.step(a)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1600, 1000))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        for i, (eye, aim, mm) in enumerate(
            [
                ((0.17, 0.11, 1.43), (0.93, 2.45, 1.13), 28),
                ((1.66, 1.3, 1.13), (0.96, 2.18, 0.651), 46),
                ((1.22, 1.82, 0.884), (0.96, 2.171, 0.777), 56),
                ((0.23, 1.95, 1.93), (-0.08, 2.5, 1.806), 51),
                ((1.2, 1.14, 1.29), (0.963, 1.96, 0.72), 53),
            ]
        ):
            if i == 4:
                for _ in range(40):
                    pull(e.d, "drawer4_2", 0.365)
                    e.step(a)
            cam.eye, cam.target, cam.mm = np.array(eye), np.array(aim), mm
            r.draw(cam, out)
            snapshot(out, folder / f"{label}-{i}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    parser.add_argument("--physics", action="store_true")
    parser.add_argument("--head", action="store_true")
    args = parser.parse_args()
    with Apartment(look_at_table=True) as e:
        contacts(e)
        views(e, args.label)
        if args.physics:
            check(e)

    if args.head:
        head()

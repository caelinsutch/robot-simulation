"""Inspect the bowl and lemon contacts in the detailed apartment."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Camera, Renderer, snapshot, window
from run import Apartment


def starts(e):
    import mujoco as mj

    from fruit import LEMONS
    from lived_in import arrange

    ids = {e.m.body(name).id for name in [*LEMONS, "bowl"]}
    for k in range(400):
        mj.mj_resetDataKeyframe(e.m, e.d, e.m.key("home").id)
        arrange(e, ("slight", "busy")[k % 2], k // 2)
        mj.mj_forward(e.m, e.d)
        for contact in e.d.contact:
            if ids.intersection(e.m.geom_bodyid[contact.geom]):
                assert contact.dist >= -0.0001, (k, contact.dist, contact.geom)
        for label in list(LEMONS)[: 1 if k % 2 else 2]:
            body = e.d.body(label)
            assert 0.775 < body.xpos[2] < 0.797, (k, label, body.xpos)
            assert any(body.id in e.m.geom_bodyid[c.geom] for c in e.d.contact), (
                k,
                label,
                body.xpos,
            )
    print("400 initial layouts passed", flush=True)


def clearance(d, name):
    """Measure vertical gap from peel vertices to actual wood triangles."""
    from fruit import scan

    b = d.body("bowl")
    fruit = d.body(name)
    p = scan(name)[0] @ fruit.xmat.reshape(3, 3).T + fruit.xpos
    p = (p - b.xpos) @ b.xmat.reshape(3, 3)
    v, f = scan("bowl")
    triangles = v[f]
    low, high = p.min(0), p.max(0)
    keep = (triangles.max(1)[:, :2] >= low[:2]).all(1) & (
        triangles.min(1)[:, :2] <= high[:2]
    ).all(1)
    a, b, c = triangles[keep].transpose(1, 0, 2)
    u, w = b - a, c - a
    det = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
    up = det > 1e-12
    a, u, w, det = a[up], u[up], w[up], det[up]
    delta = np.inf
    for chunk in np.array_split(p[p[:, 2] < p[:, 2].mean()], 12):
        dx, dy, dz = (chunk[:, None, :] - a).T
        i = (dx * w[:, 1, None] - dy * w[:, 0, None]) / det[:, None]
        j = (dy * u[:, 0, None] - dx * u[:, 1, None]) / det[:, None]
        gap = dz - i * u[:, 2, None] - j * w[:, 2, None]
        delta = min(
            delta, np.min(gap, where=(i >= 0) & (j >= 0) & (i + j <= 1), initial=np.inf)
        )
    return delta


def settle(e):
    import mujoco as mj

    from fruit import BOWL, LEMONS, scan

    for k, level in enumerate(("tidy", "slight", "busy")):
        e.reset(seed=3, options={"mess": level, "layout": 18})
        d = e.d
        mj.mj_step(e.m, d, nstep=e.skip * 120)
        mj.mj_forward(e.m, d)
        gap = []
        for j, name in enumerate(LEMONS):
            body = d.body(name)
            if j < 3 - k:
                gap.append(clearance(d, name))
            else:
                p = scan(name)[0] @ body.xmat.reshape(3, 3).T + body.xpos
                gap.append(p[:, 2].min() - (0.94 if j == 1 else 0.74))
        drift = np.linalg.norm(d.body("bowl").xpos - BOWL)
        speed = max(
            np.linalg.norm(d.joint("free_" + n).qvel[:3]) for n in ["bowl", *LEMONS]
        )
        print(
            level,
            "gap mm",
            np.round(np.array(gap) * 1000, 3),
            "bowl drift mm",
            round(drift * 1000, 4),
            "max mm/s",
            round(speed * 1000, 4),
            flush=True,
        )
        assert drift < 0.0003 and speed < 0.003 and not d.warning.number.any()
        assert min(gap) > -0.001 and max(gap) < 0.002


def movie(e):
    """Release a loose lemon once. Render each 20 ms step at half speed."""
    import mujoco as mj

    from fruit import lay
    from grip_demo import encoder

    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    d = e.d
    a = e.normalize(d.ctrl)
    for _ in range(68):
        e.step(a)
    lay(d, "lemon.002", 0.82, 0.484, 0.844, 1.28, 1.1, 0.205)
    d.joint("free_lemon.002").qvel[:] = (-0.14, 0.15, 0.0, 0.23, 0.5, 0.34)
    mj.mj_forward(e.m, d)
    folder = Path("outputs/fruit")
    folder.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([0.462, 0.109, 1.102])
        cam.target = np.array([0.775, 0.51, 0.808])
        cam.mm = 47
        ff = encoder(out, "Lemon-drop")
        ids = {d.body(name).id for name in ("bowl", "lemon.002")}
        contact = False
        start = d.body("lemon").xpos.copy()
        motion = 0.0
        peak = 0.0
        try:
            for k in range(100):
                r.draw(cam, out)
                if k in (0, 9, 28, 99):
                    snapshot(out, folder / f"drop-{k}.png")
                assert ctx.error == "GL_NO_ERROR"
                ff.stdin.write(out.read())
                e.step(a)
                for c in d.contact:
                    if set(e.m.geom_bodyid[c.geom]) == ids:
                        contact = True
                        peak = max(peak, -c.dist)
                motion = max(motion, np.linalg.norm(d.body("lemon").xpos - start))
        finally:
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("ffmpeg failed")
    finally:
        ctx.release()
        glfw.terminate()
    print(
        "max overlap mm", peak * 1000, "other lemon moved mm", motion * 1000, flush=True
    )
    assert contact and peak < 0.003 and not d.warning.number.any()
    for name in ("lemon", "lemon.002"):
        delta = d.body(name).xpos - d.body("bowl").xpos
        print(name, "offset", delta, "gap mm", clearance(d, name) * 1000, flush=True)
        assert (
            np.linalg.norm(delta) < 0.07
            and np.linalg.norm(d.joint("free_" + name).qvel[:3]) < 0.005
        )


def views(e, label):
    folder = Path("outputs/fruit")
    folder.mkdir(parents=True, exist_ok=True)
    _, ctx = window(False)
    try:
        e.reset(seed=3)
        r = Renderer(ctx, e, (1600, 1000))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        for seed, level in [(0, "tidy"), (18, "busy"), (7, "slight")]:
            e.reset(seed=3, options={"mess": level, "layout": seed})
            a = e.normalize(e.d.ctrl)
            for _ in range(24):
                e.step(a)
            for name in ["bowl", "lemon", "lemon.001", "lemon.002"]:
                print(
                    seed,
                    name,
                    e.d.body(name).xpos.round(5),
                    e.d.body(name).xmat[2::3].round(3),
                    flush=True,
                )
            for shot, eye, aim, mm in [
                ("table", (0.435, 0.145, 1.136), (0.775, 0.51, 0.788), 48),
                ("low", (0.315, 0.507, 0.863), (0.775, 0.51, 0.792), 43),
                ("top", (0.76, 0.496, 1.465), (0.775, 0.51, 0.788), 52),
                ("loose", (0.55, 0.249, 0.88), (0.84, 0.29, 0.76), 64),
            ]:
                if shot == "loose":
                    if not seed:
                        continue
                    aim = e.d.body("lemon.002").xpos.copy()
                    eye = aim + [-0.16, -0.145, 0.098]
                cam.eye = np.array(eye)
                cam.target = np.array(aim)
                cam.mm = mm
                r.draw(cam, out)
                snapshot(out, folder / f"{label}-{shot}-{seed}.png")
                assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def inspection(v, folder):
    """Additional sensor view with only the head joints repositioned."""
    import mujoco as mj
    from PIL import Image

    from realtime import SENSORS

    e = v.unwrapped
    for name, value in (("head_yaw_joint", 0.53), ("head_pitch_joint", 0.39)):
        lo, hi = e.m.joint(name).range
        assert lo <= value <= hi
        e.d.joint(name).qpos[0] = value
    mj.mj_forward(e.m, e.d)
    cam = e.d.cam(SENSORS["head"])
    delta = e.d.body("bowl").xpos - cam.xpos
    assert -np.dot(cam.xmat[2::3], delta) / np.linalg.norm(delta) > 0.94
    obs = v.observation(None)
    assert v.observation_space.contains(obs) and v.ctx.error == "GL_NO_ERROR"
    Image.fromarray(obs["head"]).save(folder / "inspection.png")


def cameras():
    from PIL import Image

    from arms import MODELS
    from vision import VisionApartment

    folder = Path("outputs/fruit")
    folder.mkdir(parents=True, exist_ok=True)
    for robot in MODELS:
        with VisionApartment(robot=robot) as v:
            obs, _ = v.reset(seed=3, options={"mess": "slight", "layout": 7})
            assert v.observation_space.contains(obs)
            assert v.ctx.error == "GL_NO_ERROR"
            for key in v.sensors:
                Image.fromarray(obs[key]).save(folder / f"{robot}-{key}.png")
            if robot == "taku":
                inspection(v, folder)
            print(robot, v.sensors, "reset RGB verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--cameras", action="store_true")
    args = parser.parse_args()
    if args.cameras:
        cameras()
        raise SystemExit
    with Apartment(look_at_table=True) as e:
        if args.movie:
            movie(e)
        elif args.check:
            starts(e)
            settle(e)
        else:
            views(e, args.label)

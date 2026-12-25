"""Check countertop staging, jar contacts and lid removal."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Camera, Renderer, snapshot, window
from run import Apartment


def starts(e):
    import mujoco as mj

    from appliances import JARS
    from lived_in import arrange

    seen = set()
    for seed in range(200):
        for busy in (False, True):
            level = "busy" if busy else "slight"
            # Inspect initial rigid contacts without advancing the cloth or robot.
            mj.mj_resetDataKeyframe(e.m, e.d, e.m.key("home").id)
            arrange(e, level, seed)
            mj.mj_forward(e.m, e.d)
            for contact in e.d.contact:
                names = [e.m.body(e.m.geom_bodyid[g]).name for g in contact.geom]
                if any(
                    name.startswith(("pottery", "jar_lid", "spoon")) for name in names
                ):
                    assert contact.dist > -0.00001, (seed, level, names, contact.dist)
            for i, (_, _, r, h, _) in enumerate(JARS):
                x, y, z = e.d.body(f"pottery{i}").xpos
                if z > 1.8:
                    assert 0.48 + r < x < 2.95 - r and 2.58 + r < y < 2.90 - r
                else:
                    seen.add(i)
                    assert 1.52 + r < x < 1.742 - r
    assert seen == {1, 2, 3, 4, 7}
    print("400 starts clear", flush=True)


def physics(e):

    from appliance_check import check_selection
    from appliances import JARS
    from realtime import Playback

    p = Playback(e, "busy", 18)
    d = e.d
    a = e.normalize(d.ctrl)
    active = next(i for i in range(8) if d.body(f"pottery{i}").xpos[2] < 1.4)
    crock = d.body(f"pottery{active}")
    start = crock.xpos.copy()
    for _ in range(45):
        e.step(a)
    assert np.linalg.norm(crock.xpos - start) < 0.003
    spoon = d.body("spoon")
    assert 0.972 < spoon.xpos[2] < 1.002 and 0.43 < spoon.xmat[8] < 0.99
    assert any(
        {e.m.geom_bodyid[g] for g in c.geom} == {spoon.id, crock.id} for c in d.contact
    )
    p.camera.eye = np.array([1.19, 1.66, 1.53])
    p.camera.target = np.array([1.61, 2.53, 1.045])
    p.camera.mm = 35
    check_selection(p, spoon.xpos + spoon.xmat[2::3] * 0.201, "spoon")
    check_selection(
        p, d.body(f"jar_lid{active}").xpos + [0, 0, 0.024], f"jar_lid{active}"
    )
    print("spoon settled in jar, both picks passed", flush=True)
    # Apply only a vertical force to a seated lid, then let gravity reseat it.
    i = 5
    lid = d.body(f"jar_lid{i}")
    jar = d.body(f"pottery{i}")
    origin = jar.xpos.copy()
    height = JARS[i][3] / 2
    peak = 0
    for k in range(88):
        speed = d.joint(f"free_jar_lid{i}").qvel[2]
        goal = origin[2] + height + (0.073 if k < 32 else 0)
        lid.xfrc_applied[2] = (
            e.m.body_mass[lid.id] * (9.81 + 121 * (goal - lid.xpos[2]) - 21 * speed)
            if k < 55
            else 0
        )
        e.step(a)
        peak = max(peak, lid.xpos[2] - jar.xpos[2] - height)
        assert np.linalg.norm(jar.xpos - origin) < 0.003
    assert peak > 0.068 and abs(lid.xpos[2] - jar.xpos[2] - height) < 0.001
    assert not d.warning.number.any()
    print("lid free travel", peak, "m, reseated", flush=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    np.testing.assert_array_equal(start, crock.xpos)


def reseat(e, draw=None):
    """External forces only. Extract the spoon and return the loose lid."""
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    d = e.d
    a = e.normalize(d.ctrl)
    for _ in range(29):
        e.step(a)
    jar, spoon, lid = [d.body(n) for n in ("pottery1", "spoon", "jar_lid1")]
    start = jar.xpos.copy()
    initial = lid.xpos.copy()
    raised = start + [0, 0, 0.19]

    def ramp(k, at, duration):
        f = np.clip((k - at) / duration, 0, 1)
        return f * f * (3 - 2 * f)

    def guide(body, target):
        speed = d.joint("free_" + e.m.body(body.id).name).qvel[:3]
        body.xfrc_applied[:3] = e.m.body_mass[body.id] * (
            360 * (target - body.xpos) - 34 * speed + [0, 0, 9.81]
        )

    for k in range(192):
        if k >= 6:
            guide(
                spoon,
                start + [0.12 * ramp(k, 49, 35), 0, -0.026 + 0.425 * ramp(k, 13, 53)],
            )
            axis = spoon.xmat[2::3]
            omega = spoon.xmat.reshape(3, 3) @ d.joint("free_spoon").qvel[3:]
            spoon.xfrc_applied[3:] = 0.071 * np.cross(axis, [0, 0, 1]) - 0.009 * (
                omega - axis * axis.dot(omega)
            )
        if 69 <= k < 159:
            t = ramp(k, 96, 32)
            pos = initial * (1 - t) + raised * t
            pos[2] = (
                initial[2]
                + (raised[2] - initial[2]) * ramp(k, 69, 29)
                - 0.111 * ramp(k, 131, 22)
            )
            guide(lid, pos)
        else:
            lid.xfrc_applied[:] = 0
        e.step(a)
        if k == 57:
            assert spoon.xpos[2] - 0.036 > jar.xpos[2] + 0.0775
        if draw and k % 2 == 0:
            draw(k)
    print("lid offset", lid.xpos - jar.xpos, "jar drift", jar.xpos - start, flush=True)
    assert np.linalg.norm(lid.xpos - jar.xpos - [0, 0, 0.0775]) < 0.004
    assert np.linalg.norm(jar.xpos - start) < 0.004 and not d.warning.number.any()
    spoon.xfrc_applied[:] = 0


def movie(e):
    from grip_demo import encoder

    _, ctx = window(False)
    try:
        e.reset(seed=3)
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([1.18, 1.72, 1.607])
        cam.target = np.array([1.602, 2.53, 1.068])
        cam.mm = 38
        ff = encoder(out, "Pantry")
        folder = Path("outputs/pantry")
        folder.mkdir(parents=True, exist_ok=True)

        def draw(k):
            r.draw(cam, out)
            if k in (0, 42, 114, 190):
                snapshot(out, folder / f"lift-{k}.png")
            assert ctx.error == "GL_NO_ERROR"
            ff.stdin.write(out.read())

        try:
            reseat(e, draw)
        finally:
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("ffmpeg failed")
    finally:
        ctx.release()
        glfw.terminate()


def views(e):
    folder = Path("outputs/pantry")
    folder.mkdir(parents=True, exist_ok=True)
    _, ctx = window(False)
    try:
        e.reset(seed=3)
        r = Renderer(ctx, e, (1600, 1000))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        for seed, level in [(18, "busy"), (7, "slight"), (37, "busy"), (0, "tidy")]:
            e.reset(seed=3, options={"mess": level, "layout": seed})
            a = e.normalize(e.d.ctrl)
            for _ in range(27):
                e.step(a)
            for label, eye, aim, mm in [
                ("counter", (1.085, 1.743, 1.59), (1.53, 2.526, 1.067), 43),
                ("shelf", (0.51, 1.634, 2.087), (1.312, 2.741, 1.878), 39),
                ("wide", (-0.16, 0.39, 1.686), (1.337, 2.47, 1.382), 28),
            ]:
                cam.eye = np.array(eye)
                cam.target = np.array(aim)
                cam.mm = mm
                r.draw(cam, out)
                snapshot(out, folder / f"{label}-{seed}.png")
                assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def cameras():
    import mujoco as mj
    from PIL import Image

    from vision import VisionApartment

    folder = Path("outputs/pantry")
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("taku", "so101", "piper"):
        with VisionApartment(robot=name) as v:
            v.reset(seed=3, options={"mess": "busy", "layout": 18})
            e = v.unwrapped
            for _ in range(25):
                e.step(e.normalize(e.d.ctrl))
            if name == "taku":
                e.d.joint("head_yaw_joint").qpos[0] = 1.04
                e.d.joint("head_pitch_joint").qpos[0] = 0.0
                mj.mj_forward(e.m, e.d)
            obs = v.observation(None)
            assert v.observation_space.contains(obs)
            assert not e.d.warning.number.any()
            for key in v.sensors:
                Image.fromarray(obs[key]).save(folder / f"{name}-{key}.png")
            print(name, v.sensors, "state", e.m.nq, e.m.nv, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="store_true")
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--cameras", action="store_true")
    args = parser.parse_args()
    if args.cameras:
        cameras()
        raise SystemExit
    with Apartment(look_at_table=True) as e:
        if args.movie:
            movie(e)
        elif args.views:
            views(e)
        else:
            starts(e)
            physics(e)

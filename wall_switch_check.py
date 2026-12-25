"""Verify the lighting rocker with contact, picking and robot observations."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from PIL import Image

from realtime import Playback, snapshot
from vision import VisionApartment
from wall_controls import PIVOT, PLATES, ROCKER, mesh
from ware_check import check_faces

OUT = Path("outputs/switch")


def physical(e):
    # Drive the block at the face for a few ticks with its weight supported.
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    m, d = e.m, e.d
    j = d.joint("object_pose")
    b = d.body("cube")
    action = e.normalize(d.ctrl)
    for offset, force, expected in [
        (-0.025, 0.25, True),
        (-0.025, 5, False),
        (-0.025, 5, False),
        (0.025, 5, True),
    ]:
        j.qpos[:] = [*PIVOT, 1, 0, 0, 0]
        j.qpos[1] -= 0.0301
        j.qpos[2] += offset
        j.qvel[:] = 0
        mj.mj_forward(m, d)
        b.xfrc_applied[:3] = [0, force, 9.81 * m.body_mass[b.id]]
        states = []
        for _ in range(4):
            e.step(action)
            states.append(e.task_lights)
        print(offset, force, states, flush=True)
        assert states[-1] == expected and not d.warning.number.any()
    b.xfrc_applied[:] = 0


def study(v):
    e = v.unwrapped
    p = Playback(e, "busy", 18)
    p.on_key(None, glfw.KEY_U, 0, glfw.PRESS, glfw.MOD_SHIFT)
    cam = p.camera
    out = v.ctx.simple_framebuffer((1600, 900))
    for name in ("on", "off", "again"):
        v.gpu.draw(cam, out, reuse_shadows=name != "on")
        snapshot(out, OUT / f"{name}.png")
        if name == "on":
            initial = out.read()
            p.select((640, 360), (1280, 720))
            assert not cam.task_lights and not v.cam.task_lights
        elif name == "off":
            p.on_key(None, glfw.KEY_U, 0, glfw.PRESS, 0)
            assert cam.task_lights and v.cam.task_lights
        else:
            assert initial == out.read()
    cam.eye = np.array([1.27, 1.124, 1.308])
    cam.target = np.array([0.811, 2.81, 1.17])
    cam.mm = 30
    for daylight in (False, True):
        cam.daylight = daylight
        v.gpu.draw(cam, out)
        snapshot(out, OUT / ("day.png" if daylight else "dusk.png"))
    for joint, value in [("head_yaw_joint", 1.142), ("head_pitch_joint", 0.1)]:
        e.d.joint(joint).qpos[0] = value
    mj.mj_forward(e.m, e.d)
    rgb = []
    for on in (False, True):
        cam.task_lights = on
        obs = v.observation(None)
        assert v.observation_space.contains(obs)
        rgb.append(obs["head"].astype(float))
        Image.fromarray(obs["head"]).save(OUT / f"head-{'on' if on else 'off'}.png")
    changed = (abs(rgb[1] - rgb[0]).max(axis=2) > 5).sum()
    print("Head pixels changed", changed, flush=True)
    assert changed > 100 and v.ctx.error == "GL_NO_ERROR"
    out.release()
    v.cam.task_lights = False
    p.on_key(None, glfw.KEY_M, 0, glfw.PRESS, 0)
    assert not p.camera.task_lights and not v.cam.task_lights
    v.reset(seed=3)
    assert p.camera.task_lights and v.cam.task_lights
    v.reset(seed=3, options={"task_lights": False})
    assert not p.camera.task_lights and not v.cam.task_lights
    print("Shared switch state and resets passed")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for name in (*PLATES, ROCKER):
        check_faces(*mesh(name))
    with VisionApartment(sensors=("head",)) as v:
        physical(v.unwrapped)
        study(v)

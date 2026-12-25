"""Exercise humanoids under gravity on the actual apartment floor."""

from pathlib import Path

import glfw
import numpy as np

from realtime import sensors, snapshot

OUT = Path("outputs/humanoids")


def capture(renderer, play, movie):
    from grip_demo import encoder

    OUT.mkdir(exist_ok=True, parents=True)
    env = play.env
    robot = env.robot
    play.on_key(None, glfw.KEY_R, 0, glfw.PRESS, 0)
    m, d = env.m, env.d
    out = renderer.ctx.simple_framebuffer(renderer.size)
    ff = encoder(out, "humanoids/" + robot) if movie else None
    wrist = m.cam(sensors(robot)["wrist"]).id
    start = d.cam_xpos[wrist].copy()
    base = d.qpos[:3].copy()
    peak = 0.0
    try:
        for k in range(134):
            play.step()
            assert not d.warning.number.any()
            assert np.linalg.norm(d.qpos[:3] - base) < 0.04
            peak = max(peak, np.linalg.norm(d.cam_xpos[wrist] - start))
            if k in (4, 62, 133) or (movie and k % 2 == 0):
                play.camera.sensor = None
                renderer.draw(play.camera, out)
                if movie and k % 2 == 0:
                    ff.stdin.write(out.read())
                assert renderer.ctx.error == "GL_NO_ERROR"
            if k in (4, 62, 133):
                print(robot, k, "travel", peak, "base", d.qpos[:3], flush=True)
                snapshot(out, OUT / f"{robot}-{k}.png")
                if k == 62:
                    for sensor in sensors(robot):
                        play.camera.sensor = sensor
                        renderer.draw(play.camera, out)
                        snapshot(out, OUT / f"{robot}-{sensor}.png")
                        assert renderer.ctx.error == "GL_NO_ERROR"
                    play.camera.sensor = None
        assert peak > 0.12
        assert play.gesture is None
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        out.release()


def cameras():
    from PIL import Image

    from humanoids import FILES
    from vision import VisionApartment

    OUT.mkdir(exist_ok=True, parents=True)
    for robot in FILES:
        with VisionApartment(robot=robot, sensors=tuple(sensors(robot))) as v:
            obs, _ = v.reset(seed=3, options={"mess": "busy", "layout": 37})
            assert v.observation_space.contains(obs)
            e = v.unwrapped
            action = e.normalize(e.d.ctrl)
            for _ in range(5):
                e.step(action)
            obs = v.observation(None)
            assert v.observation_space.contains(obs)
            assert np.isfinite(obs["joints"]).all()
            for name in v.sensors:
                pixels = obs[name]
                assert pixels.shape == (480, 640, 3) and pixels.std() > 12
                Image.fromarray(pixels).save(OUT / f"{robot}-rgb-{name}.png")
            replay = v.observation(None)
            for key in obs:
                np.testing.assert_array_equal(replay[key], obs[key])
            print(robot, "camera replay", v.sensors, obs["joints"].shape, flush=True)
            assert v.ctx.error == "GL_NO_ERROR"


if __name__ == "__main__":
    cameras()

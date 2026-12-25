"""Compare clear, veiled and overcast daylight at fixed poses."""

import sys
from pathlib import Path

import glfw
import numpy as np
from PIL import Image

from realtime import Apartment, Playback, Renderer, window
from vision import VisionApartment

OUT = Path("outputs/clouds")


def views(movie=False):
    with Apartment(look_at_table=True) as e:
        play = Playback(e, "busy", 18, household=True)
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1280, 800))
            dest = ctx.simple_framebuffer(r.size)

            def snap():
                r.draw(play.camera, dest)
                assert ctx.error == "GL_NO_ERROR"
                return (
                    np.frombuffer(dest.read(), "u1").reshape(800, 1280, 3)[::-1].copy()
                )

            if movie:
                from grip_demo import encoder

                play.on_key(None, glfw.KEY_T, 0, glfw.PRESS, 0)
                ff = encoder(dest, "Passing-cloud")
                try:
                    for i in range(130):
                        if i in (8, 76):
                            for _ in range(2 if i == 8 else 1):
                                play.on_key(
                                    None, glfw.KEY_D, 0, glfw.PRESS, glfw.MOD_SHIFT
                                )
                        play.advance_clouds(0.04)
                        if i == 32:
                            assert abs(e.clouds - 0.5) < 1e-6
                        if i == 68:
                            assert e.clouds == 1
                        r.draw(play.camera, dest)
                        assert ctx.error == "GL_NO_ERROR"
                        ff.stdin.write(dest.read())
                    assert e.clouds == 0
                finally:
                    ff.stdin.close()
                    assert ff.wait() == 0
            for label, key in [
                ("table", glfw.KEY_T),
                ("window", glfw.KEY_W),
                ("kitchen", glfw.KEY_Y),
                ("room", None),
            ]:
                if key:
                    play.on_key(None, key, 0, glfw.PRESS, 0)
                else:
                    play.camera.eye = np.array([2.49, -2.11, 1.54])
                    play.camera.target = np.array([-0.82, 0.13, 1.06])
                    play.camera.mm = 23
                photos = []
                for k in range(3):
                    assert e.clouds == k * 0.5
                    a = snap()
                    photos.append(a)
                    Image.fromarray(a).save(OUT / f"{label}-{k}.png")
                    play.on_key(None, glfw.KEY_D, 0, glfw.PRESS, glfw.MOD_SHIFT)
                    play.advance_clouds(2.0)
                print(label, [p.mean() for p in photos], flush=True)
                assert np.abs(photos[0].astype(float) - photos[-1]).mean() > 1
                np.testing.assert_allclose(photos[0], snap(), atol=1)
            for amount in (0, 0.25, 0.5, 0.75, 1):
                e.curtains = amount
                e.clouds = 1
                snap()
                value = r.hand_light.read_daylight().astype(float)
                j = int(amount >= 0.5)
                t = amount * 2 - j
                expected = (
                    (1 - t) * r.diffuse_fields[j] + t * r.diffuse_fields[j + 1]
                ) * [1.61, 1.49, 1.29]
                np.testing.assert_allclose(value, expected, atol=0.00001, rtol=0.001)
            play.camera.daylight = False
            cloudy = snap()
            e.clouds = 0
            np.testing.assert_allclose(cloudy, snap(), atol=1)
        finally:
            ctx.release()
            glfw.terminate()


def cameras():
    for robot in ("taku", "so101", "piper"):
        with VisionApartment(robot=robot) as v:

            def reset(cover, layout=18):
                a, info = v.reset(
                    seed=3, options={"layout": layout, "mess": "busy", "clouds": cover}
                )
                assert v.observation_space.contains(a)
                return a, info["clouds"]

            a, _ = reset(0)
            v.unwrapped.clouds = 1
            b = v.observation(None)
            for key in v.sensors:
                change = np.abs(a[key].astype(float) - b[key]).mean()
                print(robot, key, change, flush=True)
                assert change > 0.1
                Image.fromarray(np.hstack([a[key], b[key]])).save(
                    OUT / f"{robot}-{key}.png"
                )
            c, u = reset("random")
            _, w = reset("random", 19)
            d, z = reset("random")
            assert u == z and w != z
            for key in v.sensors:
                np.testing.assert_allclose(c[key], d[key], atol=1)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    cameras() if "--cameras" in sys.argv else views("--movie" in sys.argv)

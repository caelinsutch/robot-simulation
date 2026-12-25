"""Window lighting inspection from fixed cameras."""

from pathlib import Path

import glfw
import numpy as np

from realtime import Camera, Renderer, snapshot, window
from run import Apartment


def sightlines():
    import curtains

    for amount in (0, 0.25, 0.5, 0.875, 1):
        vertices, _ = curtains.geometry(amount)
        field = curtains.horizons(vertices)
        cloth = vertices[:, 6] >= 0
        assert not field[~cloth].any()
        assert np.isfinite(field).all()
        width = curtains.PLEATS * 24 + 1
        points = vertices[cloth, :2].reshape(2, -1, width, 2)
        limits = field[cloth].reshape(points.shape)
        for j in (0, 19, 40, 72):
            row = points[:, j].reshape(-1, 2)
            for idx in (0, 14, width - 1, width, width + 19, 2 * width - 1):
                dx, dy = (row[idx] - row).T
                expected = []
                for direction in (1, -1):
                    mask = direction * dy > 0
                    expected.append(
                        (dx[mask] / np.maximum(abs(dy[mask]), 0.0001)).max(initial=0)
                    )
                np.testing.assert_allclose(limits[:, j].reshape(-1, 2)[idx], expected)


def views(amounts):
    with Apartment(look_at_table=True) as e:
        e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1440, 900))
            out = ctx.simple_framebuffer(r.size)
            for label, a in amounts:
                e.curtains = a
                folder = Path("outputs/curtains") / label
                folder.mkdir(parents=True, exist_ok=True)
                for i, (eye, target, mm) in enumerate(
                    [
                        ((-0.15, -0.95, 1.43), (-3.15, -0.8, 1.46), 26),
                        ((-2.28, -1.61, 2.17), (-3.13, -1.93, 2.5), 42),
                        ((-2.2, -1.0, 1.55), (-3.13, -1.8, 1.72), 48),
                        (None, None, 6),
                    ]
                ):
                    cam = Camera() if eye else Camera(mm)
                    if eye:
                        cam.eye = np.array(eye)
                        cam.target = np.array(target)
                        cam.mm = mm
                    r.draw(cam, out)
                    snapshot(out, folder / f"{i}.png")
                    assert ctx.error == "GL_NO_ERROR"
        finally:
            ctx.release()
            glfw.terminate()


def sensors():
    from PIL import Image

    from vision import VisionApartment

    for robot in ("taku", "so101", "piper"):
        with VisionApartment(robot=robot) as v:
            obs, info = v.reset(
                seed=3, options={"mess": "busy", "layout": 18, "curtains": "random"}
            )
            assert 0 < info["curtains"] < 1
            first = info["curtains"]
            results = []
            for label, a in (
                ("open", 0),
                ("half", 0.5),
                ("closed", 1),
                ("reopened", 0),
            ):
                v.env.curtains = a
                sample = v.observation(None)
                assert v.observation_space.contains(sample)
                np.testing.assert_array_equal(obs["joints"], sample["joints"])
                if label != "reopened":
                    for name in v.sensors:
                        Image.fromarray(sample[name]).save(
                            Path("outputs/curtains") / label / f"{robot}-{name}.png"
                        )
                results.append(sample)
            for name in v.sensors:
                np.testing.assert_array_equal(results[0][name], results[-1][name])
                levels = [round(item[name].mean(), 2) for item in results]
                print(robot, name, levels, flush=True)
                assert levels[0] > levels[2]
            _, info = v.reset(seed=3, options={"layout": 18, "curtains": "random"})
            assert first == info["curtains"]
            assert v.ctx.error == "GL_NO_ERROR"


def movie():
    from grip_demo import encoder

    with Apartment(look_at_table=True) as e:
        e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1440, 900))
            out = ctx.simple_framebuffer(r.size)
            ff = encoder(out, "Curtains")
            try:
                for shot in range(2):
                    cam = Camera()
                    cam.eye = np.array(
                        [0.14, -1.09, 1.54] if shot else [-0.09, -0.95, 1.43]
                    )
                    cam.target = np.array(
                        [0.875, -0.242, 0.765] if shot else [-3.15, -0.8, 1.51]
                    )
                    cam.mm = 32 if shot else 25
                    for t in np.linspace(-0.15, 1.15, 72):
                        a = 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))
                        e.curtains = 1 - a if shot else a
                        r.draw(cam, out)
                        ff.stdin.write(out.read())
                        assert ctx.error == "GL_NO_ERROR"
            finally:
                ff.stdin.close()
                assert ff.wait() == 0
        finally:
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    import sys

    sightlines()
    views([("open", 0), ("half", 0.5), ("closed", 1)])
    if "--movie" in sys.argv:
        movie()
    sensors()

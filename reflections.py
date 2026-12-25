"""Bake two local HDR reflection probes from the actual apartment geometry."""

import glfw
import numpy as np

from realtime import LIVE, Apartment, Camera, Renderer, projection, window

SIZE = 256
# OpenGL cube faces in the order +X, -X, +Y, -Y, +Z, -Z.
FACES = [
    ((1, 0, 0), (0, -1, 0)),
    ((-1, 0, 0), (0, -1, 0)),
    ((0, 1, 0), (0, 0, 1)),
    ((0, -1, 0), (0, 0, -1)),
    ((0, 0, 1), (0, -1, 0)),
    ((0, 0, -1), (0, -1, 0)),
]
POINTS = [(0.85, -0.15, 1.23), (0.23, 2.28, 1.21)]


def bake(e, ctx):
    r = Renderer(ctx, e, (SIZE, SIZE), capture=True)
    # Keep cabinets in their closed poses. Omit robots and loose props.
    r.draws = [
        row
        for row in r.draws
        if not e.m.geom_bodyid[row[0]]
        or e.m.body(e.m.geom_bodyid[row[0]]).name.startswith(("door", "drawer", "blade_"))
    ]
    cam = Camera()
    # The strip reflections are evaluated against the live light switch.
    cam.task_lights = False
    yy, xx = np.mgrid[:SIZE, :SIZE]
    screen = np.stack(
        [(xx + 0.5) * 2 / SIZE - 1, (yy + 0.5) * 2 / SIZE - 1, np.ones_like(xx)],
        axis=-1,
    )
    result = []
    for day in (False, True):
        cam.daylight = day
        sky = np.load(LIVE / ("day.npy" if day else "sky.npy")).astype("f")
        for p in POINTS:
            cam.eye = np.array(p)
            for f, up in FACES:
                vp, rays = projection(
                    cam.eye,
                    np.cross(f, up),
                    np.array(up),
                    np.array(f),
                    1.0,
                    1.0,
                    0.025,
                    25.0,
                )
                r.draw(cam, None, probe=vp, reuse_shadows=len(result) % 12 != 0)
                rgb = (
                    np.frombuffer(r.frame.read(components=3, dtype="f2"), np.float16)
                    .reshape(SIZE, SIZE, 3)
                    .astype("f")
                )
                depth = np.frombuffer(
                    r.frame.read(attachment=1, components=4, dtype="f2"), np.float16
                ).reshape(SIZE, SIZE, 4)[..., 3]
                d = screen @ rays.T
                d /= np.linalg.norm(d, axis=-1, keepdims=True)
                x, y, z = d.transpose(2, 0, 1)
                u = (0.5 - np.arctan2(y, x) / (2 * np.pi)) * sky.shape[1]
                v = (0.5 + np.arcsin(z) / np.pi) * sky.shape[0]
                env = sky[
                    v.astype(int) % sky.shape[0], u.astype(int) % sky.shape[1], :3
                ]
                # The camera cutaway has no opening in the real room.
                outside = (
                    (depth == 0)
                    & (x < 0)
                    & (
                        np.abs(p[1] + y * (-3.32 - p[0]) / np.minimum(x, -1e-6) + 0.8)
                        < 1.15
                    )
                )
                rgb[depth == 0] = (0.24, 0.19, 0.15) if day else (0.11, 0.074, 0.056)
                rgb[outside] = env[outside] * (3.6 if day else 1.)
                result.append(np.clip(rgb, 0, 15).astype("f2"))
                assert ctx.error == "GL_NO_ERROR"
    data = np.array(result).reshape(2, 2, 6, SIZE, SIZE, 3)
    assert np.isfinite(data).all()
    np.save(LIVE / "reflections.npy", data)


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        e.reset(seed=3)
        w, ctx = window(False)
        try:
            bake(e, ctx)
        finally:
            glfw.terminate()

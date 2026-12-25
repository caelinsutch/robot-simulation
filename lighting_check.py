"""Check live light transfer using synchronized views of the same physical pose."""

from pathlib import Path

import numpy as np
from PIL import Image

from realtime import Playback
from vision import VisionApartment


def atlases(v):
    return [np.frombuffer(depth.read(), np.float32) for depth, _ in v.gpu.lamp.maps]


def pillow_samples(v):
    """Compare the illuminated GPU points to the deforming triangle surface."""
    renderer = v.gpu
    transfer = renderer.transfer
    start = 0
    for i, *_ in transfer.patches[1]:
        samples = transfer.samples[i]
        if i in renderer.fabrics:
            piece = renderer.fabrics[i][0]
            if not piece.enabled:
                continue
            if piece.name == "pillow3":
                attachments = transfer.points.color_attachments

                positions, power = [
                    np.frombuffer(attachments[k].read(), np.float32).reshape(-1, 4)[
                        start : start + samples.count, :3
                    ]
                    for k in (0, 2)
                ]
                expected = samples.evaluate(piece.vbo)[:, :3]
                np.testing.assert_allclose(positions, expected, atol=1e-5)
                assert np.isfinite(power).all() and power.max() > 0
                return positions
        start += samples.count
    raise AssertionError("No active pillow reflector")


def capture_modes(v):
    # Compare the same rasterized pixels, including subpixel edge
    # coverage, mipmaps and all shadow and bounce fields.
    baseline, no_transfer, repeat = {}, {}, {}

    def compare(name):
        w, h = v.frame.size
        for target, local, world in (
            (baseline, False, True),
            (no_transfer, True, False),
            (repeat, True, True),
        ):
            v.cam.local_bounce, v.cam.world_bounce = local, world
            v.gpu.resolve_view(v.cam, v.frame)
            target[name] = (
                np.frombuffer(v.frame.read(), np.uint8).reshape(h, w, 3)[::-1].copy()
            )

    obs = v.observation(None, compare=compare)
    for name in v.sensors:
        np.testing.assert_array_equal(repeat[name], obs[name])
    return obs, baseline, no_transfer


def check(robot):
    with VisionApartment(robot=robot, bench_pillow=True, flat=True) as v:
        play = Playback(v.unwrapped)
        play.reset(cloth=True)
        v.observation(None)
        start = pillow_samples(v)
        fixed, moving = atlases(v)
        assert np.all(np.isfinite(fixed)) and (fixed < 1).any()
        for _ in range(393 if robot == "taku" else 275):
            play.step()
        assert play.info["grasp"] and v.unwrapped.fabrics.pinch.piece is not None
        images = []
        for day in (True, False):
            v.cam.daylight = day
            obs, baseline, no_transfer = capture_modes(v)
            assert v.observation_space.contains(obs)
            lifted = pillow_samples(v)
            assert np.median(lifted[:, 2] - start[:, 2]) > 0.025
            for name in v.sensors:
                delta = obs[name].astype(float) - no_transfer[name]
                assert np.any(delta)
                gain = obs[name].astype(float) - baseline[name]
                print(
                    robot,
                    day,
                    name,
                    np.round(gain.mean((0, 1)), 3),
                    gain.max(),
                    "world change",
                    np.round(np.abs(delta).mean(), 3),
                    flush=True,
                )
                assert gain.max() > 0 and gain.min() >= 0
                images.append(obs[name])
        other, current = atlases(v)
        assert np.array_equal(other, fixed)
        assert np.count_nonzero(moving != current) > 10
        assert v.ctx.error == "GL_NO_ERROR"
        return np.vstack(images)


if __name__ == "__main__":
    Path("outputs").mkdir(exist_ok=True)
    result = np.hstack([check(robot) for robot in ("taku", "so101", "piper")])
    Image.fromarray(result).save("outputs/Light-Cameras.png")

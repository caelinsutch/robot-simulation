"""Opt-in visual observations. No learning or dataset collection is performed."""

import subprocess
from pathlib import Path

import glfw
import gymnasium as gym
import numpy as np
from PIL import Image

from expert import motion
from realtime import Camera, Renderer, window
from realtime import sensors as available
from run import Apartment


class VisionApartment(gym.ObservationWrapper):
    """Return synchronized uint8 RGB and robot joint state, without task truth."""

    def __init__(
        self, sensors=None, daylight=True, robot="taku", bench_pillow=False, flat=False
    ):
        mapping = available(robot)
        if sensors is None:
            sensors = tuple(mapping)[:2]
        self.sensors = tuple(sensors)
        if (
            not self.sensors
            or len(set(self.sensors)) != len(self.sensors)
            or not set(self.sensors) <= mapping.keys()
        ):
            raise ValueError(f"Choose distinct cameras from {tuple(mapping)}")
        super().__init__(
            Apartment(
                look_at_table=True, robot=robot, bench_pillow=bench_pillow, flat=flat
            )
        )
        m = self.env.m
        sizes = {
            tuple(m.cam_resolution[m.cam(mapping[name]).id]) for name in self.sensors
        }
        if len(sizes) != 1:
            raise ValueError("Onboard cameras must have the same image dimensions")
        w, h = map(int, sizes.pop())
        # Drop the free base and free object, retaining only robot joint encoders.
        self.q = slice(7 if robot in ("taku", "s1") else 0, m.jnt_qposadr[self.env.j])
        self.v = slice(6 if robot in ("taku", "s1") else 0, self.env.adr)
        n = self.q.stop - self.q.start + self.v.stop - self.v.start
        self.observation_space = gym.spaces.Dict(
            {
                **{
                    name: gym.spaces.Box(0, 255, (h, w, 3), np.uint8)
                    for name in self.sensors
                },
                "joints": gym.spaces.Box(-np.inf, np.inf, (n,), np.float32),
            }
        )
        self.cam = Camera(room=self.env)
        self.cam.daylight = daylight
        self.handle, self.ctx = window(False)
        self.gpu = Renderer(self.ctx, self.env, (2 * w, 2 * h))
        self.frame = self.ctx.simple_framebuffer((w, h))

    def observation(self, observation, *, compare=None):
        glfw.make_context_current(self.handle)
        d = self.env.d
        obs = {
            "joints": np.concatenate([d.qpos[self.q], d.qvel[self.v]]).astype(
                np.float32
            )
        }
        for j, name in enumerate(self.sensors):
            self.cam.sensor = name
            self.gpu.draw(self.cam, self.frame, reuse_shadows=j > 0)
            w, h = self.frame.size
            obs[name] = (
                np.frombuffer(self.frame.read(), np.uint8).reshape(h, w, 3)[::-1].copy()
            )
            if compare is not None:
                compare(name)
        return obs

    def close(self):
        if self.handle:
            glfw.make_context_current(self.handle)
            self.frame.release()
            self.gpu = None
            self.ctx.release()
            glfw.destroy_window(self.handle)
            self.handle = None
        super().close()


def preview():
    folder = Path("outputs")
    folder.mkdir(exist_ok=True)
    with VisionApartment() as env:
        obs, _ = env.reset(seed=3)
        assert env.observation_space.contains(obs)
        controls = motion(env.unwrapped)
        with subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1280x480",
                "-framerate",
                "25",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "15",
                "-movflags",
                "+faststart",
                str(folder / "Onboard.mp4"),
            ],
            stdin=subprocess.PIPE,
        ) as ff:
            for tick, (_, u) in enumerate(controls):
                if tick % 2 == 0:
                    pair = np.concatenate([obs["head"], obs["wrist"]], axis=1)
                    ff.stdin.write(pair.tobytes())
                    if tick in (0, 220, 354, 480):
                        Image.fromarray(pair).save(folder / f"eyes-{tick}.png")
                obs, _, done, timeout, info = env.step(env.unwrapped.normalize(u))
                assert env.observation_space.contains(obs)
                if done or timeout:
                    break
        assert not ff.returncode and info["success"]
        print(env.observation_space, tick + 1, info)


if __name__ == "__main__":
    preview()

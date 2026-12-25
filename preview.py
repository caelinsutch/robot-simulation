"""Rasterizer baseline including a pose and lens matched to the wide shot."""

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from expert import motion
from realtime import VIEWS
from run import Apartment


def main():
    Path("outputs").mkdir(exist_ok=True)
    e = Apartment()
    e.reset(seed=3)
    for camera in ("overview", "task"):
        Image.fromarray(e.render(camera)).save("outputs/" + camera + ".png")
    e.close()
    controls = motion(e)
    for _ in range(384):
        _, u = next(controls)
        e.step(e.normalize(u))
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    pos, target, mm = VIEWS[0]
    direction = np.subtract(target, pos)
    camera.distance = np.linalg.norm(direction)
    camera.lookat[:] = target
    camera.azimuth = np.degrees(np.arctan2(direction[1], direction[0]))
    camera.elevation = np.degrees(np.arcsin(direction[2] / camera.distance))
    e.m.vis.global_.fovy = np.degrees(2 * np.arctan(10.125 / mm))
    e.m.vis.global_.offwidth = 1920
    e.m.vis.global_.offheight = 1080
    e.renderer = mj.Renderer(e.m, height=1080, width=1920)
    Image.fromarray(e.render(camera)).save("outputs/before.png")
    e.close()


if __name__ == "__main__":
    main()

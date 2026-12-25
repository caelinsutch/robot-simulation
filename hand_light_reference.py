"""Compare packed directional visibility with 4096-ray references near each jaw."""

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene

from arms import FILES
from assemble import TAKU, load
from hand_light import NAMES, SIZE, directions, fingers
from robot_finish import LIVE


def verify(robot):
    m = load(FILES.get(robot, TAKU), detailed=False)
    with np.load(LIVE / f"{robot}_finger_light.npz") as data:
        field = data["field"].reshape(2, 2, SIZE, SIZE, SIZE, 3) / 255
        for i, mesh in enumerate(fingers(m, robot)):
            lo, span = data["bounds"][i]
            scene = EmbreeScene()
            obj = TriangleMesh(scene, mesh)
            dirs = directions(144)
            samples = mesh[np.linspace(0, len(mesh) - 1, len(dirs), dtype=int)].mean(1)
            ori = samples - 0.25 * dirs
            hit = scene.run(ori, dirs, output=1)["tfar"]
            valid = hit < 0.35
            dirs = dirs[valid]
            pos = ori[valid] + dirs * (
                hit[valid, None] - np.linspace(0.002, 0.025, len(dirs))[:, None]
            )
            st = (pos - lo) / span * SIZE - 0.5
            base = np.floor(st).astype(int)
            pred = np.zeros((len(st), 6))
            for offset in np.ndindex(2, 2, 2):
                delta = base + offset
                weight = (1 - abs(st - delta)).prod(1)
                x, y, z = delta.T
                vals = field[i, :, z, y, x, :].reshape(-1, 6)
                pred += weight[:, None] * vals
            a, b = np.split(pred, 2, axis=1)
            approx = 0.5 * ((a + b) * dirs**2 + (a - b) * dirs).sum(1)
            rays = directions(4096)
            weights = np.maximum(dirs @ rays.T, 0)
            dist = scene.run(
                np.repeat(pos.astype("f"), len(rays), axis=0),
                np.tile(rays, (len(pos), 1)),
                output=1,
            )["tfar"].reshape(len(pos), -1)
            t = np.clip(dist / 0.045, 0, 1)
            truth = ((1 - t * t * (3 - 2 * t)) * weights).sum(1) / weights.sum(1)
            error = abs(truth - approx)
            assert (
                len(error) >= 140
                and error.mean() < 0.035
                and np.quantile(error, 0.95) < 0.085
            )
            del obj
            print(
                robot,
                i,
                len(error),
                error.mean(),
                np.quantile(error, 0.95),
                error.max(),
                flush=True,
            )


if __name__ == "__main__":
    for robot in NAMES:
        verify(robot)

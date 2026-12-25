"""Cosine-weighted floor visibility for the mobile base and dining table."""

import mujoco as mj
import numpy as np
from PIL import Image

from robot_finish import LIVE, parts

SIZE = 384
HEIGHTS = (0, 0.075, 0.24)
PATH = LIVE / "floor_visibility.png"


def chassis():
    from assemble import load

    m = load(detailed=False)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    base = d.body("agv_base_link")
    tris = []
    for i, _ in parts(m):
        if not m.body(m.geom_bodyid[i]).name.startswith("agv_"):
            continue
        j = m.geom_dataid[i]
        a, b = m.mesh_vertadr[j], m.mesh_faceadr[j]
        v = m.mesh_vert[a : a + m.mesh_vertnum[j]]
        f = m.mesh_face[b : b + m.mesh_facenum[j]]
        p = v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
        tris.append(((p - base.xpos) @ base.xmat.reshape(3, 3))[f])
    return np.concatenate(tris).astype("f")


def trace(mesh, span, heights, samples=192):
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    scene = EmbreeScene()
    geometry = TriangleMesh(scene, mesh)
    k = np.arange(samples, dtype="f") + 0.5
    r = np.sqrt(k / samples)
    z = np.sqrt(1 - r * r)
    phase = k * 2.39996323
    t = (np.arange(SIZE, dtype="f") + 0.5) / SIZE - 0.5
    xy = np.stack(np.meshgrid(t * span[0], t * span[1]), axis=-1).reshape(-1, 2)
    # Decorrelate adjacent rays without changing the hemispherical density.
    rng = np.random.default_rng(819)
    for lift in heights:
        values = []
        for start in range(0, len(xy), 2048):
            points = xy[start : start + 2048]
            a = phase + rng.uniform(0, 2 * np.pi, (len(points), 1)).astype("f")
            dirs = np.stack(
                [np.cos(a) * r, np.sin(a) * r, np.broadcast_to(z, a.shape)], axis=-1
            )
            origins = np.column_stack(
                (points, np.full(len(points), 0.0002 - lift, "f"))
            )
            dist = scene.run(
                np.repeat(origins, samples, axis=0), dirs.reshape(-1, 3), output=1
            )["tfar"]
            values.append(
                (1 - np.minimum(dist / 1.45, 1) ** 2).reshape(-1, samples).mean(1)
            )
        field = np.concatenate(values).reshape(SIZE, SIZE)
        assert np.isfinite(field).all() and field.min() >= 0 and field.max() <= 1
        print(span, lift, field.max(), field.mean(), flush=True)
        yield field
    del geometry


if __name__ == "__main__":
    from timber import boards

    base = chassis()
    print(base.shape, base.min((0, 1)), base.max((0, 1)), flush=True)
    table = np.concatenate(list(boards()))[:, :3].astype("f").reshape(-1, 3, 3)
    table[:, :, 0] -= 0.91
    layers = [*trace(base, (1.8, 1.8), HEIGHTS), *trace(table, (2.4, 3.2), [0])]
    Image.fromarray(np.rint(np.dstack(layers) * 255).astype("uint8")).save(PATH)

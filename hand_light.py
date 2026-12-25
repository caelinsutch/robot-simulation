"""Near-field visibility around each moving finger, in its rigid link frame."""

import mujoco as mj
import numpy as np

from robot_finish import LIVE, load_surfaces

SIZE = 64
MARGIN = 0.044
NAMES = {
    "taku": ("right_gripper_front_link", "right_gripper_rear_link"),
    "so101": ("gripper", "moving_jaw_so101_v1"),
    "piper": ("link7", "link8"),
}


def fingers(m, robot):
    """Use the rendered geometry including the PiPER pad correction."""
    groups = {m.body(name).id: [] for name in NAMES[robot]}
    for i, (vertices, faces, _) in load_surfaces(m, robot):
        body = m.geom_bodyid[i]
        if body not in groups:
            continue
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, m.geom_quat[i])
        p = vertices[:, :3] @ rot.reshape(3, 3).T + m.geom_pos[i]
        groups[body].append(p[faces])
    return [np.concatenate(rows).astype("f") for rows in groups.values()]


def directions(count):
    i = np.arange(count, dtype="f") + 0.5
    z = 1.0 - 2.0 * i / count
    r = np.sqrt(1.0 - z * z)
    phi = i * 2.39996323
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def trace(mesh, origins, samples=192):
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    scene = EmbreeScene()
    obj = TriangleMesh(scene, mesh)
    rays = directions(samples)
    weights = np.maximum(np.c_[rays, -rays], 0.0)
    weights /= weights.sum(axis=0)
    result = []
    for row in range(0, len(origins), 1024):
        batch = origins[row : row + 1024]
        distance = scene.run(
            np.repeat(batch, samples, axis=0), np.tile(rays, (len(batch), 1)), output=1
        )["tfar"].reshape(-1, samples)
        # Exclude distant occluders already accounted for in room lighting.
        t = np.clip(distance / 0.045, 0, 1)
        result.append((1.0 - t * t * (3.0 - 2.0 * t)) @ weights)
    del obj
    return np.vstack(result)


def bake(robot):
    from arms import FILES
    from assemble import TAKU, load

    m = load(FILES.get(robot, TAKU), detailed=False)
    bounds = []
    atlas = []
    for mesh in fingers(m, robot):
        low = mesh.min(axis=(0, 1)) - MARGIN
        span = mesh.max(axis=(0, 1)) + MARGIN - low
        print(robot, len(mesh), low, span, flush=True)
        bounds.append([low, span])
        u = (np.arange(SIZE, dtype="f") + 0.5) / SIZE
        xyz = np.stack(np.meshgrid(u, u, u, indexing="ij")[::-1], axis=-1)
        origins = low + xyz.reshape(-1, 3) * span
        field = trace(mesh, origins).reshape(SIZE, SIZE, SIZE, 6)
        assert np.isfinite(field).all() and field.max() > 0.96
        atlas.extend(np.split(field, 2, axis=3))
    np.savez_compressed(
        LIVE / f"{robot}_finger_light.npz",
        bounds=bounds,
        field=np.rint(np.clip(np.concatenate(atlas), 0, 1) * 255).astype("u1"),
    )


class Volume:
    """Share the existing 3D sampler with the room's directional irradiance."""

    def __init__(self, ctx, surface, env):
        self.surface = surface
        names = NAMES.get(env.robot, ())
        if env.robot == "taku":
            names += tuple(name.replace("right_", "left_") for name in names)
        self.ids = [env.m.body(name).id for name in names]
        self.poses = np.zeros((4, 4, 4), "f")
        self.poses[:, 3, 3] = 1.0
        surface["jawCount"] = len(self.ids)
        self.texture = ctx.texture3d((SIZE, SIZE, 90 + 4 * SIZE), 3, dtype="f2")
        self.texture.repeat_x = self.texture.repeat_y = self.texture.repeat_z = False
        if not names:
            return
        with np.load(LIVE / f"{env.robot}_finger_light.npz") as data:
            bounds = data["bounds"]
            surface["fingerMin"].write(bounds[:, 0].astype("f").tobytes())
            surface["fingerSpan"].write(bounds[:, 1].astype("f").tobytes())
            field = data["field"]
            assert field.shape == (SIZE * 4, SIZE, SIZE, 3)
            self.texture.write(
                (field / 255.0).astype("f2").tobytes(),
                viewport=(0, 0, 90, SIZE, SIZE, SIZE * 4),
                alignment=1,
            )

    def daylight(self, field):
        self.texture.write(
            field.astype("f2").tobytes(), viewport=(0, 0, 0, 35, 30, 90), alignment=1
        )

    def read_daylight(self):
        raw = np.frombuffer(self.texture.read(alignment=1), "f2")
        return raw.reshape(-1, SIZE, SIZE, 3)[:90, :30, :35].reshape(6, 15, 30, 35, 3)

    def update(self, d):
        k = len(self.ids)
        self.poses[:k, :3, :3] = d.xmat[self.ids].reshape(-1, 3, 3).transpose(0, 2, 1)
        self.poses[:k, 3, :3] = d.xpos[self.ids]
        self.surface["jaws"].write(self.poses.tobytes())


if __name__ == "__main__":
    for robot in NAMES:
        bake(robot)

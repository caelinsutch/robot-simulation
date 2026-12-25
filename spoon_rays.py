"""Body-local triangle hierarchy for the teaspoon, packed for GLSL 4.10."""

import mujoco as mj
import numpy as np


def shell(model, geom, vertices, faces):
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, model.geom_quat[geom])
    transform = rot.reshape(3, 3).T
    xyz = vertices[:, :3] @ transform + model.geom_pos[geom]
    normals = vertices[:, 3:6] @ transform
    return np.column_stack((xyz, normals)).astype("f")[faces.reshape(-1, 3)]


def hierarchy(triangles):
    # Each node stores its box, the address after the subtree and its
    # triangle count. Depth-first packing lets rays skip whole branches.
    xyz = triangles[:, :, :3]
    low = xyz.min(1)
    high = xyz.max(1)
    center = (low + high) / 2
    data = np.zeros((10 * len(xyz), 4), "f")
    cursor = 0

    def node(ids):
        nonlocal cursor
        start = cursor
        cursor += 2
        data[start, :3] = low[ids].min(0) - 1e-7
        data[start + 1, :3] = high[ids].max(0) + 1e-7
        if len(ids) <= 6:
            data[start + 1, 3] = len(ids)
            block = data[cursor : cursor + 6 * len(ids), :3].reshape(-1, 6, 3)
            block[:, :3] = xyz[ids]
            block[:, 3:] = triangles[ids, :, 3:]
            cursor += len(ids) * 6
        else:
            axis = np.ptp(center[ids], axis=0).argmax()
            mid = len(ids) // 2
            order = ids[np.argpartition(center[ids, axis], mid)]
            node(order[:mid])
            node(order[mid:])
        data[start, 3] = cursor

    node(np.arange(len(triangles)))
    return np.pad(data[:cursor], ((0, -cursor % 512), (0, 0))).reshape(-1, 512, 4)


def texture(ctx, triangles):
    data = hierarchy(triangles)
    return ctx.texture((512, len(data)), 4, data, dtype="f4")

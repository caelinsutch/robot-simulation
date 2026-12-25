"""Bake a relaxed throw against the sofa seat before rendering."""

import bpy as b
import numpy as np

b.ops.wm.read_factory_settings(use_empty=True)
for p, size in [
    ((-2.69, -0.25, 0.275), (0.439, 1.3, 0.275)),
    ((-3.01, -0.25, 0.55), (0.14, 1.3, 0.54)),
]:
    b.ops.mesh.primitive_cube_add(location=p)
    o = b.context.object
    o.scale = size
    b.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bev = o.modifiers.new("Round", "BEVEL")
    bev.width = 0.065
    bev.segments = 4
    o.modifiers.new("Cushion", "COLLISION")
    o.collision.thickness_outer = 0.009
    o.collision.cloth_friction = 60
N = 67
b.ops.mesh.primitive_grid_add(
    x_subdivisions=N, y_subdivisions=N, size=1.0, location=(-2.49, -0.54, 0.89)
)
o = b.context.object
for v in o.data.vertices:
    x, y, _ = v.co
    v.co = (
        x * 1.01 - 0.09 * y,
        y * 1.12 + 0.13 * x,
        0.052 * np.sin(24 * y + 6 * x)
        + 0.025 * np.sin(26 * x - 12 * y)
        + 0.029 * np.sin(22 * x + 11 * y)
        - 0.24 * x,
    )
mod = o.modifiers.new("Wool", "CLOTH")
s = mod.settings
s.quality = 6
s.mass = 0.29
s.bending_stiffness = 0.45
s.air_damping = 2
c = mod.collision_settings
c.use_self_collision = True
c.self_distance_min = 0.009
c.distance_min = 0.009
c.collision_quality = 3
for i in range(1, 43):
    b.context.scene.frame_set(i)
    if i == 42:
        d = o.evaluated_get(b.context.evaluated_depsgraph_get())
        vs = np.array([o.matrix_world @ v.co for v in d.data.vertices])
        print(i, vs.min(0), vs.max(0), flush=True)
        np.savez(
            "assets/throw.npz",
            v=vs,
            f=np.array([p.vertices[:] for p in d.data.polygons]),
        )

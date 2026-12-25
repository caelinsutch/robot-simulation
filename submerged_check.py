"""Inspect optical interaction with steel during an actual guided scoop."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Camera, Playback, Renderer, snapshot, window


def intersections(ctx, model):
    """Compare live GLSL nearest hits and clipping against Embree."""
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    import spoon_rays
    from realtime import mesh_data
    from scoop_demo import rotation

    index = model.geom("teaspoon").id
    shell = spoon_rays.shell(model, index, *mesh_data(model, index))
    folder = Path(__file__).parent / "shaders"
    prog = ctx.program(
        vertex_shader=(folder / "quad.vert").read_text(),
        fragment_shader="""#version 410 core
        uniform mat4 teaspoonPose;
        uniform sampler2D cover,rays;
        out vec4 result;
        """
        + (folder / "spoon_rays.glsl").read_text()
        + """
        void main(){
            int x=int(gl_FragCoord.x);
            vec4 p=texelFetch(rays,ivec2(x,0),0);
            vec3 d=texelFetch(rays,ivec2(x,1),0).xyz;
            vec3 normal;
            float t=p.w;
            bool found=spoonHit(p.xyz,d,t,normal);
            result=found?vec4(normal,t):vec4(0.);
        }""",
    )
    rng = np.random.default_rng(34)
    count = 4096
    pose = np.eye(4, dtype="f")
    pose[:3, :3] = rotation(0.76, 0.35, -0.8)
    pose[:3, 3] = [0.81, 2.51, 0.95]
    scene = EmbreeScene()
    xyz = shell[:, :, :3] @ pose[:3, :3].T + pose[:3, 3]
    geometry = TriangleMesh(scene, xyz)
    ray = rng.normal(size=(count, 3))
    ray = (ray / np.linalg.norm(ray, axis=1)[:, None]).astype("f")
    targets = xyz[rng.integers(0, len(shell), count)].mean(1)
    targets[::4] += rng.normal(size=(count // 4, 3)) * 0.027
    start = (targets - ray * rng.uniform(0.018, 0.071, (count, 1))).astype("f")
    limit = rng.uniform(0.032, 0.113, count).astype("f")
    hit = scene.run(start, ray, output=1)["tfar"]
    world_hits = np.where((hit < limit) & (hit > 0.000003), hit, 0.0)
    # Preserve the small triangle edges by transforming rays into the
    # spoon frame. Compare also to a separately rounded world-space mesh.
    local_scene = EmbreeScene()
    local_mesh = TriangleMesh(local_scene, shell[:, :, :3].copy())
    origin = (start - pose[:3, 3]) @ pose[:3, :3]
    direction = ray @ pose[:3, :3]
    hit = local_scene.run(origin, direction, output=1)["tfar"]
    expected = np.where((hit < limit) & (hit > 0.000003), hit, 0.0)
    data = np.stack([np.column_stack([start, limit]), np.column_stack([ray, limit])])
    tex = ctx.texture((count, 2), 4, data, dtype="f4")
    tree = spoon_rays.texture(ctx, shell)
    tree.use(0)
    tex.use(1)
    prog["cover"] = 0
    prog["rays"] = 1
    prog["teaspoonPose"].write(pose.T.tobytes())
    out = ctx.simple_framebuffer((count, 1), components=4, dtype="f4")
    out.use()
    ctx.vertex_array(prog, []).render(vertices=3)
    result = np.frombuffer(out.read(components=4, dtype="f4"), "f").reshape(-1, 4)
    error = abs(result[:, 3] - expected)
    print(
        "hits",
        np.count_nonzero(expected),
        "max error (um)",
        error.max() * 1e6,
        "above 10 um",
        sum(error > 0.00001),
        flush=True,
    )
    assert ctx.error == "GL_NO_ERROR" and np.isfinite(result).all()
    np.testing.assert_array_equal(result[:, 3] > 0, expected > 0)
    np.testing.assert_array_equal(world_hits > 0, expected > 0)
    j = np.argmax(abs(world_hits - result[:, 3]))
    print(
        "World mesh, local mesh, GPU (mm)",
        1000 * world_hits[j],
        1000 * expected[j],
        1000 * result[j, 3],
        "incidence",
        abs(ray[j] @ result[j, :3]),
        flush=True,
    )
    assert error.max() < 0.000025
    np.testing.assert_allclose(
        np.linalg.norm(result[expected > 0, :3], axis=1), 1, atol=1e-5
    )
    assert np.all((ray * result[:, :3]).sum(1) <= 1e-6)
    del geometry, local_mesh


def views(label, movie=False):
    folder = Path("outputs/submerged")
    folder.mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True) as e:
        p = Playback(e)
        p.on_key(None, glfw.KEY_S, 0, glfw.PRESS, 0)
        _, ctx = window(False)
        ff = None
        try:
            intersections(ctx, e.m)
            r = Renderer(ctx, e, (1280, 900))
            out = ctx.simple_framebuffer(r.size)
            c = Camera()
            c.target = e.d.body("cup").xpos.copy() + [0, 0, 0.026]
            c.eye = c.target + [0.047, -0.135, 0.237]
            c.mm = 54
            if movie:
                from grip_demo import encoder

                ff = encoder(out, "Under-the-surface")
            for k in range(135):
                p.step()
                if movie and k >= 60:
                    r.draw(c, out)
                    assert ctx.error == "GL_NO_ERROR"
                    ff.stdin.write(out.read())
                if k not in (76, 90, 105, 120):
                    continue
                cup = e.tea.cups[0]
                print(k, cup.displaced * 1e6, flush=True)
                original = cup.water[:, 7].copy()
                for name, amount in [("tea", 0), ("light", 0.7), ("water", 1)]:
                    cup.water[:, 7] = -amount
                    r.draw(c, out)
                    snapshot(out, folder / f"{label}-{name}-{k}.png")
                    assert ctx.error == "GL_NO_ERROR"
                cup.water[:, 7] = original
        finally:
            ctx.release()
            glfw.terminate()
            if ff:
                ff.stdin.close()
                assert ff.wait() == 0


def sensors():
    """Compare only the optical path, keeping the physical spoon present."""
    from PIL import Image

    from arms import MODELS
    from realtime import sensors as camera_names
    from scoop_demo import guide
    from vision import VisionApartment

    folder = Path("outputs/submerged")
    folder.mkdir(exist_ok=True, parents=True)
    for robot in MODELS:
        with VisionApartment(robot=robot) as env:
            e = env.unwrapped
            p = Playback(e)
            p.on_key(None, glfw.KEY_S, 0, glfw.PRESS, 0)
            # Put the handle across the view. In the standard demo it
            # hides the submerged bowl from Taku's head at this instant.
            cam = camera_names(robot)[env.sensors[0]]
            delta = e.d.cam(cam).xpos - e.d.body("cup").xpos
            angle = np.arctan2(delta[1], delta[0]) + np.pi / 2
            yaw = np.arctan2(np.sin(angle), np.cos(angle))
            if yaw > 0:
                yaw -= np.pi
            p.guided_spoon = guide(e, yaw=yaw)
            print(robot, "yaw", yaw, flush=True)
            for _ in range(91):
                p.step()
            cup = e.tea.cups[0]
            assert cup.displaced > 1e-7
            tree = env.gpu.spoon_tree
            empty = env.ctx.texture((1, 1), 4, np.zeros(4, "f"), dtype="f4")
            for label, clear in [("tea", 0), ("water", 1)]:
                cup.water[:, 7] = -clear
                full = env.observation(None)
                try:
                    env.gpu.spoon_tree = empty
                    off = env.observation(None)
                finally:
                    env.gpu.spoon_tree = tree
                replay = env.observation(None)
                for name in full:
                    np.testing.assert_array_equal(full[name], replay[name])
                assert env.observation_space.contains(full)
                name = env.sensors[0]
                diff = abs(full[name].astype(int) - off[name]).max(axis=2)
                changed = (diff > 2).sum()
                print(robot, name, label, changed, "pixels", flush=True)
                Image.fromarray(full[name]).save(folder / f"{robot}-{label}.png")
                assert changed > 0
                assert env.ctx.error == "GL_NO_ERROR"
            empty.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    views(args.label, args.movie)
    if args.cameras:
        sensors()

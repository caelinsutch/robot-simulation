"""Press the succulent with a force-guided cube and measure rebound."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from planters import LEAVES
from realtime import Apartment, Camera, Renderer, snapshot, window


def profiles(e):
    m, d = e.m, e.d
    e.reset(seed=3)
    for mesh, part, num, base, top in [
        ("interior_25", "urn", 9, 0.0, 0.744),
        ("interior_27", "herb", 3, 0.94, 1.182),
        ("interior_29", "lounge_pot", 3, 0.0, 0.296),
        ("interior_34", "succulent_pot", 1, 0.74, 0.844),
    ]:
        visible = np.flatnonzero(m.geom_dataid == m.mesh(mesh).id)[0]
        ids = [m.geom(part + str(i) if num > 1 else part).id for i in range(num)]
        center = d.geom(ids[0]).xpos
        errors = []
        for angle in (np.arange(8) + 0.37) * np.pi / 4:
            direction = np.array([np.cos(angle), np.sin(angle), 0.0])
            origin = center - direction * 0.45
            for origin[2] in np.linspace(
                base + (0.020 if part == "urn" else 0.004), top, 48
            ):
                surface = mj.mj_rayMesh(m, d, visible, origin, direction)
                hits = [mj.mj_rayMesh(m, d, i, origin, direction) for i in ids]
                assert surface > 0 and max(hits) > 0, (part, origin, hits, surface)
                errors.append(abs(surface - min(t for t in hits if t > 0)))
        assert np.mean(errors) < 0.002 and max(errors) < 0.010
        print(
            part,
            "mean and max error (mm)",
            np.round([np.mean(errors) * 1e3, max(errors) * 1e3], 2),
            flush=True,
        )


def drag(e):
    from realtime import Playback

    p = Playback(e, "busy", 18)
    p.pads = {}
    xyz = e.d.body("succulent").xpos.copy()
    p.camera.eye = xyz + [-0.048, -0.292, 0.168]
    p.camera.target = xyz + [0, 0, 0.082]
    p.camera.mm = 37
    for y in range(130, 350, 8):
        p.select((640, y), (1280, 720))
        if p.grab and e.m.body(p.grab[0]).name.startswith("blade"):
            break
        p.grab = None
    assert p.grab
    bid, _, start, _ = p.grab
    addr = e.m.jnt_qposadr[e.m.body_jntadr[bid]]
    p.cursor = (start[0] + 235, start[1] + 50)
    for _ in range(8):
        p.step()
    bent = np.linalg.norm(e.d.qpos[addr : addr + 2])
    p.grab = None
    for _ in range(9):
        p.step()
    final = np.linalg.norm(e.d.qpos[addr : addr + 2])
    print(e.robot, "drag degrees", np.degrees([bent, final]), flush=True)
    assert bent > 0.035 and final < 0.02 and not e.d.warning.number.any()


def probe(e, record=None):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    m, d = e.m, e.d
    pot = d.body("succulent")
    assert np.isclose(m.body_subtreemass[pot.id], 0.51)
    bends = np.array(
        [
            m.joint(f"bend{i}_{j}").qposadr[0]
            for i in range(1, LEAVES + 1)
            for j in range(2)
        ]
    )
    ids = np.array([m.geom(f"rosette{i}").id for i in range(1, LEAVES + 1)])
    cube = d.joint("object_pose")
    c = d.body("cube")
    start = pot.xpos.copy()
    cube.qpos[:] = [*(start + [-0.114, 0.008, 0.133]), 1, 0, 0, 0]
    cube.qvel[:] = 0
    mj.mj_forward(m, d)
    hit = set()
    peak = 0.0
    rate = 25
    for frame in range(55):
        for k in range(round(1 / (rate * m.opt.timestep))):
            t = frame / rate + k * m.opt.timestep
            u = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - 0.17) / 0.88, 0, 1))
            target = start + [
                -0.114 + 0.213 * u,
                0.008,
                0.133 + 0.055 * np.clip((u - 0.58) * 4, 0, 1),
            ]
            c.xfrc_applied[:3] = np.clip(
                126 * (target - c.xpos) - 5 * cube.qvel[:3] + [0, 0, 0.065 * 9.81],
                -4,
                4,
            )
            c.xfrc_applied[3:] = (
                -0.038 * cube.qpos[4:] * np.sign(cube.qpos[3]) - 0.0015 * cube.qvel[3:]
            )
            mj.mj_step(m, d)
            if t < 0.12:
                rest = d.qpos[bends].copy()
            else:
                peak = max(peak, np.abs(d.qpos[bends] - rest).max())
            for pair in d.contact.geom:
                if m.geom("block").id in pair:
                    hit.update(g for g in pair if g in ids)
        if record:
            record(frame, start)
    residual = abs(d.qpos[bends] - rest).max()
    print(
        e.robot,
        len(hit),
        "leaves hit, peak and residual degrees",
        np.degrees([peak, residual]),
        "pot displacement mm",
        (pot.xpos - start) * 1000,
        flush=True,
    )
    assert len(hit) >= 2 and 0.08 < peak < 0.7 and residual < 0.01
    assert np.linalg.norm(pot.xpos - start) < 0.01 and not d.warning.number.any()


def movie(e):
    from grip_demo import encoder

    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        ff = encoder(out, "Rosette")

        def record(i, start):
            cam.target = start + [0.0, 0.0, 0.082]
            cam.eye = start + [-0.048, -0.292, 0.168]
            cam.mm = 37
            r.draw(cam, out)
            if i in (0, 12, 17, 24, 45):
                snapshot(out, Path(f"outputs/plants/press-{i}.png"))
            ff.stdin.write(out.read())
            assert ctx.error == "GL_NO_ERROR"

        probe(e, record)
    finally:
        ctx.release()
        glfw.terminate()
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--movie", action="store_true")
    args = p.parse_args()
    Path("outputs/plants").mkdir(parents=True, exist_ok=True)
    if args.check:
        for robot in ("taku", "so101", "piper"):
            with Apartment(look_at_table=True, robot=robot) as env:
                profiles(env)
                drag(env)
    if args.movie or not args.check:
        with Apartment(look_at_table=True) as env:
            movie(env) if args.movie else probe(env)

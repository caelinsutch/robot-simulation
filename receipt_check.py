"""Check paper placement, folding and viewer pickup."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

import receipt
from realtime import Apartment, Playback, Renderer, snapshot, window

folder = Path("outputs/receipts")


def views(e):
    folder.mkdir(exist_ok=True, parents=True)
    play = Playback(e, "busy", 18, household=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = play.camera
        for seed in [18, 7]:
            play.layout = seed
            play.reset(household=True)
            for _ in range(14):
                play.step()
            cam = play.camera
            cam.sensor = None
            pos = e.d.body("receipt").xpos.copy()
            for tag, eye, target, mm in [
                ("close", pos + [-0.066, -0.144, 0.318], pos, 41),
                ("wide", (0.925, -1.38, 1.49), (0.895, -0.314, 0.741), 37),
            ]:
                cam.eye = np.array(eye)
                cam.target = np.array(target)
                cam.mm = mm
                r.draw(cam, out)
                snapshot(out, folder / f"{tag}-{seed}.png")
            cam.sensor = "head"
            head = ctx.simple_framebuffer((640, 480))
            r.draw(cam, head)
            snapshot(head, folder / f"head-{seed}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def check(e):
    from lived_in import arrange

    play = Playback(e, "busy", 18, household=True)
    d, m = e.d, e.m
    bodies = [m.body(n).id for n in receipt.NAMES]
    count = 0
    for seed in range(120):
        mj.mj_resetDataKeyframe(m, d, m.key("home").id)
        level = "busy" if seed % 2 else "slight"
        arrange(e, level, seed)
        mj.mj_forward(m, d)
        if d.xpos[bodies[4], 0] > 0:
            count += 1
        for c in d.contact:
            if set(bodies).intersection(m.geom_bodyid[c.geom]):
                assert c.dist > -0.00001, (seed, c.dist)
    print(e.robot, count, "on books, rest in drawer", flush=True)
    play.reset(household=True)
    for _ in range(15):
        mj.mj_step(m, d, nstep=e.skip)
    mj.mj_forward(m, d)
    assert max(d.xpos[bodies, 2]) - min(d.xpos[bodies, 2]) > 0.001
    print("settled", d.xpos[bodies, 2], flush=True)
    return play


def lift(play, film=False):
    from realtime import lens

    e = play.env
    m, d = e.m, e.d
    ids = [m.body(n).id for n in receipt.NAMES]
    cam = play.camera
    cam.sensor = None
    anchor = d.xpos[ids[4]].copy()
    cam.eye = anchor + [-0.16, -0.47, 0.31]
    cam.target = anchor + [0, 0, 0.077]
    cam.mm = 43
    vp, _ = lens(cam.eye, cam.target, 10.125 / cam.mm, 16 / 9)
    xy = vp @ np.r_[d.xpos[ids[0]], 1]
    cursor = np.array([800, 450]) + xy[:2] / xy[3] * [800, -450]
    play.select(cursor, (1600, 900))
    assert play.grab and play.grab[0] == ids[0], play.grab
    if film:
        from grip_demo import encoder

        _, ctx = window(False)
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        ff = encoder(out, "Receipt")
    peak = 0
    try:
        for j in range(106):
            if j == 55:
                play.grab = None
            play.cursor = cursor + np.array([80, -530]) * min(j / 28, 1.0)
            if film:
                play.step()
            else:
                d.xfrc_applied[:] = 0
                if play.grab:
                    bid, anchor0, start, scale = play.grab
                    receipt.pull(
                        m, d, bid, anchor0 + scale @ ((play.cursor - start) * [1, -1])
                    )
                d.qfrc_applied[:] = 0
                e.receipt_air.apply(m, d)
                mj.mj_step(m, d, nstep=e.skip)
                mj.mj_forward(m, d)
            if j < 55:
                peak = max(peak, np.ptp(d.xpos[ids, 2]))
            if j in [0, 28, 54, 70, 105]:
                print(j, d.xpos[ids, 2].round(4), flush=True)
            if film and j % 2 == 0:
                r.draw(cam, out)
                ff.stdin.write(out.read())
                if j in [0, 28, 54, 70, 104]:
                    snapshot(out, folder / f"lift-{j}.png")
        print("range", peak, "final", d.xpos[ids[4]], d.warning.number, flush=True)
        assert peak > 0.08 and not d.warning.number.any()
        assert d.xpos[ids, 2].max() < 0.817
    finally:
        if film:
            ff.stdin.close()
            assert ff.wait() == 0
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    import sys

    folder.mkdir(exist_ok=True, parents=True)
    with Apartment(
        look_at_table=True,
        robot=sys.argv[1]
        if len(sys.argv) > 1 and not sys.argv[1].startswith("-")
        else "taku",
    ) as e:
        if "--check" in sys.argv or "--movie" in sys.argv:
            lift(check(e), "--movie" in sys.argv)
        else:
            views(e)

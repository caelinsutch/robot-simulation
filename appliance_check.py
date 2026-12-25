"""Check both hinges, the ice drawer and loose stock through the viewer controls."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from appliances import CANS, JARS, JOINTS
from grip_demo import encoder
from realtime import Apartment, Camera, Playback, Renderer, lens, snapshot, window


def check_selection(play, point, name):
    # Project a known handle or can centre into the actual viewer ray picker.
    c = play.camera
    matrix, _ = lens(c.eye, c.target, 10.125 / c.mm, 16 / 9)
    q = matrix @ np.r_[point, 1.0]
    xy = q[:2] / q[3] * [640, -360] + [640, 360]
    play.pads = {}
    play.select(xy, (1280, 720))
    assert play.grab and play.env.m.body(play.grab[0]).name == name, (
        name,
        xy,
        play.grab,
    )
    play.grab = None


def test(env, film=False):
    p = Playback(env, "busy", 18)
    d = env.d
    print(env.robot, env.m.nq, env.m.nv, flush=True)
    if film:
        _, ctx = window(False)
        r = Renderer(ctx, env, (1920, 1080))
        out = ctx.simple_framebuffer((1280, 720))
        ff = encoder(out, "Refrigerator")
    supports = [
        round(d.body(f"pottery{i}").xpos[2] - h / 2, 2)
        for i, (_, _, _, h, _) in enumerate(JARS)
    ]
    assert supports.count(0.94) == 1 and supports.count(1.8) == 7
    carried = {}
    peak = 0.0
    try:
        p.on_key(None, glfw.KEY_F, 0, glfw.PRESS, 0)
        check_selection(p, (-2.211, 2.061, 1.195), "doorChillR")
        check_selection(p, (-2.266, 2.062, 0.565), "drawerIce")
        for k in range(242):
            if k in (16, 152):
                p.on_key(None, glfw.KEY_F, 0, glfw.PRESS, glfw.MOD_SHIFT)
            p.step()
            assert not d.warning.number.any()
            if k == 14:
                for i, n in ((2, "doorChillL"), (4, "doorChillR")):
                    carried[n] = (i, d.body(f"seltzer{i}").xpos.copy() - d.body(n).xpos)
            if k >= 15:
                for name, (i, ref) in carried.items():
                    panel = d.body(name)
                    local = panel.xmat.reshape(3, 3).T @ (
                        d.body(f"seltzer{i}").xpos - panel.xpos
                    )
                    peak = max(peak, np.linalg.norm(local - ref))
            if k in (14, 104, 241):
                print(
                    k,
                    [round(d.joint(n).qpos[0], 4) for n in JOINTS],
                    round(peak, 4),
                    flush=True,
                )
                for i, (_, _, _, h, _) in enumerate(JARS):
                    assert (
                        abs(d.body(f"pottery{i}").xpos[2] - supports[i] - h / 2) < 0.002
                    )
                for i, pos in enumerate(CANS):
                    if i not in (2, 4):
                        assert abs(d.body(f"seltzer{i}").xpos[2] - pos[2]) < 0.003
                if k == 104:
                    check_selection(p, d.body("seltzer1").xpos, "seltzer1")
                    assert (
                        min(d.joint(n).qpos[0] for n in JOINTS if n.startswith("door"))
                        > 1.40
                    )
                    assert d.joint("drawerIce").qpos[0] > 0.414
            if film and k % 2 == 0:
                r.draw(p.camera, out)
                ff.stdin.write(out.read())
                if k in (14, 104):
                    snapshot(out, f"outputs/Fridge-{k}.png")
                if k == 104:
                    for label, eye, target, mm in (
                        ("Canisters", (0.52, 1.826, 2.138), (1.23, 2.73, 1.9), 40),
                        ("Cans", (-2.135, 1.651, 1.45), (-2.435, 2.48, 1.211), 47),
                        ("Cooktop", (2.25, 1.78, 1.54), (2.23, 2.54, 0.95), 28),
                    ):
                        camera = Camera()
                        camera.eye = np.array(eye)
                        camera.target = np.array(target)
                        camera.mm = mm
                        r.draw(camera, out, reuse_shadows=True)
                        snapshot(out, f"outputs/{label}.png")
                assert ctx.error == "GL_NO_ERROR"
        assert max(abs(d.joint(n).qpos[0]) for n in JOINTS) < 0.002
        assert peak < 0.07
        p.reset()
        assert not any(d.joint(n).qpos[0] for n in JOINTS)
    finally:
        if film:
            ff.stdin.close()
            status = ff.wait()
            ctx.release()
            glfw.terminate()
            assert status == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--robot", default="taku")
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    with Apartment(look_at_table=True, robot=args.robot) as e:
        test(e, args.movie)

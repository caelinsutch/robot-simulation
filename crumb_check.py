"""Exercise the live fragment solver under controlled disturbances."""

import argparse

import numpy as np

from run import Apartment


def start(e):
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
    a = e.normalize(e.d.ctrl)
    for _ in range(20):
        e.step(a)
    return a, e.fragments.state


def slide(e, draw=None):
    a, s = start(e)
    old = s.copy()
    cup = e.d.body("cup")
    pos = cup.xpos.copy()
    direction = old[:25, :2].mean(0) - pos[:2]
    direction /= np.linalg.norm(direction)
    for i in range(120):
        # A controlled external push through the centre of mass.
        if 10 <= i < 69:
            target = pos[:2] + direction * (i - 9) * 0.003
            cup.xfrc_applied[:2] = np.clip(
                680 * (target - cup.xpos[:2]) - 16 * e.d.joint("free_cup").qvel[:2],
                -8,
                8,
            )
        else:
            cup.xfrc_applied[:] = 0
        e.step(a)
        if draw and i % 2 == 0:
            draw(i)
    delta = np.linalg.norm(s[:25, :2] - old[:25, :2], axis=1)
    print(
        "cup",
        cup.xpos - pos,
        "moved",
        (delta > 0.002).sum(),
        "max",
        delta.max(),
        "kitchen",
        abs(s[25:] - old[25:]).max(),
        "max speed",
        abs(s[:, 3:6]).max(),
        flush=True,
    )
    assert np.count_nonzero(delta > 0.002) >= 10 and delta.max() > 0.03
    np.testing.assert_allclose(s[25:, :3], old[25:, :3], atol=0.0001)
    assert abs(s[:, 3:6]).max() < 0.001 and np.isfinite(s).all()
    assert not e.d.warning.number.any()
    return s.copy()


def tests(e):
    np.testing.assert_array_equal(slide(e), slide(e))
    a, s = start(e)
    old = s.copy()
    xy = old[:25, :2].mean(0)
    e.tea.deposit(np.r_[xy, 0.74], 0.000048)
    for _ in range(30):
        e.step(a)
    delta = np.linalg.norm(s[:25, :2] - old[:25, :2], axis=1)
    print("tea", np.count_nonzero(s[:, 8] > 0.5), delta.max())
    assert np.count_nonzero(s[:, 8] > 0.5) > 10 and delta.max() > 0.001
    assert (s[25:, 8] == 0).all()
    np.testing.assert_allclose(e.crumbs.reshape(-1, 30, 8)[:, 0, 7], s[:, 8])
    a, s = start(e)
    s[0, :3] = (0.541, -0.48, 0.74)
    s[0, 3] = -0.23
    for _ in range(5):
        e.step(a)
    assert 0 < s[0, 2] < 0.74
    for _ in range(30):
        e.step(a)
    assert s[0, 2] == 0 and s[0, 0] < 0.54 and not s[0, 3:6].any()
    # Prescribe a flat moving patch at contact height and repeat above it.
    for clearance in (0, 0.02):
        a, s = start(e)
        old = s.copy()
        cloth = e.fabrics.items["napkin"]
        cloth.p[:, :2] += xy - cloth.p[:, :2].mean(0)
        cloth.p[:, 2] = 0.74 + cloth.skin + clearance
        e.fragments.poses(e.d)
        for _ in range(12):
            cloth.p[:, 0] += 0.003
            e.fragments.step(e)
        dx = np.mean(s[:25, 0] - old[:25, 0])
        print("wipe", clearance, dx)
        assert dx > 0.015 if not clearance else abs(dx) < 0.0001
    # Sweep the kitchen cluster using a prescribed plate path, then repeat
    # with the foot clear of the worktop.
    import mujoco as mj

    for lift in (0, 0.02):
        _, s = start(e)
        plate = e.d.joint("free_plate0").qpos
        plate[2] += lift
        old = s.copy()
        direction = s[25:, :2].mean(0) - plate[:2]
        for _ in range(60):
            plate[:2] += direction / 60
            mj.mj_forward(e.m, e.d)
            e.fragments.step(e)
        moved = np.linalg.norm(s[25:, :2] - old[25:, :2], axis=1) > 0.002
        print("plate", lift, moved.sum())
        assert moved.sum() > 10 if lift == 0 else not moved.any()
    for lift in (0, 0.02):
        _, s = start(e)
        q = e.d.joint("free_teaspoon").qpos
        x, y = s[:25, :2].mean(0)
        q[:] = x + 0.046, y - 0.08, 0.740 + lift, 1, 0, 0, 0
        mj.mj_forward(e.m, e.d)
        e.fragments.poses(e.d)
        old = s.copy()
        for _ in range(55):
            q[1] += 0.003
            mj.mj_forward(e.m, e.d)
            e.fragments.step(e)
        moved = np.linalg.norm(s[:25, :2] - old[:25, :2], axis=1) > 0.002
        print("teaspoon", lift, moved.sum(), flush=True)
        assert moved.any() if not lift else not moved.any()
    e.reset(seed=3)
    assert e.fragments is None and not e.crumbs.size


def film(e):
    from pathlib import Path

    import glfw

    from grip_demo import encoder
    from realtime import Camera, Renderer, snapshot, window

    folder = Path("outputs/crumbs")
    folder.mkdir(parents=True, exist_ok=True)
    _, ctx = window(False)
    try:
        start(e)
        r = Renderer(ctx, e, (1600, 1000))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([1.005, -0.851, 1.181])
        cam.target = np.array([0.783, -0.54, 0.774])
        cam.mm = 52
        ff = encoder(out, "Crumb-sweep")

        def draw(i):
            r.draw(cam, out)
            if i in (0, 44, 118, 198):
                snapshot(out, folder / f"slide-{i}.png")
            assert ctx.error == "GL_NO_ERROR"
            ff.stdin.write(out.read())

        try:
            slide(e, draw)
            # Lift away with gravity compensation so the cleared path is visible.
            cup = e.d.body("cup")
            pos = cup.xipos.copy()
            a = e.normalize(e.d.ctrl)
            for i in range(80):
                target = pos + np.array([0, 0, 0.25]) * np.clip(i / 38, 0, 1)
                target[0] -= 0.21 * np.clip((i - 24) / 36, 0, 1)
                vel = e.d.joint("free_cup").qvel
                cup.xfrc_applied[:3] = 145 * (target - cup.xipos) - 18 * vel[:3]
                cup.xfrc_applied[2] += 9.81 * e.m.body("cup").mass[0]
                e.step(a)
                if i % 2 == 0:
                    draw(i + 120)
            cup.xfrc_applied[:] = 0
            assert cup.xpos[2] > 1.0 and not e.d.warning.number.any()
        finally:
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("ffmpeg failed")
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    with Apartment(look_at_table=True) as e:
        if args.movie:
            film(e)
        else:
            tests(e)

"""Dynamic hardcover spills, absorption, drying and runoff to a lower volume."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from book_film import BASE
from faucet_check import verify
from realtime import Apartment, Playback, Renderer, snapshot, window


def drop(t, b, xy, amount, clear=False):
    if clear:
        t.tap.emitted += amount
    else:
        t.cups[0].volume -= amount
    t.emit(
        b.center + b.rot @ np.r_[xy, BASE + 0.012],
        np.array([0.0, 0.0, -1.0]),
        amount,
        ("test", "rinse") if clear else "cup",
    )


def rings(e):
    import lived_in
    from book_film import BASE, X, Y
    from paper_wet import PaperWater
    from receipt import COUNT, PITCH, WIDTH

    e.reset(seed=1)
    t = e.tea
    counts = np.zeros(2, int)
    for seed in range(60):
        level = "busy" if seed % 2 else "slight"
        lived_in.arrange(e, level, seed)
        if not e.receipt_visible:
            continue
        mj.mj_forward(e.m, e.d)
        for b in t.boards:
            b.mark.fill(0)
            b.pose(e.d)
        w = PaperWater(e.d)
        w.history(level, seed, t.boards)
        marked = [b for b in t.boards if b.mark.any()]
        assert len(marked) == int(w.peak.any())
        if marked:
            board = marked[0]
            counts[board.index] += 1
            assert board.side == 1 and not board.active
            mask = board.mark > 0
            xyz = (
                np.column_stack((X[mask], Y[mask], np.full(mask.sum(), BASE)))
                @ board.rot.T
                + board.center
            )
            root = e.d.body("receipt")
            uv = (xyz - root.xpos) @ root.xmat.reshape(3, 3)
            assert (
                (abs(uv[:, 0]) >= WIDTH / 2) | (abs(uv[:, 1]) >= PITCH * COUNT / 2)
            ).all()
    assert counts.sum() > 4
    print("matching tea marks by book", counts)


def stack(e):
    e.reset(seed=1)
    d, t = e.d, e.tea
    lower, back, upper, reverse = t.boards
    for k, q in enumerate([[1.0, -0.45, 0.755], [0.918, -0.45, 0.844]]):
        j = d.joint(f"free_book{k}").qpos
        j[:3] = q
        j[3:] = [1, 0, 0, 0]
    mj.mj_forward(e.m, d)
    for b in t.boards:
        b.pose(d)
    for clear in (False, True):
        drop(t, upper, [0.049, 0.008], 0.65e-6, clear)
    t.step(d, evaporation=False)
    verify(e)
    np.testing.assert_allclose(upper.volume, [0.65e-6] * 2)
    assert not lower.active and not t.pools
    # Hold upper at 31 degrees about world Y, clear of lower volume.
    angle = 0.54
    d.joint("free_book1").qpos[3:] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
    mj.mj_forward(e.m, d)
    for _ in range(56):
        t.step(d, evaporation=False)
        verify(e)
        for b in t.boards:
            assert b.depth.min() >= 0
    print("stack mL", lower.volume * 1e6, upper.volume * 1e6, flush=True)
    assert lower.volume.sum() > 0.55e-6 and not back.active and not reverse.active
    assert not t.pools and not t.clear_pools
    np.testing.assert_allclose(lower.volume[0], lower.volume[1])
    # Turn the board face down. Verify the outside of the back is wettable.
    d.joint("free_book1").qpos[3:] = [0, 1, 0, 0]
    mj.mj_forward(e.m, d)
    reverse.pose(d)
    drop(t, reverse, [0.0, 0.0], 0.5e-6, True)
    t.step(d, evaporation=False)
    verify(e)
    assert reverse.active and not reverse.mark.any()
    np.testing.assert_allclose(reverse.volume, [0.0, 0.5e-6])
    print("peak mm", [b.depth.sum(axis=0).max() * 1000 for b in t.boards])
    assert max(b.depth.sum(axis=0).max() for b in t.boards) < 0.002
    t.dry(86400)
    verify(e)
    assert not any(b.active for b in t.boards)


def spill(e, render):
    p = Playback(e, "busy", 18, household=True)
    for _ in range(14):
        p.step()
    t, d = e.tea, e.d
    b = t.boards[0]
    if render:
        folder = Path("outputs/book-film")
        folder.mkdir(parents=True, exist_ok=True)
        _, ctx = window(False)
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = p.camera
        cam.sensor = None
        cam.eye = b.center + [-0.126, -0.327, 0.313]
        cam.target = b.center + [0.0, -0.009, 0.016]
        cam.mm = 39
        print("jackets", r.jackets)
        assert len(r.jackets) == 2

    def capture(tag):
        if render:
            r.draw(cam, out)
            snapshot(out, folder / f"{tag}.png")
            assert ctx.error == "GL_NO_ERROR"
            return np.frombuffer(out.read(), dtype=np.uint8).astype(int)

    before = capture("clean")
    for xy, vol, clear in [
        ([0.026, -0.035], 1.65, False),
        ([0.047, -0.025], 0.65, False),
        ([0.068, -0.05], 0.12, False),
        ([0.077, -0.046], 0.042, False),
        ([0.047, 0.054], 1.1, True),
    ]:
        drop(t, b, xy, vol * 1e-6, clear)
    for _ in range(10):
        p.step()
        verify(e)
    assert b.volume.min() > 0 and not t.pools and not t.clear_pools
    wet = capture("wet")
    if render:
        from realtime import Camera

        sensor = Camera()
        sensor.sensor = "head"
        head = ctx.simple_framebuffer((640, 480))
        r.draw(sensor, head)
        snapshot(head, folder / "head.png")
        live = np.frombuffer(head.read(), dtype=np.uint8).astype(int)
        # Same scene, poses and lighting with only the board film removed.
        saved = (b.depth, b.mark)
        b.depth = np.zeros_like(b.depth)
        b.mark = np.zeros_like(b.mark)
        r.draw(sensor, head)
        b.depth, b.mark = saved
        bare = np.frombuffer(head.read(), dtype=np.uint8).astype(int)
        pixels = (abs(live - bare).reshape(-1, 3).max(axis=1) > 4).sum()
        print("head changed pixels", pixels)
        assert pixels > 20

    # A second dose at the edge of the paper feeds it from the film below.
    pos = (d.body("receipt").xpos - b.center) @ b.rot
    b.deposit(pos[:2], 0.8e-6, False)
    t.cups[0].volume -= 0.8e-6
    for _ in range(10):
        p.step()
        verify(e)
    print("paper µL", t.paper.water.sum() * 1e9, flush=True)
    assert t.paper.active and t.paper.peak.any()
    print("peak mm", [b.depth.sum(axis=0).max() * 1000 for b in t.boards])
    assert max(b.depth.sum(axis=0).max() for b in t.boards) < 0.002
    t.dry(86400)
    verify(e)
    assert b.mark.any() and not b.active
    dry = capture("dried")
    if render:
        assert (abs(wet - before) > 12).sum() > 1300
        assert (abs(wet - dry) > 12).sum() > 1300
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        rings(e)
        stack(e)
        spill(e, "--render" in sys.argv)

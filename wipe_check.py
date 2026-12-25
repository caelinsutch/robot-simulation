"""Contact, absorption and visible residue on both work surfaces."""

from pathlib import Path

import glfw
import numpy as np

from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window
from tea_check import balance

FOLDER = Path("outputs/wipe")


def reset(e):
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
    action = e.normalize(e.d.ctrl)
    for _ in range(21):
        e.step(action)
    return action


def conserved(tea):
    feet = tea.feet
    transferred = sum(w.rinse.sum() + w.rinse_vapor for w in tea.absorbents)
    np.testing.assert_allclose(
        feet.absorbed + tea.tap.absorbed, transferred + tea.expressed[1], atol=1e-16
    )
    total = (
        feet.remaining.sum()
        + feet.vapor
        + feet.untracked
        + transferred
        - tea.tap.absorbed
        + tea.expressed[1]
        + sum(p.water for p in feet.marks)
    )
    np.testing.assert_allclose(feet.initial.sum(), total, atol=1e-16)
    balance(tea)
    for w in tea.linens.values():
        assert np.all(w.rinse <= w.water + 1e-18) and w.rinse.min() >= -1e-18
        assert w.water.max() <= w.capacity + 1e-18


def patches(e):
    # Isolate the transfer law from the grab controller. Prescribe half
    # contact, including a raised fold across the middle of each print.
    reset(e)
    tea = e.tea
    feet = tea.feet
    for j, name in enumerate(("napkin", "towel")):
        cloth = tea.linens[name]
        piece = cloth.piece
        mark = sorted(feet.marks, key=lambda p: p.top)[j]
        start = mark.film.copy()
        local = piece.rest[:, :2] - piece.rest[:, :2].mean(0)
        piece.p[:, :2] = local + mark.start
        height = mark.top + (0.0018 if not j else piece.skin)
        piece.p[:, 2] = height + 0.018
        feet.wipe(cloth)
        np.testing.assert_array_equal(mark.film, start)
        piece.p[:, 2] = height
        cloth.water.fill(cloth.capacity)
        feet.wipe(cloth)
        np.testing.assert_array_equal(mark.film, start)
        cloth.water.fill(0)
        piece.p[local[:, 0] > 0, 2] += 0.012
        for _ in range(12):
            feet.wipe(cloth)
            cloth.wick([])
        assert 0.42 < mark.water / start.sum() < 0.68
        assert mark.film[0] == start[0] and mark.film[32] < 0.01 * start[32]
        assert not cloth.peak.any()
        np.testing.assert_allclose(
            piece.mass, piece.dry_mass + 1000 * cloth.rinse.sum()
        )
        conserved(tea)
        print(
            name,
            "remaining under raised fold",
            round(mark.water / start.sum(), 3),
            flush=True,
        )
        # Mix in real tea, then let the weave redistribute both components.
        drop = 0.000001
        left = cloth.take(np.array([0.43, 0.46]), drop)
        tea.cups[j].volume -= drop - left
        for _ in range(24):
            cloth.wick([])
        assert cloth.peak.any()
        conserved(tea)
    tea.dry(24 * 3600)
    conserved(tea)
    assert all(not w.active for w in tea.absorbents)
    # Only the two textiles touched rinse water. The receipt stayed dry.
    assert all(tea.linens[name].rinse_vapor > 0 for name in ("napkin", "towel"))
    assert tea.paper.rinse_vapor == 0
    # A stationary textile doesn't remove old mineral deposits.
    for j, name in enumerate(("napkin", "towel")):
        cloth = tea.linens[name]
        mark = sorted(feet.marks, key=lambda p: p.top)[j]
        before = mark.mineral.copy()
        for _ in range(5):
            feet.wipe(cloth)
        np.testing.assert_allclose(mark.mineral, before, atol=1e-18)
        for _ in range(9):
            cloth.piece.p[:, 1] += 0.004
            feet.wipe(cloth)
        # The raised half retains most of the minerals. Compare the
        # opposing arcs independently instead of averaging the whole ring.
        assert mark.mineral[32] < 0.8 * before[32] and mark.mineral[0] == before[0]
        target = feet.history[j * 2, :2]
        piece = cloth.piece
        piece.p[:, :2] += target - piece.p[:, :2].mean(0)
        piece.p[:, 2] = mark.top + (0.0018 if not j else piece.skin)
        feet.wipe(cloth)
        old = feet.clean[j * 2].copy()
        for _ in range(9):
            piece.p[:, 1] += 0.004
            feet.wipe(cloth)
        assert feet.clean[j * 2, 32, 32] < 0.9 * old[32, 32]
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
    assert np.all(e.tea.feet.clean == 1) and not e.tea.feet.marks
    print(
        "Air, saturation, mixed fluids, evaporation, mineral residue and reset passed",
        flush=True,
    )


def drag(e, film=False):
    action = reset(e)
    foot = e.tea.feet
    mark = next(p for p in foot.marks if p.top < 0.8)
    first = mark.water
    cloth = e.tea.cloth
    piece = cloth.piece
    b = e.d.body("cup")
    if film:
        FOLDER.mkdir(exist_ok=True, parents=True)
        _, ctx = window(False)
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        ff = encoder(out, "Wipe")
        head = Camera()
        head.sensor = "head"
        rgb = ctx.simple_framebuffer((640, 360))
        cam = Camera()
        cam.eye = np.array([0.452, -0.914, 1.088])
        cam.target = np.array([0.695, -0.557, 0.75])
        cam.mm = 43
    try:
        for i in range(186):
            dest = 0.788 + 0.312 * np.clip(i / 35, 0, 1)
            b.xfrc_applied[2] = e.m.body_subtreemass[b.id] * (
                9.81 + 112 * (dest - b.xpos[2]) - 19 * e.d.joint("free_cup").qvel[2]
            )
            if i == 52:
                piece.grab = 8
                start = piece.p[piece.grab].copy()
            if i >= 52:
                end = np.array([0.699, -0.713, 0.743])
                t = np.clip((i - 52) / 61, 0, 1)
                piece.target[:] = start + (end - start) * (
                    0.5 - 0.5 * np.cos(t * np.pi)
                )
                if i >= 119:
                    t = np.clip((i - 119) / 55, 0, 1)
                    piece.target[:] = end + (np.array([0.72, -0.293, 1.046]) - end) * (
                        0.5 - 0.5 * np.cos(t * np.pi)
                    )
            e.step(action)
            conserved(e.tea)
            if i % 30 == 0:
                print(
                    i,
                    mark.water / first,
                    cloth.rinse.sum() * 1e9,
                    piece.p.min(0),
                    piece.p.max(0),
                    flush=True,
                )
            if film and i % 2 == 0:
                r.draw(cam, out)
                ff.stdin.write(out.read())
                if i in (48, 90, 110, 180):
                    snapshot(out, FOLDER / f"napkin-{i}.png")
                if i in (48, 180):
                    r.draw(head, rgb, reuse_shadows=True)
                    snapshot(rgb, FOLDER / f"head-{i}.png")
                assert ctx.error == "GL_NO_ERROR"
        print(
            "Remaining",
            mark.water / first,
            "rinse",
            cloth.rinse.sum() * 1e9,
            flush=True,
        )
        assert not e.d.warning.number.any()
        assert not cloth.peak.any()
        assert 0.05 < mark.water / first < 0.16
        if film:
            from PIL import Image

            for label in ("head", "napkin"):
                a, b = [
                    np.array(Image.open(FOLDER / f"{label}-{k}.png"), int)
                    for k in (48, 180)
                ]
                assert np.sum(np.abs(a - b).max(axis=2) > 6) > 100
        assert mark.water < 0.4 * first and cloth.rinse.sum() > 0.5 * first
    finally:
        if film:
            ff.stdin.close()
            assert ff.wait() == 0
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    import sys

    with Apartment(look_at_table=True) as e:
        patches(e)
        drag(e, "--movie" in sys.argv)

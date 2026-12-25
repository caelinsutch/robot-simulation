"""Film and verify an actuator-driven lift. No mouse targets or recorded tool poses."""

import subprocess

import glfw

from arms import MODELS
from folds import crossings
from realtime import Apartment, Playback, Renderer, snapshot, window


def encoder(r, name):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{r.size[0]}x{r.size[1]}",
            "-framerate",
            "25",
            "-i",
            "-",
            "-vf",
            "vflip",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            f"outputs/{name}.mp4",
        ],
        stdin=subprocess.PIPE,
    )


def test(play, r=None):
    play.on_key(None, glfw.KEY_G, 0, glfw.PRESS, 0)
    e = play.env
    cloth = e.fabrics.items["napkin"]
    pinch = e.fabrics.pinch
    desktop = e.robot != "taku"
    end = {"taku": 567, "so101": 530, "piper": 490}[e.robot]
    prefix = e.robot + "-" if desktop else ""
    if r:
        out = r.ctx.simple_framebuffer(r.size)
        wrist = r.ctx.simple_framebuffer((640, 480)) if desktop else None
        ff = encoder(r, prefix + "Pinch")
    start = cloth.p.mean(0)
    held = []
    hits = []
    try:
        for tick in range(end):
            play.step()
            if tick >= (140 if desktop else 260):
                assert cloth.p[:, 2].min() >= 0.739

                hits.append((tick, crossings(cloth)))
            if pinch.piece is cloth:
                held.append((tick, cloth.p[:, 2].min(), pinch.load))
            if tick in (290, 310, 350, 440, 520, 566):
                print(
                    tick,
                    cloth.grab,
                    pinch.slip,
                    pinch.load,
                    cloth.p.mean(0),
                    cloth.p[:, 2].min(),
                    flush=True,
                )
            if r and tick >= (0 if desktop else 216) and tick % 2 == 0:
                r.draw(play.camera, out)
                ff.stdin.write(out.read())
                if tick in (150, 190, 260, 310, 360, 440, 510, 566):
                    snapshot(out, f"outputs/{prefix}pinch-{tick}.png")
                    if wrist is not None:
                        play.camera.sensor = "wrist"
                        r.draw(play.camera, wrist, reuse_shadows=True)
                        snapshot(wrist, f"outputs/{prefix}wrist-{tick}.png")
                        play.camera.sensor = None
    finally:
        if r:
            ff.stdin.close()
            assert ff.wait() == 0
    print(
        play.info,
        "first crossings",
        [(i, n) for i, n in hits if n][:5],
        flush=True,
    )
    assert not any(n for _, n in hits)
    assert len(held) > 145 and max(x[1] for x in held) > 0.748
    assert max(x[2] for x in held) > 0.1
    assert len(held) == held[-1][0] - held[0][0] + 1
    if desktop:
        assert 150 <= held[0][0] < 195 and end - 95 <= held[-1][0] < end - 60
        assert abs(cloth.p.mean(0)[1] - start[1]) > 0.035
    else:
        assert held[0][0] >= 280 and 500 <= held[-1][0] < 527
        assert cloth.p.mean(0)[0] > start[0] + 0.055
    assert not pinch.slip and cloth.grab == -1 and not e.d.warning.number.any()
    assert cloth.p[:, 2].max() < 0.82 and play.info["success"]
    print(
        "Held ticks, max clearance and displacement",
        len(held),
        max(x[1] for x in held) - 0.74,
        cloth.p.mean(0) - start,
    )


def test_miss(play):
    play.reset(cloth=True)
    napkin = play.env.fabrics.items["napkin"]
    napkin.p[:, 1] -= 0.145
    napkin.prev[:] = napkin.p
    for _ in range(260):
        play.step()
        assert not play.info["grasp"]
    assert napkin.p[:, 2].max() < 0.76
    play.reset()
    assert not napkin.enabled


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=MODELS, default="taku")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mess", choices=("tidy", "slight", "busy"), default="tidy")
    parser.add_argument("--layout", type=int, default=0)
    args = parser.parse_args()

    with Apartment(look_at_table=True, robot=args.robot) as e:
        play = Playback(e, args.mess, args.layout)
        if args.check:
            test(play)
            if e.robot != "taku":
                test_miss(play)
        else:
            w, ctx = window(False)
            try:
                test(play, Renderer(ctx, e, (1920, 1080)))
            finally:
                glfw.terminate()

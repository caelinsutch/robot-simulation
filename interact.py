"""Exercise the viewer's actual picking and dragging controls, without teleporting props."""

import subprocess
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Playback, Renderer, lens, snapshot, window

# eye, target, lens, pick point, mouse travel
SHOTS = [
    ((-0.88, -1.2, 1.22), (-2.4, -0.54, 0.67), 32, (-2.47, -0.57, 0.56), (119, -226)),
    ((-1.47, -0.54, 1.01), (-2.68, -1.24, 0.80), 33, (-2.68, -1.33, 0.765), (80, -136)),
    ((1.81, 0.98, 1.51), (0.98, 2.14, 0.733), 31, (0.96, 2.18, 0.778), (0, 174)),
    ((-0.61, 0.89, 1.75), (-1.11, 2.52, 2.03), 36, (-1.25, 2.49, 1.79), (0, 176)),
]


def capture(r, play, width):
    play.pads = r.pads
    size = r.size
    out = r.ctx.simple_framebuffer(size)
    e = play.env
    play.manual = True
    play.hold = e.normalize(e.d.ctrl)
    for _ in range(140):
        play.step()
    args = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{size[1]}",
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
        "outputs/Interaction.mp4",
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as ff:
        for k, (eye, target, mm, point, delta) in enumerate(SHOTS):
            c = play.camera
            c.eye, c.target, c.mm = np.array(eye), np.array(target), mm
            vp = lens(c.eye, c.target, 10.125 / mm, 16 / 9)[0]
            p = vp @ np.r_[point, 1]
            start = p[:2] / p[3] * [640, -360] + [640, 360]
            for tick in range(150):
                if tick == 16:
                    play.cursor = start
                    play.select(start, (1280, 720))
                    if not play.grab:
                        raise AssertionError((k, start))
                    print(
                        k,
                        play.held_piece and play.held_piece.grab,
                        e.m.body(play.grab[0]).name,
                        flush=True,
                    )
                    assert (
                        play.grab[0]
                        == [
                            0,
                            e.m.body("pillow0").id,
                            e.m.body("drawer4_2").id,
                            e.m.body("door0").id,
                        ][k]
                    )
                if tick >= 16:
                    fraction = 0.5 - 0.5 * np.cos(
                        np.pi * np.clip((tick - 16) / 48, 0, 1)
                    )
                    if k >= 2:
                        fraction -= 0.5 - 0.5 * np.cos(
                            np.pi * np.clip((tick - 84) / 33, 0, 1)
                        )
                    play.cursor = start + np.array(delta) * fraction
                if tick == (79 if k < 2 else 145):
                    play.pick(None, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
                play.step()
                if play.held_piece and tick in (16, 74):
                    piece = play.held_piece
                    if tick == 74:
                        assert piece.p[piece.grab, 2] - play.pick_point[2] > (
                            0.22 if k == 0 else 0.1
                        )
                    print(
                        "grip",
                        piece.p[piece.grab],
                        piece.target,
                        "surface max",
                        piece.p[:, 2].max(),
                        flush=True,
                    )
                if tick % 2:
                    continue
                r.draw(c, out)
                if tick in (0, 74, 144):
                    snapshot(out, f"outputs/interaction-{k}-{tick}.png")
                    if k >= 2:
                        angle = e.d.joint(("drawer4_2", "door0")[k - 2]).qpos[0]
                        if tick == 74:
                            assert angle > (0.4 if k == 2 else 1.4)
                        if tick == 144:
                            assert abs(angle) < 0.015
                        print(
                            tick,
                            e.d.joint(("drawer4_2", "door0")[k - 2]).qpos,
                            flush=True,
                        )
                ff.stdin.write(out.read())
    assert not ff.returncode and not e.d.warning.number.any()


if __name__ == "__main__":
    import sys

    width = int(sys.argv[1]) if len(sys.argv) > 1 else 1920
    Path("outputs").mkdir(exist_ok=True)
    with Apartment(look_at_table=True) as e:
        w, ctx = window(False)
        try:
            capture(Renderer(ctx, e, (width, width * 9 // 16)), Playback(e), width)
        finally:
            glfw.terminate()

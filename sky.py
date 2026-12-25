"""Pack an HDR panorama for background lighting and a detailed window view."""

import subprocess
from pathlib import Path

import bpy
import numpy as np


def facade_lights(hdr):
    """Emitting panes registered to the surrounding buildings in the 8K map."""
    rng = np.random.default_rng(394)
    warm = np.array([1.0, 0.56, 0.24])
    cool = np.array([0.81, 0.9, 1.0])
    # Pixel bounds of the office bays. Preserve the mullions and dark blinds.
    for x0, x1, top, row, enabled in [
        (251, 390, 94, 0, [1, 1, 0, 0, 0]),
        (408, 545, 94, 1, [0, 1, 1, 1, 1]),
        (564, 696, 99, 0, [0, 0, 1, 1, 1]),
        (251, 390, 94, 2, [0, 0, 0, 1, 1]),
    ]:
        width = (x1 - x0) / 5
        for col, on in enumerate(enabled):
            if not on:
                continue
            x = 1180 + x0 + round(col * width) + 2
            tint = (cool if row == 1 else warm) * rng.uniform(0.31, 0.67)
            for y, h in [(0, 22), (27, 23)]:
                end = 1440 - top - 125 * row - y
                # Roll the original cropped longitude back to lat-long addressing.
                region = hdr[
                    1024 + end - h : 1024 + end,
                    x - 2048 : x - 2048 + round(width) - 4,
                    :3,
                ]
                region += np.linspace(0.48, 1.0, h)[:, None, None] * tint
    for x0, y0, rows, cols, dx, dy, w, h in [
        (229, 69, 4, 7, 6, 10, 2, 6),
        (307, 35, 10, 5, 3, 3, 1, 1),
        (386, 39, 10, 4, 3, 3, 1, 1),
        (472, 40, 10, 4, 3, 3, 1, 1),
        (355, 131, 3, 3, 10, 14, 4, 4),
        (570, 88, 4, 10, 8, 8, 4, 4),
        (291, 132, 4, 6, 8, 10, 3, 3),
    ]:
        for i in range(rows):
            for j in range(cols):
                if rng.random() > 0.34:
                    continue
                x = 2130 + x0 + dx * j - 2048
                y = 1024 + 1205 - y0 - dy * i
                hdr[y - h : y, x : x + w, :3] += (
                    warm if rng.random() < 0.8 else cool
                ) * rng.uniform(0.28, 1.4)


def twilight(day, evening):
    """Relight the same skyline under blue-hour sky radiance, in linear HDR."""
    # Estimate the horizon per azimuth from the first opaque land or facade.
    # A short vertical quorum avoids isolated wires splitting the sky.
    band = day[2016:2752, :, :3]
    r, _g, b = band.transpose(2, 0, 1)
    land = ((r > b * 0.75) & (b < 0.18)) | (r > b * 1.025) | (b < 0.105)
    opaque = land[:-3] & land[1:-2] & land[2:-1] & land[3:]
    horizon = 2016 + len(opaque) - np.argmax(opaque[::-1], axis=0)
    horizon = np.where(opaque.any(0), horizon, 2024)
    horizon = np.median(np.stack([np.roll(horizon, i) for i in range(-3, 4)]), axis=0)
    # Use the unobstructed upper hemisphere from the evening HDR. Below
    # that, a warm horizon gradient attenuates with elevation.
    for i in range(0, 4096, 64):
        rows = np.arange(i, i + 64)
        h = np.maximum(0, (rows - 2048) / 1304)[:, None, None]
        sky = evening[
            np.minimum(4095, 2600 + ((rows - 2048) * 0.71).astype(int)), :, :3
        ]
        warm = np.exp(-h * 4.6)
        sunset = np.array([0.25, 0.085, 0.034]) * warm + np.array([0.011, 0.025, 0.074])
        cover = np.clip((rows[:, None, None] - horizon[None, :, None] + 1.5) / 3, 0, 1)
        # The sunlit side of the rooftop mast passes the blue-sky test.
        # Trace it in the same angular coordinates as shaders/exterior.glsl.
        y = rows[:, None] - 1024
        center = (
            83
            - 1.95 * np.clip((y - 1000) / 550, 0, 1)
            - 0.5 * np.clip((y - 1550) / 420, 0, 1)
        )
        width = np.where(y < 1750, 11.3, 7.5) - 1.6 * np.clip((y - 1760) / 260, 0, 1)
        mast = np.clip(width + 0.5 - abs(np.arange(60, 100) + 0.5 - center), 0, 1)
        cover[:, 60:100, 0] *= 1 - mast * ((y > 1050) & (y < 2048))
        terrain = day[i : i + 64, :, :3]
        light = terrain * np.array([0.037, 0.064, 0.132]) + 0.002
        # Keep detail in distant faces while reducing the midday contrast.
        light += np.array([0.009, 0.011, 0.018]) * np.minimum(1, h * 7)
        skycolor = sunset + np.minimum(sky, 0.46) * 0.55
        terrain[:] = light + (skycolor - light) * cover
    # The original evening capture is used only as a source of sky light.
    facade_lights(day)
    return day


def load(name, turn):
    source = Path("outputs/glazing") / (name + ".hdr")
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "2",
                f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/8k/{name}_8k.hdr",
                "-o",
                str(source),
            ],
            check=True,
        )
    im = bpy.data.images.load(str(source.resolve()))
    assert tuple(im.size) == (8192, 4096)
    pixels = np.empty(len(im.pixels), "f")
    im.pixels.foreach_get(pixels)
    bpy.data.images.remove(im)
    p = pixels.reshape(4096, 8192, 4)
    # Reorient the full map too so that the reflection probes match the view.
    return np.roll(p, -round(turn * 8192), axis=1)


def pack(p, output):
    low = p.reshape(512, 8, 1024, 8, 4).mean(axis=(1, 3))
    np.save(f"assets/live/{output}.npy", np.clip(low, 0, 256).astype("f2"))
    # +/-90 degrees azimuth, +/-45 degrees elevation around negative X.
    # Log encoding keeps dusk gradients and bright highlights in 3 bytes.
    crop = np.concatenate([p[1024:3072, -2048:, :3], p[1024:3072, :2048, :3]], axis=1)
    encoded = np.log2(1 + np.clip(crop, 0, 63.99) * 64) / 12
    np.save(f"assets/live/{output}_window.npy", np.rint(encoded * 255).astype("u1"))


if __name__ == "__main__":
    day = load("homecoming_center_rooftop", 0.205)
    pack(day, "day")
    pack(twilight(day, load("rooftop_night", -0.209)), "sky")

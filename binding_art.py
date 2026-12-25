"""Procedural artwork for the clothbound editions. No external book images."""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path("/System/Library/Fonts/Supplemental")
ROOT = Path(__file__).parent / "assets/live"
TITLES = [
    ("The Coastal Garden", "#213f3b", "#e5ce8c"),
    ("Contour", "#b94a29", "#fee8bc"),
    ("WILD HERBS", "#375141", "#e0d2a1"),
    ("Apricot Season", "#efcd81", "#7f2d1c"),
    ("THE SLOW OVEN", "#94351e", "#ffe5b7"),
    ("The Winter Table", "#253343", "#fff2df"),
    ("LEMONS", "#dba130", "#3d2e21"),
    ("Bread & Salt", "#e3d9c0", "#243930"),
    ("Small Orchards", "#685042", "#ffd8aa"),
    ("PANTRY", "#27565c", "#e6efce"),
]


def font(size, style="Baskerville.ttc"):
    return ImageFont.truetype(str(FONTS / style), size)


def draw_book(k):
    title, bg, ink = TITLES[k]
    art = Image.new("RGB", (1536, 1024), bg)
    draw = ImageDraw.Draw(art)

    def text(x, y, t, size, style="Baskerville.ttc", anchor="mm"):
        draw.text((x, y), t, fill=ink, font=font(size, style), anchor=anchor)

    def rule(x0, y, x1, w=2):
        draw.line((x0, y, x1, y), fill=ink, width=w)

    sans = "GillSans.ttc"
    # Registered type runs down the spine. A small three-leaf publisher's mark
    # is shared by all ten volumes.
    strip = Image.new("RGB", (776, 106), bg)
    pen = ImageDraw.Draw(strip)
    style = sans if title.isupper() or k == 1 else "Baskerville.ttc"
    size = 76 if k in (1, 5, 6, 9) else 65
    while pen.textlength(title, font=font(size, style)) > 740:
        size -= 1
    pen.text((388, 48), title, fill=ink, anchor="mm", font=font(size, style))
    art.paste(strip.transpose(Image.Transpose.ROTATE_270), (715, 75))
    for j in (-1, 0, 1):
        draw.ellipse(
            (747 + 14 * j, 909 + abs(j) * 8, 760 + 14 * j, 946 + abs(j) * 8), fill=ink
        )
    rule(729, 58, 807, 3)
    rule(729, 877, 807, 2)
    if k == 0:
        draw.rectangle((878, 48, 1488, 976), outline=ink, width=3)
        draw.rectangle((886, 56, 1480, 968), outline=ink, width=1)
        text(1183, 183, "The Coastal", 101)
        text(1183, 286, "Garden", 112)
        text(1183, 895, "M A R E N   H A L E", 26, sans)
        # Veined branch with paired, lanceolate leaves.
        for j in range(12):
            t = j / 12
            x = 1154 + 69 * t + 22 * math.sin(4 * t)
            y = 807 - 338 * t
            d = (-1) ** j
            length = 150 * (1 - 0.54 * t) + 55

            def curve(u, side, x=x, y=y, d=d, length=length):
                return (
                    x + d * length * u,
                    y
                    - 98 * u
                    + side * math.sin(math.pi * u) * 31
                    + 15 * math.sin(4 * u),
                )

            for side in (-1, 1, 0):
                draw.line([curve(i / 49, side) for i in range(50)], fill=ink, width=3)
            for side in (-1, 1):
                for u in np.linspace(0.03, 0.77, 10):
                    draw.line([curve(u, 0), curve(u + 0.17, side)], fill=ink, width=1)
        draw.line(
            [
                (1154 + 69 * t + 22 * math.sin(4 * t), 807 - 338 * t)
                for t in np.linspace(-0.08, 0.98, 80)
            ],
            fill=ink,
            width=4,
        )
    elif k == 1:
        text(886, 142, "Contour", 156, sans, "lm")
        rule(888, 243, 1474, 3)
        text(891, 282, "F I E L D   S T U D I E S", 26, sans, "lm")
        text(1470, 282, "Nº  04", 26, sans, "rm")
        for j in range(34):
            t = np.linspace(0, math.tau, 300)
            r = (1 - j * 0.027) * (
                1
                + 0.118 * np.sin(3 * t + j * 0.028)
                + 0.07 * np.cos(5 * t - 0.02 * j)
                + 0.038 * np.sin(8 * t)
            )
            x = 1176 + 243 * r * np.cos(t) + j * 0.85
            y = 623 + 232 * r * np.sin(t) - j * 1.13
            draw.line(
                list(zip(x, y, strict=True)),
                fill=ink if j % 5 == 0 else "#edaa68",
                width=4 if j % 5 == 0 else 2,
            )
        rule(888, 918, 1474)
        text(888, 949, "LANDFORMS", 26, sans, "lm")
        text(1472, 949, "M. SEARS", 26, sans, "rm")
    else:
        text(1180, 223, title, 62, style)
        rule(902, 302, 1458, 3)
        for i in range(6):
            x = 1020 + 161 * (i % 3)
            y = 488 + 180 * (i // 3)
            if k == 2:
                for offset in (-1, 1):
                    draw.arc(
                        [x - 52 + offset * 16, y - 66, x + 52 + offset * 16, y + 55],
                        90 if offset < 0 else 270,
                        270 if offset < 0 else 450,
                        fill=ink,
                        width=6,
                    )
                draw.line([x, y - 63, x, y + 78], fill=ink, width=5)
            elif k == 4:
                draw.rounded_rectangle(
                    [x - 66, y - 46, x + 66, y + 49], radius=45, outline=ink, width=6
                )
                for dx in (-34, 2, 38):
                    draw.line(
                        [x + dx - 14, y - 43, x + dx + 5, y + 12], fill=ink, width=6
                    )
            elif k == 5:
                for radius in (64, 51, 35):
                    draw.ellipse(
                        [x - radius, y - radius, x + radius, y + radius],
                        outline=ink,
                        width=4,
                    )
            elif k == 6:
                draw.ellipse([x - 63, y - 63, x + 63, y + 63], outline=ink, width=6)
                for a in np.arange(0, math.tau, math.pi / 4):
                    draw.line(
                        [
                            x + 9 * math.cos(a),
                            y + 9 * math.sin(a),
                            x + 51 * math.cos(a),
                            y + 51 * math.sin(a),
                        ],
                        fill=ink,
                        width=4,
                    )
            elif k == 7:
                draw.polygon(
                    [(x - 68, y + 50), (x, y - 59), (x + 68, y + 50)],
                    outline=ink,
                    width=7,
                )
            elif k == 9:
                draw.rounded_rectangle(
                    [x - 48, y - 49, x + 48, y + 64], radius=12, outline=ink, width=5
                )
                draw.rectangle([x - 51, y - 65, x + 51, y - 51], fill=ink)
                draw.rectangle([x - 44, y - 14, x + 44, y + 27], fill=ink)
            else:
                draw.ellipse([x - 64, y - 64, x + 64, y + 64], outline=ink, width=5)
                draw.arc([x - 40, y - 52, x + 55, y + 55], 30, 195, fill=ink, width=7)
                draw.line([x, y - 63, x + 17, y - 93], fill=ink, width=6)
        text(1180, 884, "K I T C H E N   E D I T I O N S", 26, sans)
    text(344, 887, "H A R B O U R   P R E S S", 22, sans)
    rule(279, 835, 409, 3)
    if k >= 2:
        art = art.resize((768, 512), Image.Resampling.LANCZOS)
    art.save(ROOT / f"case{k}.png")


if __name__ == "__main__":
    for i in range(len(TITLES)):
        draw_book(i)

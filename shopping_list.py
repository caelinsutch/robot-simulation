"""A torn sheet from a ruled pad held against the right refrigerator door."""

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from appliances import JOINTS, X
from paper_flex import COLS, HEIGHT, ROWS, WIDTH, placement
from tableware import grid, unit

SIZE = (612, 882)


def groceries(rng):
    return rng.permutation(
        [
            "lemons",
            "olive oil",
            "parsley",
            "oats",
            "milk",
            "eggs",
            "bread",
            "tomatoes",
            "tea",
            "garlic",
            "rice",
            "sea salt",
            "yogurt",
            "butter",
        ]
    )[: rng.integers(5, 10)]


def ink(layout):
    rng = np.random.default_rng([layout, 934])
    paper = Image.new("RGB", SIZE, (248, 240, 212))
    draw = ImageDraw.Draw(paper)
    for y in range(151, SIZE[1], 65):
        draw.line((0, y, 612, y), fill=(183, 195, 185), width=2)
    draw.line((76, 0, 76, SIZE[1]), fill=(222, 160, 142), width=2)
    path = Path("/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf")
    font = (
        ImageFont.truetype(str(path), 56)
        if path.exists()
        else ImageFont.load_default(size=44)
    )
    items = groceries(rng)
    pen = (39, 61, 94)
    for i, label in enumerate(items):
        y = 215 + 65 * i + int(rng.integers(-6, 6))
        x = int(rng.integers(99, 138))
        tile = Image.new("RGBA", (455, 94))
        line = ImageDraw.Draw(tile)
        line.text((6, 57), label, fill=pen, font=font, anchor="ls")
        if rng.random() < 0.35 or i == 1:
            width = int(font.getlength(label))
            line.line([(0, 43), (width // 2, 40), (width + 28, 34)], fill=pen, width=4)
            draw.line([(28, y - 15), (39, y - 3), (61, y - 41)], fill=pen, width=5)
        tile = tile.rotate(rng.uniform(-2, 3), resample=Image.Resampling.BICUBIC)
        paper.paste(tile, (x, y - 57), tile)
    a = np.array(paper, dtype=float)
    u, v = np.meshgrid(np.linspace(0, 1, SIZE[0]), np.linspace(0, 1, SIZE[1]))
    # Occlusion right under the magnet and paper fibres in the stock.
    shadow = np.exp(
        -np.maximum(0, np.hypot((u - 0.47) * WIDTH, (v - 0.099) * HEIGHT) - 0.012) * 430
    )
    a *= 1 - 0.41 * shadow[:, :, None]
    a += rng.normal(0, 4, (*a.shape[:2], 1))
    return np.clip(a, 0, 255).astype("u1")


def geometry(layout):
    cx, cz, angle = placement(layout)
    rng = np.random.default_rng([layout, 55])
    u, v = np.meshgrid(np.linspace(0, 1, COLS), np.linspace(0, 1, ROWS))
    x = (u - 0.5) * WIDTH
    z = (0.5 - v) * HEIGHT
    z[0] += rng.uniform(-0.00065, 0.00065, u.shape[1])
    curl = (
        0.00045
        + 0.00038 * (1 + np.sin(11 * u + 5 * v)) * v
        + 0.0011 * np.exp(-abs(v - 0.54 - 0.035 * u) * 56)
    )
    curl += (
        rng.uniform(0.005, 0.013) * v**8 * (0.45 + u**3)
        + 0.006 * np.maximum(0.0, (v - u - 0.73) / 0.27) ** 2
    )
    paper = np.stack((x, -curl, z), axis=-1)
    normal = unit(np.cross(np.gradient(paper, axis=0), np.gradient(paper, axis=1)))
    verts = np.concatenate(
        [paper, normal, u[:, :, None], v[:, :, None]], axis=-1
    ).reshape(-1, 8)
    ids = np.arange(len(verts)).reshape(u.shape)[:-1, :-1]
    n = u.shape[1]
    faces = (ids[:, :, None] + np.array([0, n, n + 1, 0, n + 1, 1])).reshape(-1, 3)
    # Turned enamel button with a small bevel on the outer rim.
    radius, depth = (
        np.array(
            [
                (0, 0),
                (11, 0),
                (12, 1),
                (12, 4.8),
                (11.75, 5.6),
                (11, 6.2),
                (9, 6.5),
                (0, 6.9),
            ]
        ).T[:, :, None]
        * 0.001
    )
    t = np.arange(64) * np.pi / 32
    disc = np.stack([radius * np.cos(t), radius * np.sin(t), depth + 0 * t], axis=-1)
    m, f = grid(disc, np.full((*disc.shape[:2], 2), -1.0), poles=True)
    for j in [0, 3]:
        m[:, [j + 1, j + 2]] = m[:, [j + 2, j + 1]] * [-1, 1]
    m[:, :3] += [-0.03 * WIDTH, -0.00054, 0.401 * HEIGHT]
    out = np.vstack([verts, m])
    c, s = np.cos(angle), np.sin(angle)
    for j in [0, 3]:
        out[:, [j, j + 2]] = out[:, [j, j + 2]] @ np.array([[c, s], [-s, c]])
    out[:, :3] += [X + cx, 2.123, cz]
    return out, np.vstack([faces, f + len(verts)]).astype("i")


class Note:
    def __init__(self, renderer, m, i):
        ctx = renderer.ctx
        self.origin = np.array(JOINTS["doorChillR"]) + m.geom_pos[i]
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, m.geom_quat[i])
        self.rot = rot.reshape(3, 3)
        v, f = geometry(0)
        self.vertices = ctx.buffer(reserve=v.size * 4, dynamic=True)
        indices = ctx.buffer(f)
        self.paper = ctx.texture(SIZE, 3)
        self.paper.repeat_x = self.paper.repeat_y = False
        main = ctx.vertex_array(
            renderer.surface,
            [(self.vertices, "3f 3f 2f", "pos", "normal", "tex")],
            indices,
        )
        shadow = ctx.vertex_array(
            renderer.depth, [(self.vertices, "3f 20x", "pos")], indices
        )
        renderer.draws.append((i, main, shadow, self.paper, (1.0, 1.0, 1.0), -22))
        self.layout = -1
        self.state = None

    def update(self, flex):
        layout = flex.layout if flex else None
        state = (flex, flex.version if flex else 0)
        if state == self.state:
            return False
        if layout is None:
            self.vertices.clear()
        else:
            if layout != self.layout:
                self.rest, _ = geometry(layout)
                self.paper.write(ink(layout))
                self.paper.build_mipmaps()
                self.paper.anisotropy = 4
            v = self.rest.copy()
            flex.deform(v)
            v[:, :3] = (v[:, :3] - self.origin) @ self.rot
            v[:, 3:6] = v[:, 3:6] @ self.rot
            self.vertices.write(v.astype("f"))
        self.layout = layout
        self.state = state
        return True

"""A narrow thermal receipt with a rolled end and a transverse pocket fold."""

from xml.etree.ElementTree import SubElement

import numpy as np

STIFFNESS = 0.00031
WIDTH = 0.058
PITCH = 0.018
HALF = 4
COUNT = 2 * HALF + 1
MASS = 0.066 * COUNT * PITCH * WIDTH
THICK = 0.00036
# Store it flat inside the far left drawer when the table is clear.
HOME = (-1.5, 2.53, 0.639 + THICK / 2 + 0.00012)
NAMES = tuple(f"receipt{k}" if k != HALF else "receipt" for k in range(COUNT))


def install(w, props):
    from furnishing import collider, xyz

    root = props["receipt"] = SubElement(w, "body", name="receipt", pos=xyz(HOME))
    SubElement(root, "freejoint", name="free_receipt")

    def panel(b, k):
        collider(
            b,
            "box",
            (0, 0, 0),
            (WIDTH / 2, PITCH * 0.496, THICK / 2),
            MASS / COUNT,
            group="2",
            rgba=".88 .85 .78 1",
            name=f"slip{k}",
            friction=".45 .0002 .00001",
            solref=".003 1",
            solimp=".96 .999 .0002",
            priority="1",
        )

    panel(root, HALF)
    for sign in (-1, 1):
        parent = root
        for j in range(1, HALF + 1):
            k = HALF + sign * j
            b = SubElement(parent, "body", name=NAMES[k], pos=xyz((0, sign * PITCH, 0)))
            SubElement(
                b,
                "joint",
                name=f"fold{k}",
                axis=xyz((sign, 0, 0)),
                pos=xyz((0, -sign * PITCH / 2, 0)),
                range="-1.42 1.42",
                damping=".0000045",
                stiffness=str(STIFFNESS),
                armature=".000000008",
            )
            panel(b, k)
            parent = b


def arrange(env, level, seed):
    from bindings import ANGLES

    m, d = env.m, env.d
    rng = np.random.default_rng([seed, 6531])
    visible = level == "busy" or (level == "slight" and rng.random() < 0.56)
    env.receipt_visible = visible
    env.receipt_seed = int(seed) if visible else 0
    root = d.joint("free_receipt").qpos
    root[:] = [*HOME, 1, 0, 0, 0]
    for k in range(COUNT):
        if k == HALF:
            continue
        # Store a roll-set plus the sharper pair of creases near the till tear.
        fold = m.joint(f"fold{k}")
        angle = rng.uniform(0.042, 0.114)
        if k == 2:
            angle += rng.uniform(0.24, 0.48)
        if k == 1:
            angle -= rng.uniform(0.36, 0.55)
        if k == 8:
            angle += rng.uniform(0.18, 0.48)
        m.qpos_spring[fold.qposadr[0]] = angle if visible else 0.0
        d.joint(f"fold{k}").qpos[0] = 0.0
    if not visible:
        return
    # Follow the top book when stacked and use the nearer one when split.
    i = int(d.joint("free_book1").qpos[2] > 0.77)
    b = d.joint(f"free_book{i}").qpos
    yaw = ANGLES[i] + 2 * np.arctan2(b[6], b[3])
    c, s = np.cos(yaw), np.sin(yaw)
    offset = np.array([[c, -s], [s, c]]) @ [
        rng.uniform(-0.03, 0.037),
        rng.uniform(-0.061, 0.045),
    ]
    angle = (yaw + rng.uniform(-0.44, 0.44)) / 2
    root[:] = [
        *b[:2] + offset,
        b[2] + 0.015 + THICK / 2 + 0.00017,
        np.cos(angle),
        0,
        0,
        np.sin(angle),
    ]


def pull(m, d, bid, target):
    import mujoco as mj

    velocity = np.empty(6)
    mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, bid, velocity, 0)
    delta = target - d.xpos[bid]
    force = MASS * (160 * delta - 22 * velocity[3:] + [0, 0, 9.81])
    d.xfrc_applied[bid, :3] = force / max(1.0, np.linalg.norm(force) / (0.023))


SIZE = (480, 1344)


def purchases(seed):
    from shopping_list import groceries

    names = groceries(np.random.default_rng([seed, 934]))
    prices = {
        "lemons": 149,
        "olive oil": 1299,
        "parsley": 179,
        "oats": 449,
        "milk": 379,
        "eggs": 549,
        "bread": 675,
        "tomatoes": 329,
        "tea": 899,
        "garlic": 99,
        "rice": 525,
        "sea salt": 399,
        "yogurt": 279,
        "butter": 519,
    }
    return [(k, prices[k]) for k in names]


def ink(seed):
    from pathlib import Path

    from PIL import Image, ImageDraw, ImageFont

    rng = np.random.default_rng([seed, 655])
    page = Image.new("L", SIZE, 242)
    pen = ImageDraw.Draw(page)
    font = Path("/System/Library/Fonts/Supplemental/Courier New Bold.ttf")

    def line(y, text, size=24, x=240, align="mm"):
        face = (
            ImageFont.truetype(str(font), size)
            if font.exists()
            else ImageFont.load_default(size=size)
        )
        pen.text((x, y), text, font=face, anchor=align, fill=43)

    line(97, "ORCHARD", 60)
    line(155, "N E I G H B O R H O O D", 23)
    line(190, "M A R K E T", 24)

    def rule(y):
        for x in range(32, 440, 15):
            pen.line((x, y, x + 8, y), fill=76, width=3)

    rule(245)
    line(287, f"LANE 0{rng.integers(1, 6)}     SALE {seed % 100000:05d}")
    line(335, "GROCERY", 24, 32, "lm")
    line(335, "USD", 24, 443, "rm")
    rule(367)
    rows = purchases(seed)
    for j, (name, price) in enumerate(rows):
        line(410 + j * 48, name.upper(), 28, 32, "lm")
        line(410 + j * 48, f"{price / 100:.2f}", 28, 443, "rm")
    y = 398 + len(rows) * 48
    rule(y)
    line(y + 53, "TOTAL", 36, 32, "lm")
    line(y + 53, f"${sum(p for _, p in rows) / 100:.2f}", 36, 443, "rm")
    line(y + 110, f"{len(rows)} ITEMS   /   PAID", 25)
    line(1045, "Thank you for shopping local", 23)
    x = 62
    while x < 412:
        width = int(rng.choice([2, 3, 4, 7]))
        pen.rectangle((x, 1116, x + width, 1205), fill=48)
        x += width + int(rng.integers(3, 8))
    line(1244, f"04 {seed % 100000:05d} {rng.integers(10000, 99999)}", 21)
    a = np.asarray(page, dtype="f")
    u, v = np.meshgrid(np.linspace(0, 1, SIZE[0]), np.linspace(0, 1, SIZE[1]))
    wear = 0.24 * np.exp(-(((u - rng.uniform(0.17, 0.84)) / 0.018) ** 2))
    wear += 0.44 * np.exp(-(((v - 0.277 + 0.005 * u) / 0.005) ** 2))
    a = (
        a
        + (242 - a) * wear
        + rng.normal(0, 4, a.shape)
        + rng.normal(0, 1, (1, SIZE[0]))
    )
    # Slight discolouration along a folded corner.
    stain = np.clip((u + v - 1.69) * 4, 0, 1)
    return np.clip(
        a[:, :, None] * [1.0, 0.99, 0.95] - stain[:, :, None] * [4, 9, 19], 0, 255
    ).astype("u1")


class Paper:
    def __init__(self, ctx, m):
        self.ids = [m.body(n).id for n in NAMES]
        self.texture = ctx.texture(SIZE, 3)
        self.texture.repeat_x = self.texture.repeat_y = False
        self.seed = None
        self.u, self.v = np.meshgrid(
            np.linspace(0, 1, 49), np.linspace(0, 1, COUNT * 8 + 1)
        )
        rows, cols = self.u.shape
        ids = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1]
        self.faces = (
            (ids[:, :, None] + [0, 1, cols, 1, cols + 1, cols])
            .reshape(-1, 3)
            .astype("i")
        )
        self.buffer = None

    def update(self, env):
        from tableware import unit

        seed = getattr(env, "receipt_seed", 0)
        u, v = self.u, self.v
        if self.seed != seed:
            self.texture.write(ink(seed))
            self.texture.build_mipmaps()
            self.texture.anisotropy = 4
            self.seed = seed
            rng = np.random.default_rng([seed, 221])
            self.tear = rng.uniform(-0.00056, 0.00056, (2, u.shape[1]))
            self.corner = rng.uniform(0.002, 0.006)
        d = env.d
        axes = d.xmat[self.ids].reshape(-1, 3, 3)
        # Local coordinates in the centre panel. Hinge endpoints coincide.
        p = (d.xpos[self.ids] - d.xpos[self.ids[HALF]]) @ axes[HALF]
        basis = axes[HALF].T @ axes
        along = basis[:, :, 1]
        ends = np.vstack([p - 0.5 * PITCH * along, p[-1] + 0.5 * PITCH * along[-1]])
        # Round each hinge over a 4.5 mm neighbourhood. A convex
        # quadratic blend stays on the supported side of a flat cover.
        t = v[:, 0] * COUNT
        j = np.minimum(t.astype(int), COUNT - 1)
        center = ends[j] + (t - j)[:, None] * PITCH * along[j]
        k = np.rint(t).astype(int)
        dist = t - k
        bend = (k > 0) & (k < COUNT) & (abs(dist) < 0.25)
        radius = 0.25
        w = ((dist[bend] + radius) / (2 * radius))[:, None]
        hinge = k[bend]
        center[bend] = ends[hinge] + PITCH * radius * (
            w * w * along[hinge] - (1 - w) ** 2 * along[hinge - 1]
        )
        across = np.array([1.0, 0.0, 0.0])
        n = unit(np.cross(across, np.gradient(center, axis=0)))
        xyz = center[:, None, :] + (u - 0.5)[:, :, None] * WIDTH * across
        xyz[[0, -1]] += self.tear[:, :, None] * along[[0, -1], None, :]
        ridge = 0.00082 * np.exp(-abs(v - 0.277 + 0.005 * u) * 145)
        curl = self.corner * np.clip((u + v - 1.78) / 0.22, 0, 1) ** 2
        height = (
            0.00012
            + ridge
            + curl
            + 0.00012 * (2 * u - 1) ** 2 * (1.0 + np.sin(v * 19 + u))
        )
        # VisionApartment allocates its GPU buffers before the first reset.
        paper = env.tea.paper if hasattr(env, "tea") else None
        if paper is not None and paper.damp.any():
            # Differential swelling leaves fine buckles after drying.
            rows, cols = paper.damp.shape
            y = np.clip(v * rows - 0.5, 0, rows - 1.00001)
            x = np.clip(u * cols - 0.5, 0, cols - 1.00001)
            i, j = y.astype(int), x.astype(int)
            field = paper.damp / paper.capacity
            a = field[i, j] * (1 - (x - j)) + field[i, j + 1] * (x - j)
            b = field[i + 1, j] * (1 - (x - j)) + field[i + 1, j + 1] * (x - j)
            swelling = np.sqrt(a + (y - i) * (b - a))
            height += swelling * (
                0.00034
                + 0.00027 * np.sin(22 * u + 4 * np.sin(13 * v) + 18 * v)
                + 0.00088 * (2 * u - 1) ** 8
            )
        xyz += height[:, :, None] * n[:, None, :]
        normals = unit(np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0)))
        vertices = (
            np.concatenate((xyz, normals, u[:, :, None], 1 - v[:, :, None]), axis=2)
            .reshape(-1, 8)
            .astype("f")
        )
        if self.buffer is not None:
            self.buffer.write(vertices)
        return vertices


class Air:
    """Normal pressure on each paper strip through still air."""

    def __init__(self, m):
        self.ids = [m.body(n).id for n in NAMES]
        self.root = m.body("receipt").id

    def apply(self, m, d):
        import mujoco as mj

        vel = d.cvel[self.ids]
        if np.max(abs(vel)) < 0.0001:
            return
        p = d.xipos[self.ids]
        linear = vel[:, 3:] + np.cross(vel[:, :3], p - d.subtree_com[self.root])
        normals = d.xmat[self.ids, 2::3]
        speed = np.sum(normals * linear, axis=1)
        # Linearize the drag implicitly over one 20 ms force interval.
        k = 0.5 * 1.2 * 1.15 * WIDTH * PITCH * abs(speed)
        force = -speed * k / (1 + 0.02 * k * COUNT / MASS)
        for i, bid in enumerate(self.ids):
            mj.mj_applyFT(
                m, d, normals[i] * force[i], np.zeros(3), p[i], bid, d.qfrc_applied
            )

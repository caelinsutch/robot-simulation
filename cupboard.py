"""Upper cupboard inventory. Body origins are at the centre of each piece."""

from functools import lru_cache
from xml.etree.ElementTree import SubElement

import numpy as np

import ceramic_contact
import tableware

# Cabinet number, shelf, offset across shelf, setback, diameter, height.
# Setbacks are measured from the front of the shelf at 2.568 m.
TINS = (
    (0, 0, -0.146, 0.121, 0.115, 0.18, "Oats", "ROLLED", "#994632"),
    (0, 0, 0.004, 0.153, 0.11, 0.152, "Cocoa", "DARK", "#422b24"),
    (0, 0, 0.146, 0.113, 0.095, 0.135, "Coffee", "MEDIUM ROAST", "#32524c"),
    (0, 1, -0.107, 0.19, 0.15, 0.205, "Flour", "BREAD", "#365772"),
    (0, 1, 0.08, 0.166, 0.135, 0.18, "Sugar", "CANE", "#8c543b"),
    (1, 1, -0.151, 0.114, 0.093, 0.113, "Sencha", "GREEN TEA", "#51694a"),
    (1, 1, -0.022, 0.149, 0.094, 0.125, "Assam", "BLACK TEA", "#853b29"),
    (1, 1, 0.133, 0.127, 0.093, 0.113, "Mint", "HERBAL", "#275854"),
    (2, 2, 0.096, 0.171, 0.129, 0.167, "Biscotti", "ALMOND", "#903e24"),
    (3, 1, -0.128, 0.127, 0.114, 0.151, "Cacao", "NIBS", "#5b3a2d"),
    (3, 1, 0.047, 0.159, 0.13, 0.184, "Granola", "TOASTED", "#b76e25"),
)
# Heavy stacks down low. Paired mugs have space to rotate independently.
STACKS = ((2, 0, -0.123, 4), (2, 0, 0.120, 3), (3, 0, 0.093, 3))
MUGS = (
    (1, 0, -0.154),
    (1, 0, 0),
    (1, 0, 0.154),
    (2, 1, -0.148),
    (2, 1, 0.015),
    (2, 1, 0.17),
    (3, 0, -0.124),
)
SHELVES = (1.644, 1.931, 2.216)


def layout(level, seed):
    u = np.random.default_rng([seed, 5907]).uniform
    spread = {"tidy": 0.0, "slight": 0.5, "busy": 1.0}[level]

    def place(name, slot, shelf, x, y, z, yaw):
        a = yaw * 0.5
        return (
            name,
            np.array(
                [
                    -1.48 + 0.56 * slot + x,
                    2.568 + y,
                    SHELVES[shelf] + z + 0.00015,
                    np.cos(a),
                    0,
                    0,
                    np.sin(a),
                ]
            ),
        )

    # A tin was taken down for a drink. Keep this stream independent of the
    # shelf jitter and the rest of the apartment.
    rng = np.random.default_rng([seed, 438])
    opened = int(rng.choice((2, 5, 7, 9))) if rng.random() < 0.74 * spread else None
    caps = []
    for i, (slot, shelf, x, y, _, h, *_) in enumerate(TINS):
        name, pose = place(
            f"tin{i}",
            slot,
            shelf,
            x + spread * u(-0.009, 0.009),
            y + spread * u(-0.028, 0.042),
            h / 2,
            u(-0.86, 0.86) * spread,
        )
        cap = pose.copy()
        cap[2] += h / 2 - CAP_HALF + CLEARANCE
        if i == opened:
            a = rng.uniform(-0.25, 0.25)
            pose[:] = [
                -0.607 + rng.uniform(-0.03, 0.03),
                rng.uniform(2.31, 2.37),
                0.94015 + h / 2,
                np.cos(a),
                0,
                0,
                np.sin(a),
            ]
            a = rng.uniform(-1.4, 1.4)
            cap[:] = [
                rng.uniform(-0.448, -0.372),
                rng.uniform(2.298, 2.395),
                0.94015 + CAP_HALF,
                np.cos(a),
                0,
                0,
                np.sin(a),
            ]
        caps.append((f"cap{i}", cap))
        yield name, pose
    for i, (slot, shelf, x) in enumerate(MUGS):
        yield place(
            f"stored_mug{i}",
            slot,
            shelf,
            x + spread * u(-0.009, 0.009),
            0.126 + spread * u(-0.026, 0.071),
            0.044 * 1.04,
            0.28 + u(-0.81, 1.08) * spread,
        )
    i = 0
    for slot, shelf, x, count in STACKS:
        y = 0.151 + spread * u(-0.023, 0.034)
        for j in range(count):
            yield place(
                f"stored_plate{i}",
                slot,
                shelf,
                x + spread * u(-0.004, 0.004),
                y + spread * u(-0.004, 0.004),
                0.0069 + 0.01385 * j,
                u(-3, 3) * spread,
            )
            i += 1
    yield from caps


# The closure overlaps a narrowed neck. The food stays under a peel seal.
CAP_HALF = 0.0075
SEAL = 0.022
NECK = 0.003
CLEARANCE = 0.00012


def closure(assets, body, i, lid, collider, xyz):
    d, h = TINS[i][4:6]
    r = d / 2
    if lid:
        # Rolled skirt surrounds the neck. The underside of the disk seats on the bead.
        collider(
            body,
            "cylinder",
            (0, 0, CAP_HALF - NECK / 2),
            (r - 0.0005, NECK / 2),
            0.019,
            solref=".004 1",
        )
        sections = [
            (-CAP_HALF, r - 0.0014, r),
            (CAP_HALF - NECK, r - 0.0014, r - 0.0004),
        ]
        mass = 0.012
    else:
        mass = 0.055 + np.pi * r * r * h * 248
        collider(
            body,
            "cylinder",
            (0, 0, -SEAL / 2),
            (r - 0.0016, (h - SEAL) / 2),
            mass * 0.95,
        )
        sections = [
            (h / 2 - SEAL, r - 0.0058, r - 0.0016),
            (h / 2 - 0.017, r - 0.0058, r - 0.0016),
            (h / 2 - 0.0158, r - 0.0058, r - 0.004),
            (h / 2 - NECK, r - 0.0058, r - 0.004),
        ]
        mass *= 0.05
    # Fit the skirt to the inscribed circle. The neck uses the circumscribed
    # circle so relative rotation never closes the radial gap.
    count = 16
    a = np.pi / count
    points = []
    for z, inside, outside in sections:
        for radius in (inside, outside):
            for t in np.linspace(-a, a, 3):
                rad = radius / np.cos(a) if lid and radius == inside else radius
                points.extend((rad * np.cos(t), rad * np.sin(t), z))
    key = body.get("name") + "_rim"
    SubElement(assets, "mesh", name=key, vertex=xyz(points))
    for k in range(count):
        collider(
            body,
            "mesh",
            (0, 0, 0),
            (),
            mass / count,
            mesh=key,
            quat=xyz((np.cos(k * a), 0, 0, np.sin(k * a))),
            solref=".004 1",
            friction=".42 .001 .0001",
        ).attrib.pop("size")


def install(assets, w, props):
    from furnishing import collider, xyz

    for name, pose in layout("tidy", 0):
        b = props[name] = SubElement(w, "body", name=name, pos=xyz(pose[:3]))
        SubElement(b, "freejoint", name="free_" + name)
        offset = 0.0
        if name.startswith(("tin", "cap")):
            i = int(name[3:])
            d, h = TINS[i][4:6]
            lid = name.startswith("cap")
            closure(assets, b, i, lid, collider, xyz)
            # Recess the picking cylinder below the cap's skirt.
            offset = 0.0 if lid else -CAP_HALF
            size = (d / 2, CAP_HALF) if lid else (d / 2 - 0.0016, h / 2 + offset)
        elif name.startswith("stored_mug"):
            ceramic_contact.install(b, assets, 0.044)
            size = 0.044, 0.046
        else:
            ceramic_contact.install(b, assets)
            size = 0.112, 0.007
        # Simple selection proxy. The physics hulls are in group 3.
        SubElement(
            b,
            "geom",
            type="cylinder",
            name="shelf_" + name,
            pos=xyz((0.0, 0.0, offset)),
            size=xyz(size),
            group="2",
            mass="0",
            contype="0",
            conaffinity="0",
            rgba=".8 .78 .72 1",
        )


@lru_cache
def tin(i):
    d, h = TINS[i][4:6]
    r = d * 500
    z = h * 500
    # Rolled foot, narrowed neck, double bead and inner foil seal.
    profile = [
        (0, -z + 2),
        (r - 5, -z + 2),
        (r - 4, -z + 1),
        (r - 3, -z + 0.12),
        (r - 2, -z),
        (r - 1, -z + 0.35),
        (r - 0.6, -z + 1.2),
        (r - 0.8, -z + 2.2),
        (r - 1.6, -z + 3),
        (r - 1.6, -z + 4),
        (r - 1.6, z - 17),
        (r - 1.8, z - 16.6),
        (r - 3.9, z - 15.8),
        (r - 4.35, z - 15.2),
        (r - 4.35, z - 5),
        (r - 4, z - 4.45),
        (r - 4, z - 3.6),
        (r - 4.6, z - 3),
        (r - 5.25, z - 3),
        (r - 5.8, z - 3.5),
        (r - 5.8, z - 4.5),
        (r - 5.45, z - 5),
        (r - 5.45, z - 21.4),
        (r - 6, z - 22),
        (r - 7, z - 22),
        (0, z - 22),
    ]
    v, f = lathe(profile, h, CAP_HALF)
    # The folded liner tab curves away from the seal at its free end.
    t = np.linspace(0, 1, 21)[:, None]
    a = np.arange(24) * np.pi / 12
    x = 0.009 * np.sign(np.cos(a)) * abs(np.cos(a)) ** 0.32
    y = -(r - 8) * 0.001 + 0.027 * t + 0.002 * (x / 0.009) ** 2 * (1.0 - 2.0 * t)
    close = 0.00014 * np.sign(np.sin(a)) * abs(np.sin(a)) ** 0.32
    height = (
        h / 2
        + CAP_HALF
        - SEAL
        + 0.00013
        + 0.0014 * np.sin(t * np.pi) ** 2
        + 0.004 * t**5
    )
    shape = np.stack(
        np.broadcast_arrays(x, y, height - close + 0.00065 * x / 0.009 * t), axis=-1
    )
    strip, faces = tableware.grid(
        shape, np.broadcast_to([0.0, -3.0], (*shape.shape[:2], 2))
    )
    return np.vstack([v, strip]), np.vstack([f, faces + len(v)])


@lru_cache
def cap(i):
    r = TINS[i][4] * 500
    z = CAP_HALF * 1000
    profile = [
        (0, z - 2.65),
        (r - 8, z - 2.65),
        (r - 6, z - 2.65),
        (r - 5, z - 2.5),
        (r - 3.4, z - 1.55),
        (r - 2.4, z - 1.45),
        (r - 1.4, z - 2.1),
        (r - 1.35, z - 12.9),
        (r - 1.6, z - 13.9),
        (r - 1.4, z - 14.55),
        (r - 0.8, z - 14.9),
        (r, z - 14.2),
        (r, z - 13.4),
        (r - 0.5, z - 12.7),
        (r - 0.5, z - 2),
        (r - 0.85, z - 1),
        (r - 2, z),
        (r - 3, z),
        (r - 4, z - 0.8),
        (r - 5, z - 1.7),
        (r - 6, z - 1.9),
        (r - 8, z - 1.9),
        (0, z - 1.9),
    ]
    return lathe(profile, 2 * CAP_HALF, 0.0, True)


def lathe(profile, h, offset, lid=False):
    radius, depth = np.array(profile).T[:, :, None] * 0.001
    a = np.arange(80) * np.pi / 40
    p = np.stack(
        np.broadcast_arrays(radius * np.sin(a), -radius * np.cos(a), depth), axis=-1
    )
    # Channel two distinguishes bare metal (0), the outer wrapper
    # (distance below top) and foil (negative normalized radial coordinate).
    tags = np.zeros_like(depth)
    if not lid:
        tags[:12] = h * 0.5 - depth[:12]
        tags[-3:] = -2 + radius[-3:] / radius[-3]
    v, f = tableware.grid(
        p,
        np.stack([p[:, :, 2] / h + 0.5, np.broadcast_to(tags, p.shape[:2])], axis=-1),
        True,
    )
    v[:, 2] += offset
    return v, f


def mesh(name):
    if name.startswith("cap"):
        return cap(int(name[3:]))
    if name.startswith("tin"):
        return tin(int(name[3:]))
    if name.startswith("stored_mug"):
        v, f = tableware.mug(0.044)
        v[:, 7] += 6.0  # Dry stock, separate from the two tea mugs.
        return v, f
    return tableware.dish(5 + int(name[-1]))


def label(i):
    from PIL import Image, ImageDraw, ImageFont

    _, _, _, _, d, h, title, kind, ink = TINS[i]
    width = 1536
    height = round(width * h / (np.pi * d))
    paper = "#ebdfbd"
    img = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(img)

    def band(a, b, col):
        draw.rectangle((0, height * a, width, height * b), fill=col)

    def text(x, y, s, scale, col=ink):
        font = ImageFont.load_default(size=round(scale * height))
        draw.text((width * x, height * y), s, font=font, anchor="mm", fill=col)

    band(0.0, 0.23, ink)
    band(0.242, 0.249, ink)
    band(0.73, 1, ink)
    band(0.714, 0.72, ink)
    text(0.5, 0.337, kind, 0.036)
    text(0.5, 0.473, title, 0.132)
    text(0.5, 0.618, f"P A N T R Y    /    {i + 1:02d}", 0.026)
    text(0.5, 0.81, "KEEP DRY", 0.028, paper)
    # Reverse panel and narrow paper overlap.
    for j in range(13):
        y = height * (0.34 + j * 0.022)
        draw.rectangle(
            (width * 0.11, y, width * (0.197 + 0.015 * np.sin(j)), y + height * 0.009),
            fill=ink,
        )
    for j in range(42):
        x = width * 0.815 + j * 3
        draw.rectangle((x, height * 0.412, x + (j % 3), height * 0.594), fill="#342e25")
    draw.line((2, 0, 2, height), fill="#937a58", width=3)
    return img


class Feet:
    """Soft contact visibility for upright goods, including each stacked plate."""

    def __init__(self, m):
        self.ids = [m.body(name).id for name, _ in layout("tidy", 0)]
        self.feet = np.zeros((len(self.ids), 4), "f")
        n = sum(row[-1] for row in STACKS)
        self.radii = np.array(
            [item[4] / 2 - 0.002 for item in TINS]
            + [0.035] * len(MUGS)
            + [0.054] * n
            + [item[4] / 2 for item in TINS]
        )
        self.height = np.array(
            [item[5] / 2 for item in TINS]
            + [0.044 * 1.04] * len(MUGS)
            + [0.0069] * n
            + [CAP_HALF] * len(TINS)
        )

    def update(self, d):
        axes = d.xmat[self.ids, 2::3]
        self.feet[:, :3] = d.xpos[self.ids] - axes * self.height[:, None]
        self.feet[:, 3] = self.radii * np.maximum(axes[:, 2], 0.0) ** 4
        return self.feet.tobytes()

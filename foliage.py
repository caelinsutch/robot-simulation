"""Material maps for the live plants and matching leaf coverage in shadow passes."""

import numpy as np
from PIL import Image

PLANTS = {
    "potted_plant_01_leaves": -14,
    "potted_plant_02_leaves": -15,
    "potted_plant_01_pot": -16,
    "potted_plant_02_pot": -17,
    "potted_plant_04": -18,
}
LEAVES = (-14, -15)


def cutout(img):
    # The glTF declares MASK, but the supplied JPEG flattened leaf colour
    # onto black. Estimate coverage and retain premultiplied RGB for mips.
    value = np.asarray(img).max(axis=2).astype("f")
    coverage = np.clip((value - 12) / 53, 0.0, 1.0)
    img.putalpha(Image.fromarray(np.rint(255 * coverage).astype("uint8")))


def details(assets):
    for key, mode in PLANTS.items():
        root = assets / key[:15] / "textures"
        normal = Image.open(root / f"{key}_nor_gl_1k.jpg").convert("RGB")
        if mode == -18:
            arm = Image.open(root / f"{key}_arm_1k.jpg").convert("RGB")
            ao, rough = arm.split()[:2]
        else:
            rough = Image.open(root / f"{key}_rough_1k.jpg").convert("L")
            ao = Image.new("L", normal.size, 255)
        yield mode, Image.merge("RGBA", (*normal.split()[:2], ao, rough))


class LeafShadow:
    """Bind the matching atlas only while drawing this caster."""

    def __init__(self, program, mesh, atlas):
        self.program, self.mesh, self.atlas = program, mesh, atlas

    def render(self):
        self.atlas.use(10)
        self.program["masked"] = True
        try:
            self.mesh.render()
        finally:
            self.program["masked"] = False

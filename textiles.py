"""Live blanket and stuffed pillow surfaces, driven at the physics tick."""

import ctypes as ct
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / "assets/live"
F = np.float32


def library():
    src = ROOT / "textile.cpp"
    path = ROOT / "outputs/textile.so"
    path.parent.mkdir(exist_ok=True)
    if not path.exists() or path.stat().st_mtime < max(
        src.stat().st_mtime,
        (ROOT / "fringe.h").stat().st_mtime,
        (ROOT / "crumbs.h").stat().st_mtime,
        (ROOT / "rain.h").stat().st_mtime,
        (ROOT / "shallow.h").stat().st_mtime,
        (ROOT / "basin_flow.h").stat().st_mtime,
    ):
        temp = path.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            ["c++", "-std=c++17", "-O3", "-shared", "-fPIC", str(src), "-o", str(temp)],
            check=True,
        )
        temp.replace(path)
    lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    lib.rain_tick.argtypes = [ct.c_int, ct.c_int, ptr, ptr]
    lib.rain_tick.restype = ct.c_int
    lib.basin_flow.argtypes = [ct.c_int, ct.c_int, ct.c_double, ct.c_double] + [ptr] * 6
    lib.basin_flow.restype = None
    lib.fringe_contact.argtypes = [
        ct.c_int,
        ct.c_int,
        ptr,
        ptr,
        ptr,
        ptr,
        ct.c_int,
        ct.c_int,
        ptr,
        ptr,
        ct.c_int,
        ptr,
        ptr,
    ]
    lib.fringe_contact.restype = None
    lib.slosh.argtypes = [ct.c_int, ct.c_double, ct.c_double, ct.c_double] + [ptr] * 6
    lib.slosh.restype = None
    lib.sweep_crumbs.argtypes = [ct.c_int, ptr] * 5 + [ptr]
    lib.sweep_crumbs.restype = None
    lib.solve.argtypes = [
        ct.c_int,
        ptr,
        ptr,
        ct.c_int,
        ptr,
        ct.c_int,
        ptr,
        ptr,
        ct.c_int,
        ptr,
    ]
    lib.solve.argtypes = [
        *lib.solve.argtypes,
        ct.c_float,
        ct.c_int,
        ptr,
        ptr,
        ct.c_int,
        ptr,
        ptr,
        ct.c_int,
        ptr,
        ptr,
        ptr,
    ]
    lib.solve.argtypes = [*lib.solve.argtypes, ct.c_int, ptr, ptr, ptr, ptr, ptr]
    lib.loft.argtypes = [ct.c_int, ptr, ptr, ptr, ct.c_int] + [ptr] * 6
    lib.loft.restype = None
    lib.fitPile.argtypes = [ct.c_int, ptr, ptr, ptr]
    lib.fitPile.restype = None
    lib.fabricShade.argtypes = [ct.c_int, ptr, ptr, ct.c_int, ct.c_int, ptr, ct.c_int, ptr]
    lib.fabricShade.restype = None
    lib.normals.argtypes = [ct.c_int, ptr, ptr, ct.c_int, ptr]
    lib.solve.restype = lib.normals.restype = None
    return lib


def blanket(napkin=False, towel=False):
    # Resample the settled Blender grid without pinning it to the couch.
    p = np.load(ROOT / "assets/throw.npz")["v"].reshape(68, 68, 3)
    n = 21 if towel else 17 if napkin else 47
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    x, y = u * 67, v * 67
    i, j = np.minimum(x.astype(int), 66), np.minimum(y.astype(int), 66)
    a, b = (x - i)[..., None], (y - j)[..., None]
    points = (
        (1 - b) * ((1 - a) * p[j, i] + a * p[j, i + 1])
        + b * ((1 - a) * p[j + 1, i] + a * p[j + 1, i + 1])
    ).reshape(-1, 3)
    grid = np.arange(n * n).reshape(n, n)
    f = grid[:-1, :-1].reshape(-1, 1) + [0, 1, n + 1, 0, n + 1, n]
    bend = 0.095 if towel else 0.07 if napkin else 0.026
    width, lengthwise = (0.148, 0.288) if towel else (1.09, 1.21)
    links = []
    for dx, dy, k in [
        (1, 0, 0.94),
        (0, 1, 0.94),
        (1, 1, 0.48),
        (-1, 1, 0.48),
        (2, 0, bend),
        (0, 2, bend),
    ]:
        r, c = np.indices(grid.shape)
        valid = (c + dx >= 0) & (c + dx < n) & (r + dy < n)
        start = grid[valid]
        length = np.hypot(dx * width, dy * lengthwise) / (n - 1)
        links.append(
            np.c_[
                start,
                start + dx + dy * n,
                np.full(len(start), length),
                np.full(len(start), k),
            ]
        )
    settled = ROOT / "assets/throw_start.npy"
    if towel:
        points = np.c_[
            width * (u.ravel() - 0.5), lengthwise * v.ravel(), np.zeros(n * n)
        ]
    elif napkin:
        points = np.c_[
            0.7 + 0.202 * (u.ravel() - 0.5),
            -0.291 + 0.224 * (v.ravel() - 0.5),
            np.full(n * n, 0.745),
        ]
        for group in links:
            group[:, 2] *= 0.185
    elif settled.exists():
        saved = np.load(settled)
        if saved.shape == points.shape:
            points = saved
    return (
        points,
        grid.ravel(),
        np.c_[u.ravel(), v.ravel()],
        f.reshape(-1, 3),
        np.concatenate(links),
    )


def scan_relief(index, u, v, k):
    """Transfer folds from a scanned panel without inheriting its topology."""
    with (LIVE / f"{index}.msh").open("rb") as f:
        n, _, count, _ = np.fromfile(f, "i", 4)
        points = np.fromfile(f, "f", 3 * n).reshape(-1, 3)
        uv = np.fromfile(f, "f", 2 * count).reshape(-1, 2)
    # Select a single continuous UV island. Mirror it on the reverse panel
    # so that both halves meet at exactly the same texture coordinates.
    origin = np.array([0.249, 0.749 if k == 2 else 0.249])
    coords = origin + np.stack([u, v], axis=-1) * [0.216, 0.216]
    mask = uv[:, 0] < 0.5
    uv, points = uv[mask], points[mask]
    basis = np.linalg.lstsq(np.c_[uv, np.ones(len(uv))], points, rcond=None)[0]
    normal = np.cross(basis[0], basis[1])
    normal /= np.linalg.norm(normal)
    if (
        points.mean(0) - points[np.max(abs(uv - origin), axis=1) > 0.217].mean(0)
    ) @ normal < 0:
        normal = -normal
    depth = (points - points.mean(0)) @ normal
    dist = ((coords.reshape(-1, 2)[:, None] - uv) ** 2).sum(2)

    def sample(sigma):
        weights = np.exp(-dist / (2 * sigma**2))
        return ((weights @ depth) / weights.sum(1)).reshape(u.shape)

    # Keep the local relief, discarding the pose and bulk of the scanned filling.
    return coords.reshape(-1, 2), np.clip(sample(0.009) - sample(0.04), -0.019, 0.012)


PILLOW_ORIGINS = (
    (-2.70, -1.327, 0.762),
    (-2.688, 0.348, 0.762),
    (-2.651, 0.85, 0.702),
    (0.7, -0.291, 0.777),
)


def panel_coordinates(grid):
    """Map a rectangular cut to two stuffed faces, matching yarns at the welt."""
    coords = []
    for axis in (2, 1):
        # Measure each yarn along the curved cloth, averaging opposite
        # panels so the print meets at exactly the same point on the cord.
        rows = np.moveaxis(grid, axis, 2)
        lengths = np.linalg.norm(np.diff(rows, axis=2), axis=-1).mean(0)
        pitch = lengths.sum(0)
        pitch *= len(lengths) / pitch.sum()
        # Smooth across neighbouring yarns to avoid baking individual
        # puckers into the print. Retain a common component to limit bias
        # distortion where the short corner rows meet the fuller crown.
        for _ in range(3):
            q = np.pad(lengths, ((1, 1), (0, 0)), mode="edge")
            lengths = 0.25 * (q[:-2] + 2 * q[1:-1] + q[2:])
        lengths = 0.68 * lengths + 0.32 * lengths.mean(0)
        # Balance the row and column totals. Each yarn crosses the full
        # cut, and each strip retains its measured mean physical pitch.
        for _ in range(8):
            lengths /= lengths.sum(1, keepdims=True)
            lengths *= pitch / lengths.sum(0)
        path = np.c_[np.zeros(len(lengths)), lengths.cumsum(1)]
        coords.append(np.moveaxis(path / path[:, -1:], 1, axis - 1))
    return np.stack(coords, axis=-1).reshape(-1, 2)


@lru_cache(maxsize=8)
def pillow(name, flat=False, index=None):
    # Two gently bowed panels share a sewn perimeter. Sample more densely
    # at the rolled edges, where the curvature is highest.
    n = 25
    a, b = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    u = np.sin(a * 1.37) / np.sin(1.37)
    v = np.sin(b * 1.37) / np.sin(1.37)
    k = int(name[-1])
    extent = [
        (0.153, 0.226, 0.216),
        (0.164, 0.204, 0.216),
        (0.191, 0.219, 0.157),
        (0.09, 0.08, 0.035),
    ][k]
    x, y, z = extent
    centre = np.array(PILLOW_ORIGINS[k])
    bulge = np.maximum(0, (1 - u * u) * (1 - v * v)) ** 0.43
    offset = 0.004 * np.sin(15 * u + 4 * v) * np.sin(v * 11) * bulge
    edge = np.maximum(abs(u), abs(v))
    y0 = y * u * (1 - 0.061 * v * v)
    z0 = z * v * (1 - 0.08 * u * u)
    theta = [0.035, 0.05, 0.035, 0][k]
    roll = np.cos(theta)
    tilt = np.sin(theta)
    # Uneven seam tension draws short tapered folds into the two panels.
    tuck = np.zeros_like(u)
    for along, across in ((u, v), (v, -u)):
        for sign in (-1, 1):
            inward = 1 - sign * across
            for j, loc in enumerate((-0.78, -0.43, 0.24, 0.68)):
                phase = 3 * j + sign + 2 * k
                d = along - loc - 0.09 * np.sin(phase) - inward * 0.32 * np.cos(phase)
                tuck += np.exp(
                    -((d / (0.046 + 0.08 * inward)) ** 2) - inward * (4 + np.sin(phase))
                )
    panels = []
    if k != 3:
        tex, relief = scan_relief(index, u, v, k)
        # Corners retain less stuffing and the welt wanders around the perimeter.
        offset += edge**4 * (
            0.008 * np.sin(6 * u + 1.4 * v) + 0.004 * np.sin(7 * v + u)
        )
        y0 *= 1 + 0.016 * np.sin(6 * v + 2 * k)
        z0 *= 1 + 0.024 * np.sin(5 * u + 1.7 * k)
        # A broader lower gusset keeps the cover in contact over the
        # load-bearing area instead of tapering to a knife-edge underneath.
        lower = np.maximum(-v, 0.0)
        z0 -= 0.046 * lower**3 * (1.0 - lower**6) * (1.0 - u**4)
        # Keep the fuller left insert. Lower the other two crowns without
        # moving the sewn perimeter or narrowing the side grips.
        crown = (0.0, 0.038, 0.044)[k]
        bulge *= 1 - (crown / x) * bulge**3
        for side in (1, -1):
            depth = (
                (x - 0.033 * tuck + 1.75 * relief) * bulge * side + offset - 0.132 * z0
            )
            wrinkle = 0.003 * np.sin(29 * u + 3 * v) * edge**4
            panels.append(
                np.stack(
                    [depth, y0 * roll - z0 * tilt, z0 * roll + y0 * tilt + wrinkle],
                    axis=-1,
                ).reshape(-1, 3)
                + centre
            )
    else:
        # Small quilted pillow with a raised central tuck in the upper panel.
        tex = np.c_[0.249 + 0.207 * u.ravel(), 0.749 + 0.206 * v.ravel()]
        for side in (1, -1):
            ridge = (
                0.014 * np.exp(-((u / 0.108) ** 2 + (v / 0.18) ** 2))
                if side == 1 and not flat
                else 0
            )
            panels.append(
                np.stack(
                    [
                        x * u * (1 - 0.06 * v * v),
                        y * v * (1 - 0.07 * u * u),
                        side * (z - 0.008 * tuck) * bulge + ridge,
                    ],
                    axis=-1,
                ).reshape(-1, 3)
                + centre
            )
    points, ids = np.unique(np.vstack(panels).round(6), axis=0, return_inverse=True)
    g = np.arange(n * n).reshape(n, n)
    f = (g[:-1, :-1].reshape(-1, 1) + [0, 1, n + 1, 0, n + 1, n]).reshape(-1, 3)
    faces = np.vstack([f, f[:, ::-1] + n * n])
    unit = panel_coordinates(points[ids].reshape(2, n, n, 3))
    tex = tex.min(0) + unit * np.ptp(tex, axis=0)
    uv = np.tile(tex, (2, 1))
    tri = ids[faces]
    edges = np.unique(
        np.sort(np.vstack([tri[:, [0, 1]], tri[:, [0, 2]], tri[:, [1, 2]]]), axis=1),
        axis=0,
    )
    dist = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    return points, ids, uv, faces, np.c_[edges, dist, np.full(len(edges), 0.31)]


class Textile:
    def __init__(self, lib, index, name, m, flat=False):
        self.lib = lib
        self.name = name
        self.body = m.body(name).id if name.startswith("pillow") else 0
        self.skin = 0.0012 if self.body else 0.0036 if name == "napkin" else 0.0075
        self.mass = (
            m.body_subtreemass[self.body]
            if self.body
            else (0.035 if name == "napkin" else 0.82)
        )
        self.hemmed = name in ("napkin", "towel")
        if name == "towel":
            self.mass = 0.052
            self.skin = 0.00265
        self.dry_mass = self.mass
        self.reaction = np.zeros(3, F)
        p, self.ids, uv, faces, links = (
            pillow(name, flat, index)
            if self.body
            else blanket(name == "napkin", name == "towel")
        )
        origin = PILLOW_ORIGINS[int(name[-1])] if self.body else m.body_pos[self.body]
        self.rest = np.ascontiguousarray(p - origin, F)
        if self.body:
            self.cells = np.array([m.body(f"stuff{name[-1]}_{i}").id for i in range(8)])
            centres = m.body_pos[self.cells]
            self.fill_ids = m.body_geomadr[self.cells]
            self.fill_sizes = m.geom_size[self.fill_ids]
            self.hulls = None
            mesh_ids = m.geom_dataid[self.fill_ids]
            if (m.geom_type[self.fill_ids] == mj.mjtGeom.mjGEOM_MESH).all():
                self.hulls = tuple(
                    m.mesh_vert[start : start + count]
                    for start, count in zip(
                        m.mesh_vertadr[mesh_ids], m.mesh_vertnum[mesh_ids], strict=True
                    )
                )
            offset = self.rest[:, None, :] - centres
            self.weights = np.exp(
                -np.sum((offset / (0.055 if name == "pillow3" else 0.18)) ** 2, axis=2)
            )
            self.weights /= self.weights.sum(1, keepdims=True)
            self.base = self.rest - self.weights @ centres
            self.half_height = centres[4, 2]
            # Wrinkles deepen under vertical strain, attenuating at the sewn edge.
            x, y, z = self.rest.T
            self.folds = (
                np.tanh(x / 0.06)
                * np.sin(54 * z + 2 * np.sin(15 * y + 9 * z) + 9 * y)
                * np.exp(-(((abs(z) - 0.10) / 0.063) ** 2))
            ).astype(F)
        self.faces = np.ascontiguousarray(faces, "i")
        self.tri = np.ascontiguousarray(self.ids[faces], "i")
        self.links = np.ascontiguousarray(links, F)
        self.pairs = np.empty((0, 2), dtype="i")
        if self.body:
            front, back = self.ids.reshape(2, -1)
            self.pairs = np.ascontiguousarray(
                np.column_stack((front, back))[front != back], "i"
            )
        if self.body:
            # At the two off-diagonal corners the default split connects
            # three seam nodes on both panels. Those coincident triangles
            # cancel the corner normals. Turn the render diagonal toward
            # the inside of each face and retain the solver's original links.
            n = int(np.sqrt(len(front)))
            faces = faces.copy()
            quads = faces.reshape(2, n - 1, n - 1, 2, 3)
            for row, col in ((0, n - 2), (n - 2, 0)):
                a = row * n + col
                split = a + np.array([[0, 1, n], [1, n + 1, n]])
                quads[0, row, col] = split
                quads[1, row, col] = split[:, ::-1] + n * n
            self.panel_tri = np.ascontiguousarray(self.ids[faces], "i")
            # Split each rendered triangle into four. Both panels sample the
            # same physical seam positions and normals, including midpoints.
            edge_pairs = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
            ends, inv = np.unique(
                np.sort(edge_pairs, axis=1), axis=0, return_inverse=True
            )
            self.midpoints = self.ids[ends].T.copy()
            self.panel_edges = ends
            a, b, c = faces.T
            ab, bc, ca = inv.reshape(-1, 3).T + len(uv)
            self.faces = np.ascontiguousarray(
                np.vstack(
                    [
                        np.c_[a, ab, ca],
                        np.c_[ab, b, bc],
                        np.c_[ca, bc, c],
                        np.c_[ab, bc, ca],
                    ]
                ),
                "i",
            )
            uv = np.vstack([uv, uv[ends].mean(axis=1)])
        else:
            # Interpolate between adjacent nodes using Catmull-Rom midpoints.
            n = int(np.sqrt(len(p)))
            w = 2 * n - 1
            u, v = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, w))
            uv = np.c_[u.ravel(), v.ravel()]
            grid = np.arange(w * w).reshape(w, w)
            faces = grid[:-1, :-1].reshape(-1, 1) + [0, 1, w + 1, 0, w + 1, w]
            self.faces = np.ascontiguousarray(faces.reshape(-1, 3), "i")
            self.n = n
            if self.hemmed or name == "throw":
                # Two plies meet in a continuous semicircular rolled hem.
                # Keep the midpoint grid for normals and collision queries.
                count = len(uv)
                self.sheet_faces = self.faces
                border = np.r_[
                    grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]
                ]
                self.border = border
                rings = 2 * count + np.arange(3 * len(border)).reshape(3, -1)
                shell = [self.faces, self.faces[:, ::-1] + count]
                start = border
                for end in [*rings, border + count]:
                    a, b = start, np.roll(start, -1)
                    c, d = end, np.roll(end, -1)
                    shell.extend((np.c_[a, c, d], np.c_[a, d, b]))
                    start = end
                self.faces = np.ascontiguousarray(np.vstack(shell), "i")
                self.ply = np.where(
                    np.minimum(uv, 1 - uv).min(1) < 0.02, 0.0018, 0.00084
                ).astype(F)[:, None]
                if name == "throw":
                    # Stay inside the 11.1 mm self-contact distance. The
                    # rolled selvedge is slightly fuller than the panels.
                    edge = np.minimum(uv, 1 - uv).min(1)
                    self.ply = (0.0045 + 0.0008 * np.exp(-edge * 140)).astype(F)[
                        :, None
                    ]
                self.shell_count = 2 * count + 3 * len(border)
                uv = np.vstack([uv, uv, *([uv[border]] * 3)])
        self.vbo = np.zeros((len(uv), 8), F)
        self.vbo[:, 6:] = uv
        self.norm = np.empty_like(self.rest) if self.body else np.empty((len(uv), 3), F)
        if self.body:
            from cover_strain import CoverStrain
            from welt import Welt

            self.welt = Welt(self)
            self.strain = CoverStrain(self)
            if name != "pillow3":
                self.strain.cut_gathers(self)
            # Solver nodes on both panels share one sewn edge. Account
            # for the cord projection when resolving obstacle contacts.
            self.clearance = np.full(len(self.rest), self.skin, F)
            self.clearance[self.ids[self.welt.path[::2]]] = self.welt.projection
        self.fringe = None
        if self.name == "throw":
            from throw_fringe import Fringe

            self.fringe = Fringe(self.n, lib, self.tri)
            self.vbo, self.faces = self.fringe.attach(self.vbo, self.faces)
        self.local = np.empty_like(self.rest)
        self.target = np.zeros(3, F)
        self.reset(m)

    def reset(self, m):
        self.reactions = None
        self.fold_load = None
        self.mass = self.dry_mass
        self.node_mass = None
        self.curvature = None
        self.pressed = self.bend_start = self.held_bend = None
        self.lasting_bend = self.recovering_bend = None
        self.p = np.ascontiguousarray(self.rest + m.body_pos[self.body], F)
        self.prev = self.p.copy()
        if self.fringe:
            self.fringe.reset(self.p)
        self.grab = -1
        self.patch = None
        self.enabled = not self.hemmed
        self.sleep = None
        self.reaction[:] = 0

    def press(self, level, seed):
        """Set signed rest curvatures, without pinning any point to world space."""
        rng = np.random.default_rng([seed, 1931])
        a = {"tidy": 0.0028, "slight": 0.006, "busy": 0.010}[level]
        u = np.linspace(-1.0, 1.0, self.n)
        x, y = np.meshgrid(u, u)
        phase = rng.uniform(0, 2 * np.pi, 4)
        skew = 0.006 if level == "tidy" else rng.uniform(-0.048, 0.048)
        ridge = x + skew * y + 0.016 * np.sin(y * 6 + phase[0])
        cross = y + 0.043 * np.sin(x * 3 + phase[1])
        z = a * (
            (0.8 + 0.18 * np.sin(4 * y + phase[2])) * np.exp(-((ridge / 0.134) ** 2))
            + (0.52 + 0.14 * np.cos(7 * x)) * np.exp(-((cross / 0.144) ** 2))
        )
        # Hem puckering and a diagonal crease where a corner was turned.
        z += (
            a
            * 0.24
            * (x**8 * np.cos(y * 14 + phase[0]) + y**8 * np.sin(x * 13 + phase[1]))
        )
        if level != "tidy":
            corner = x * rng.choice([-1, 1]) + y * rng.choice([-1, 1])
            z += a * (
                0.55 * np.exp(-(((corner - 1.43) / 0.15) ** 2))
                + 1.3 * np.clip((corner - 1.71) / 0.29, 0, 1) ** 2
            )
            z += a * 0.23 * np.sin(x * 8 + y * 4 + phase[3]) * np.cos(y * 8 + phase[1])
        curvature = np.zeros((*z.shape, 2), F)
        curvature[:, 1:-1, 0] = -np.diff(z, 2, axis=1)
        curvature[1:-1, :, 1] = -np.diff(z, 2, axis=0)
        self.curvature = curvature
        self.p[:, 2] += z.ravel() - z.min()
        self.prev[:] = self.p

    def turn_corner(self, level, layout):
        """Roll a loose corner back around an oblique crease before settling."""
        rng = np.random.default_rng([layout, 2721])
        if rng.random() < {"tidy": 1, "slight": 0.78, "busy": 0.32}[level]:
            return
        angle = rng.uniform(0.43, 1.14)
        direction = np.array([np.cos(angle), np.sin(angle)]) * rng.choice([-1, 1], 2)
        depth = rng.uniform(0.061, 0.092) if level == "busy" else rng.uniform(0.045, 0.062)
        radius = rng.uniform(0.0095, 0.0115)
        # Rest the returning tip near the first ply. Avoid a steep hook
        # on small folds where little fabric extends beyond the arc.
        tail_length = max(0.025, depth - np.pi * radius)
        limit = np.pi + np.arctan((2 * radius - 0.010) / tail_length)
        along = self.p[:, :2] @ direction
        distance = along.max() - along
        arc = np.maximum(0, depth - distance)
        theta = np.minimum(arc / radius, limit)
        tail = arc - theta * radius
        # Unroll the material distance along a cylinder then continue along
        # the final tangent. Keep the pressed texture away from the bend.
        run = radius * np.sin(theta) + tail * np.cos(theta)
        lift = radius * (1 - np.cos(theta)) + tail * np.sin(theta)
        self.p[:, :2] += (run - arc)[:, None] * direction
        # Iron out the older ridges under both plies so the initial
        # geometry does not cross before the contact solver starts.
        blend = np.clip((2 * depth + 0.012 - distance) / 0.033, 0, 1)
        blend = blend**2 * (3 - 2 * blend)
        self.p[:, 2] += lift + blend * (np.median(self.p[:, 2]) - self.p[:, 2])
        self.curvature[:] = self.yarn_bend()
        self.prev[:] = self.p

    def drape(self, seed, busy, left, right):
        """Place a doubled dish towel over the rounded path of the counter lip."""
        self.enabled = True
        rng = np.random.default_rng([seed, 9234])
        u = rng.uniform
        x, y = self.rest[:, :2].T.astype(float)
        phase = u(-np.pi, np.pi, 4)
        # Vary the edge angle within the free space between plates and cup.
        room = max(0.0, right - left - 0.148)
        skew = u(-1, 1) * min(room / 0.38, 0.24 if busy else 0.1)
        shift = 0.5 * (left + right) + u(-0.2, 0.2) * max(0, room - 0.288 * abs(skew))
        drop = u(0.065, 0.092) if busy else u(0.039, 0.062)
        along = y - drop + skew * x
        # Shorten projected width where fabric gathers. This leaves slack
        # for the raised fold instead of stretching the yarns to form it.
        gather = (0.24 if busy else 0.12) * (0.78 + 0.22 * np.sin(y * 16 + phase[1]))
        across = x * (1 - gather) - skew * (y - 0.144)
        h = (0.013 if busy else 0.007) * (
            np.exp(-(((x - 0.009 * np.sin(17 * y + phase[0])) / 0.017) ** 2))
            + 0.62
            * np.exp(-(((x + 0.046 + 0.007 * np.sin(y * 25 + phase[1])) / 0.012) ** 2))
            + 0.34 * np.cos(x * 104 + y * 24 + phase[2])
            + 0.23 * np.sin(x * 187 - y * 12 + phase[3])
        )
        ridge = x - u(-0.024, 0.024) - 0.016 * np.sin(y * 15 + phase[1])
        h += (
            (0.026 if busy else 0.012)
            * np.exp(-((ridge / 0.014) ** 2))
            * (0.64 + 0.36 * np.cos(y * 22 + phase[2]))
        )
        h = h.reshape(self.n, self.n)
        # Store the puckers in material coordinates, leaving the edge bend free.
        self.curvature = np.zeros((*h.shape, 2), F)
        self.curvature[:, 1:-1, 0] = -np.diff(h, 2, axis=1)
        self.curvature[1:-1, :, 1] = -np.diff(h, 2, axis=0)
        h = h.ravel() - h.min()
        radius = 0.017
        theta = np.clip(-along / radius, 0, np.pi / 2)
        self.p[:, 0] = shift + across
        self.p[:, 1] = (
            2.22 + radius - 0.006 + np.maximum(along, 0) - (radius + h) * np.sin(theta)
        )
        self.p[:, 2] = (
            0.946
            - radius
            + (radius + h) * np.cos(theta)
            + np.minimum(0, along + radius * np.pi / 2)
        )
        self.prev[:] = self.p

    def filling_bottom(self, d):
        """World-space support point, including MuJoCo mesh recentering."""
        heights = d.geom_xpos[self.fill_ids, 2]
        vertical = d.geom_xmat[self.fill_ids, 6:9]
        if self.hulls is None:
            return (heights - (abs(vertical) * self.fill_sizes).sum(1)).min()
        return min(
            z + (hull @ up).min()
            for z, hull, up in zip(heights, self.hulls, vertical, strict=True)
        )

    def draw(self):
        def refine(grid):
            ext = np.pad(grid, ((1, 1), (0, 0), (0, 0)), mode="edge")
            out = np.empty((len(grid) * 2 - 1, *grid.shape[1:]), F)
            out[::2] = grid
            out[1::2] = (9 * (grid[1:] + grid[:-1]) - ext[:-3] - ext[3:]) / 16
            return out

        if self.body:
            vertices = self.p
            tri = self.panel_tri
        else:
            grid = refine(self.p.reshape(self.n, self.n, 3))
            vertices = np.ascontiguousarray(
                refine(grid.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(-1, 3)
            )
            tri = self.sheet_faces if self.hemmed or self.fringe else self.faces
            self.depth = self.ply.copy()
            if self.fringe:
                self.lib.fitPile(
                    self.n,
                    self.p.ctypes.data,
                    vertices.ctypes.data,
                    self.depth.ctypes.data,
                )
                # Round the centreline across sharp creases so the opposing
                # surfaces can turn without inverting the inside layer.
                surface = vertices.reshape(2 * self.n - 1, 2 * self.n - 1, 3)
                for _ in range(3):
                    pad = np.pad(surface, ((1, 1), (1, 1), (0, 0)), mode="edge")
                    smooth = (
                        pad[1:-1, :-2] + pad[1:-1, 2:] + pad[:-2, 1:-1] + pad[2:, 1:-1]
                    ) * 0.25
                    surface[:, :-1] += 0.55 * (smooth[:, :-1] - surface[:, :-1])
        self.lib.normals(
            len(vertices),
            vertices.ctypes.data,
            self.norm.ctypes.data,
            len(tri),
            tri.ctypes.data,
        )
        if self.body:
            split = len(self.ids)
            self.vbo[:split, :3] = vertices[self.ids]
            self.vbo[:split, 3:6] = self.norm[self.ids]
            i, j = self.midpoints
            a, b = vertices[i], vertices[j]
            n, m = self.norm[i], self.norm[j]
            # Cubic Hermite midpoint with edge tangents projected into each
            # endpoint's tangent plane. Limit overshoot near tight pinches.
            edge = b - a

            def project(normal):
                return normal * np.einsum("ij,ij->i", edge, normal)[:, None]

            cap = 0.00055 if self.name == "pillow3" else 0.0015
            self.vbo[split : self.welt.start, :3] = (a + b) * 0.5 + np.clip(
                (project(m) - project(n)) * 0.125, -cap, cap
            )
            normal = n + m
            self.vbo[split : self.welt.start, 3:6] = normal / np.maximum(
                np.linalg.norm(normal, axis=1, keepdims=True), 1e-8
            )
            self.strain.sample(self.p)
            if self.name != "pillow3":
                self.strain.gather(self)
            self.welt.update(self.vbo)
        else:
            m = len(vertices)
            normal = self.norm[:m]
            offset = normal * self.depth
            self.vbo[:m, :3] = vertices + offset
            self.vbo[:m, 3:6] = normal
            self.vbo[m : 2 * m, :3] = vertices - offset
            self.vbo[m : 2 * m, 3:6] = -normal
            ring = vertices[self.border]
            up = normal[self.border]
            tangent = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
            out = np.cross(tangent, up)
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
            side = self.vbo[2 * m : self.shell_count].reshape(3, len(ring), 8)
            side[0, :, 3:6] = (up + out) * 0.70710678
            side[1, :, 3:6] = out
            side[2, :, 3:6] = (out - up) * 0.70710678
            side[:, :, :3] = ring + self.depth[self.border] * side[:, :, 3:6]
            if self.fringe:
                self.vbo[self.fringe.start:] = self.fringe.draw(self.p)
        return self.vbo

    def yarn_bend(self):
        """Signed second difference in the same moving frame as bends() in textile.cpp."""
        p = self.p.reshape(self.n, self.n, 3)
        dy, dx = np.gradient(p, axis=(0, 1))
        normal = np.cross(dx, dy)
        normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-8)
        bend = np.zeros_like(self.curvature)
        for axis in (0, 1):
            mid = (slice(None), slice(1, -1)) if axis else (slice(1, -1), slice(None))
            bend[mid + (1 - axis,)] = -np.einsum(
                "ijk,ijk->ij", np.diff(p, 2, axis=axis), normal[mid]
            )
        return bend

    def crease_step(self):
        # Record only changes made while held. A towel hanging on the counter
        # for a long time must not gradually lock itself around the edge.
        if self.grab < 0:
            self.bend_start = self.held_bend = None
            return
        if self.pressed is None:
            self.pressed = self.curvature.copy()
            self.lasting_bend = self.pressed.astype(float)
            self.pitch = np.ptp(self.rest[:, :2], axis=0) / (self.n - 1)
        if self.bend_start is None:
            self.recovering_bend = None
            self.bend_start = self.yarn_bend()
            self.held_bend = np.zeros_like(self.curvature)
            return
        # Filter rapid changes before applying the yield threshold. Opposing
        # bends can take out an earlier crease. Limit accumulated plastic set.
        bend = self.yarn_bend()
        self.held_bend += 0.16 * (bend - self.bend_start - self.held_bend)
        stress = np.abs(self.held_bend) / self.pitch
        yield_fraction = np.clip((stress - 0.31) / 0.44, 0, 1)
        rate = 0.013
        if self.node_mass is not None:
            water = (self.node_mass * len(self.p) / self.dry_mass - 1) / 1.8
            rate = rate + 0.025 * np.clip(water.reshape(self.n, self.n, 1), 0, 1)
        limit = 0.54 * self.pitch
        # A factory fold can exceed this limit. Allow it to flatten or
        # reverse without letting repeated grabs make it any sharper.
        target = np.clip(
            bend, np.minimum(self.pressed, -limit), np.maximum(self.pressed, limit)
        )
        amount = rate * yield_fraction
        self.curvature += amount * (target - self.curvature)
        # Only part of the new set survives long-term recovery. Update this
        # branch only where the fibres yield, even on repeated grasps.
        lasting = self.pressed + 0.32 * (target - self.pressed)
        self.lasting_bend += amount * (lasting - self.lasting_bend)

    def relax(self, seconds, saturated_seconds=0.0):
        """Advance unloaded rest bends without moving the paused scene."""
        if self.grab >= 0 or self.lasting_bend is None:
            return
        if self.recovering_bend is None:
            self.recovering_bend = self.curvature.astype(float)
        # Illustrative 6 h time constant dry, 1 h at full saturation.
        exposure = (seconds + 5 * saturated_seconds) / 21600
        self.recovering_bend += -np.expm1(-exposure) * (
            self.lasting_bend - self.recovering_bend
        )
        # Accumulate sub-resolution changes in double precision. Wake the
        # mechanical solver only once a rest bend changes by ten microns.
        if np.max(abs(self.curvature - self.recovering_bend)) >= 0.00001:
            self.curvature[:] = self.recovering_bend
            self.sleep = None

    def step(self, d, boxes, extent, body, planes, jaws=None):
        lo = self.p.min(0) - 0.06
        hi = self.p.max(0) + 0.06
        bounds = boxes[:, :3]
        near = ((bounds + extent >= lo) & (bounds - extent <= hi)).all(1)
        fill = None
        if self.body:
            near &= body != self.body
            self.local[:] = (
                self.base @ d.xmat[self.body].reshape(3, 3).T
                + self.weights @ d.xpos[self.cells]
            )
            up = d.xmat[self.body].reshape(3, 3)[:, 2]
            span = (d.xpos[self.cells[4:]] - d.xpos[self.cells[:4]]) @ up
            strain = np.clip(1 - span / (2 * self.half_height), 0, 0.45)
            buckle = self.folds * (self.weights[:, :4] + self.weights[:, 4:]).dot(
                strain
            )
            self.local += (
                0.014 * buckle[:, None] * d.xmat[self.body].reshape(3, 3)[:, 0]
            )
            fill = self.local.ctypes.data
            if jaws is not None:
                # Spread tension through a patch of cover in rest coordinates.
                # Keep local unchanged for the two-way spring force.
                vertices, weights = self.patch
                delta = self.rest - weights @ self.rest[vertices]
                anchor = weights @ self.local[vertices]
                radius2 = np.sum(delta**2, axis=1)
                influence = np.exp(-radius2 / 0.036**2)
                stretched = self.local + influence[:, None] * (self.target - anchor)
                if self.name == "pillow3":
                    # The loaded panel gathers into radial folds. Taper them out
                    # before the seam and keep the opposite panel smooth.
                    pull = self.target - anchor
                    tension = min(1.0, np.linalg.norm(pull) / 0.012)
                    radius = np.sqrt(radius2)
                    angle = np.arctan2(delta[:, 1], delta[:, 0])
                    phase = 7 * angle + 1.6 * np.sin(3 * angle) + radius * 29
                    pleat = np.cos(phase) + 0.45 * np.sin(4 * angle - 32 * radius)
                    panel = np.clip(self.rest[:, 2] / 0.024, 0, 1)
                    band = (1 - influence) * np.exp(-radius2 / 0.055**2) * panel
                    stretched += (0.005 * tension * pleat * band)[:, None] * up
                    # Loosely stuffed corners hang under the suspended mass.
                    edge = np.minimum(
                        1.0,
                        (self.rest[:, 0] / 0.09) ** 4 + (self.rest[:, 1] / 0.08) ** 4,
                    )
                    # Unload the hanging cover gradually over a supported
                    # patch. Keep both panels clear of the worktop at the welt.
                    free = np.ones(len(edge), F)
                    for box in boxes[near & (body == 0)]:
                        axes = box[6:15].reshape(3, 3)
                        if axes[2, 2] < 0.95 or box[4] == 0:
                            continue
                        local = (stretched - box[:3]) @ axes.T
                        gap = local[:, 2] - box[5] - self.clearance
                        outside = (abs(local[:, :2]) - box[3:5]).max(1)
                        above = local[:, 2] >= -self.clearance
                        clearance = np.maximum(gap, outside)
                        free[above] = np.minimum(
                            free[above], np.clip(clearance[above] / 0.025, 0, 1)
                        )
                    free *= free * (3 - 2 * free)
                    stretched[:, 2] -= (
                        0.008
                        * edge
                        * free
                        * (1 - influence)
                        * np.clip(pull[2] / 0.011, 0, 1)
                    )
                fill = stretched.ctypes.data
        rows = np.flatnonzero(near)
        active = boxes[rows]
        jaw_count = 0
        if getattr(self, "support_last", False) or jaws is not None:
            # Resolve rigid supports last so a closing finger cannot push fabric through the table.
            order = (body[near] == 0).astype(int)
            if jaws is not None:
                order[np.isin(body[near], jaws)] = -1
                jaw_count = int((order < 0).sum())
            rows = rows[np.argsort(order, kind="stable")]
            active = boxes[rows]
        state = np.vstack([active, boxes[body == self.body]]) if self.body else active
        if (
            self.grab < 0
            and self.sleep is not None
            and self.sleep.shape == state.shape
            and np.max(abs(state - self.sleep), initial=0) < 0.0005
        ):
            return
        if self.hemmed and self.curvature is not None:
            self.crease_step()
        reactions = np.zeros((len(rows), 6), F) if self.name == "throw" else None
        self.lib.solve(
            len(self.p),
            self.p.ctypes.data,
            self.prev.ctypes.data,
            len(self.links),
            self.links.ctypes.data,
            len(active),
            active.ctypes.data,
            fill,
            self.grab,
            self.target.ctypes.data,
            self.skin,
            len(self.tri),
            self.tri.ctypes.data,
            self.reaction.ctypes.data,
            jaw_count,
            self.patch[0].ctypes.data if self.patch else None,
            self.patch[1].ctypes.data if self.patch else None,
            len(self.pairs),
            self.pairs.ctypes.data,
            planes.ctypes.data,
            self.node_mass.ctypes.data if self.node_mass is not None else None,
            self.n if self.curvature is not None else 0,
            self.curvature.ctypes.data if self.curvature is not None else None,
            self.clearance.ctypes.data if self.body else None,
            reactions.ctypes.data if reactions is not None else None,
            self.fold_load.ctypes.data if self.fold_load is not None else None,
            self.rest.ctypes.data if self.hemmed and self.patch else None,
        )
        if reactions is not None:
            # Four 5 ms projections per 20 ms MuJoCo control interval.
            # Each positional correction contributes m * dx / dt momentum.
            reactions *= (self.mass / len(self.p)) / (0.005 * 0.020)
            self.reactions = rows, active[:, :3].copy(), reactions

        if self.grab >= 0 and not self.body:
            # The native solver returns kg m when particle masses are supplied
            # and metres for uniform sheets. Convert impulse to mean newtons.
            factor = 1.0 if self.node_mass is not None else self.mass / len(self.p)
            self.reaction *= factor / (0.005 * 0.020)
        self.sleep = (
            state
            if self.grab < 0
            and np.mean((self.p - self.prev) ** 2) < 2.5e-9
            and np.max(abs(self.p - self.prev)) < 0.002
            else None
        )

    def intersection(self, eye, ray):
        a, b, c = self.p[self.tri].transpose(1, 0, 2)
        h = np.cross(ray, c - a)

        def dot(x, y):
            return (x * y).sum(axis=1)

        det = dot(b - a, h)
        inv = 1 / np.where(abs(det) > 1e-10, det, np.inf)
        u = inv * dot(eye - a, h)
        q = np.cross(eye - a, b - a)
        v = inv * dot(ray, q)
        dist = inv * dot(c - a, q)
        dist[(dist <= 0) | (u < 0) | (v < 0) | (u + v > 1)] = np.inf
        i = dist.argmin()
        return dist[i], self.tri[i], np.array([1 - u[i] - v[i], u[i], v[i]])

    def hit(self, eye, ray):
        if not self.enabled:
            return np.inf, -1
        t, ids, w = self.intersection(eye, ray)
        return t, ids[np.argmax(w)]


class ThrowSupport(NamedTuple):
    points: np.ndarray
    cells: np.ndarray
    rows: np.ndarray
    initial: np.ndarray
    mask: np.ndarray
    yarn: np.ndarray


class Fabrics:
    def __init__(self, m, flat=False):
        lib = library()
        self.items = {
            name: Textile(lib, i, name, m)
            for i, name in enumerate(json.loads((LIVE / "owners.json").read_text()))
            if name == "throw" or name.startswith("pillow")
        }
        if mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "pillow3") >= 0:
            self.items["pillow3"] = Textile(lib, None, "pillow3", m, flat)
        self.items["napkin"] = Textile(lib, None, "napkin", m)
        self.items["towel"] = Textile(lib, None, "towel", m)
        from pinch import Pinch

        self.pinch = Pinch(m)
        # Include oriented bounds for the robot's mesh links and capsules.
        self.idx = np.flatnonzero(
            (m.geom_type != mj.mjtGeom.mjGEOM_PLANE)
            & ((m.geom_contype | m.geom_conaffinity) > 0)
        )
        if self.pinch.kind == "so101":
            # Use the explicit jaw boxes and spheres. Mesh bounds fill the curved jaw opening.
            fingers = m.geom_bodyid[self.pinch.tips[0]]
            self.idx = self.idx[
                ~(
                    np.isin(m.geom_bodyid[self.idx], fingers)
                    & (m.geom_type[self.idx] == mj.mjtGeom.mjGEOM_MESH)
                )
            ]
        self.seat_start = int(m.jnt_dofadr[m.joint("seat0_0_0").id])
        self.seat_q = m.joint("seat0_0_0").qposadr[0]
        self.fill_rows = np.searchsorted(self.idx, np.hstack([self.items[f"pillow{k}"].fill_ids for k in range(3)]))
        self.body = m.geom_bodyid[self.idx].copy()
        self.table = int(np.searchsorted(self.idx, m.geom("worktop").id))
        for piece in self.items.values():
            if piece.body:
                self.body[np.isin(self.body, piece.cells)] = piece.body
        self.boxes = np.zeros((len(self.idx), 17), F)
        self.offset = m.geom_aabb[self.idx, :3]
        self.boxes[:, 3:6] = m.geom_aabb[self.idx, 3:]
        self.sphere = m.geom_type[self.idx] == mj.mjtGeom.mjGEOM_SPHERE
        self.boxes[self.sphere, 4:6] = 0
        # The contact solver stores local coordinates about the AABB center,
        # not the frame MuJoCo chooses when it recenters an imported mesh.
        planes = []
        cursor = 0
        # The wrist housings carry a load in a two-arm cradle. Use the
        # convex robot collision meshes here too, rather than the bounding
        # boxes that would catch loose cloth away from the wrists.
        hulls = {
            g: hull
            for piece in self.items.values()
            if piece.body and piece.hulls is not None
            for g, hull in zip(piece.fill_ids, piece.hulls, strict=True)
        }
        for g in self.idx:
            if m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
                continue
            mesh = m.geom_dataid[g]
            if m.mesh(mesh).name.startswith(
                ("left_housing_part_", "right_housing_part_", "ware_", "basin_")
            ):
                start = m.mesh_vertadr[mesh]
                hulls[g] = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
        for g, hull in hulls.items():
            row = int(np.searchsorted(self.idx, g))
            assert self.idx[row] == g
            mesh = m.geom_dataid[g]
            first = m.mesh_faceadr[mesh]
            faces = m.mesh_face[first : first + m.mesh_facenum[mesh]]
            v = hull.astype(float) - self.offset[row]
            a, b, c = v[faces].transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            magnitude = np.linalg.norm(normals, axis=1)
            valid = magnitude > 1e-11
            normals = normals[valid] / magnitude[valid, None]
            a = a[valid]
            flip = ((a - v.mean(0)) * normals).sum(1) < 0
            normals[flip] *= -1
            # Skinny facets can lose precision. Use the outermost vertex
            # along each normal so no plane cuts through its own hull.
            distances = (v @ normals.T).max(0)
            planes.append(np.column_stack((normals, distances)))
            self.boxes[row, 15:] = cursor, len(normals)
            cursor += len(normals)
        self.planes = np.ascontiguousarray(
            np.vstack(planes) if planes else np.empty((0, 4)), F
        )

    def reset(self, m):
        self.pinch.reset()
        for piece in self.items.values():
            piece.reset(m)

    def layout(self, robot):
        piece = self.items["napkin"]
        piece.enabled = True
        piece.support_last = robot != "taku"
        if robot != "taku":
            piece.p[:, :2] += [0.152 if robot == "so101" else -0.008, 0.056]
            piece.prev[:] = piece.p

    def press_folds(self, state, pressure):
        t = self.items["throw"]
        t.fold_load = None
        if state is None or not pressure.any():
            return
        # Spread the load along the weave, not between unrelated layers
        # that happen to lie close together in world coordinates.
        n = int(np.sqrt(len(t.p)))
        force = np.zeros(len(t.p), F)
        force[state.mask] = pressure
        grid = force.reshape(n, n)
        for _ in range(2):
            for axis in (0, 1):
                a = np.moveaxis(grid, axis, 0)
                transfer = 0.25 * np.diff(a, axis=0)
                a[:-1] += transfer
                a[1:] -= transfer
        accel = force * (len(t.p) / t.mass)
        # Bound the extra fall in a 5 ms substep to 1.35 mm, below
        # one fifth of the collision skin even during a hard landing.
        t.fold_load = 54 * np.tanh(accel / 54)
        t.sleep = None

    def backed_throw(self, m, d):
        t = self.items["throw"]
        if not t.enabled:
            return None
        x, y, z = t.p.T
        valid = (
            (x >= -2.95)
            & (x <= -2.25)
            & (abs(y + 0.25) < 1.33)
            & (z > 0.465)
            & (z < 0.71)
        )
        if not valid.any():
            return None
        points = t.p[valid]
        lo, hi = points.min(0) - 0.06, points.max(0) + 0.06
        boxes, extent = self.bounds(d)
        rows = self.fill_rows
        near = (
            (boxes[rows, :3] + extent[rows] >= lo)
            & (boxes[rows, :3] - extent[rows] <= hi)
        ).all(1)
        if not near.any():
            return None
        rows = rows[near]
        panel = np.clip(np.rint((points[:, 1] + 1.14) / 0.89), 0, 2)
        col = np.clip(np.floor((points[:, 1] + 1.58 - 0.89 * panel) / 0.176), 0, 4)
        row = np.clip(np.floor((points[:, 0] + 2.95) / 0.175), 0, 3)
        cell = np.asarray(panel * 20 + row * 5 + col, "i")
        initial = d.qpos[self.seat_q : self.seat_q + 60].copy()
        yarn = (points - t.prev[valid]) / 0.005
        return ThrowSupport(points, cell, rows, initial, valid, yarn)

    def support_throw(self, m, d, state):
        points, cell, rows, initial, _, yarn = state
        boxes, _ = self.bounds(d)
        active = boxes[rows]
        velocity = np.zeros((len(rows), 6), "f")
        vel = np.zeros(6)
        bodies = m.geom_bodyid[self.idx[rows]]
        for i, g in enumerate(self.idx[rows]):
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, int(g), vel, 0)
            velocity[i] = vel
        movement = np.asarray(
            np.r_[
                initial - d.qpos[self.seat_q : self.seat_q + 60],
                d.qvel[self.seat_start : self.seat_start + 60],
            ],
            "f",
        )
        result = np.zeros_like(velocity)
        pressure = np.zeros(60 + len(points), "f")
        self.items["throw"].lib.loft(
            len(points),
            points.ctypes.data,
            cell.ctypes.data,
            movement.ctypes.data,
            len(rows),
            active.ctypes.data,
            self.planes.ctypes.data,
            velocity.ctypes.data,
            result.ctypes.data,
            pressure.ctypes.data,
            yarn.ctypes.data,
        )
        d.qfrc_applied[self.seat_start : self.seat_start + 60] += pressure[:60]
        for i in np.flatnonzero(result[:, 2]):
            mj.mj_applyFT(
                m,
                d,
                result[i, :3].astype(float),
                result[i, 3:].astype(float),
                active[i, :3].astype(float),
                int(bodies[i]),
                d.qfrc_applied,
            )
        return pressure[60:]

    def throw_feedback(self, m, d, load, support):
        """Apply the previous cloth tick's reactions to compliant filling."""
        t = self.items["throw"]
        if not t.enabled or t.reactions is None:
            return load, support
        rows, centers, reactions = t.reactions
        bodies = m.geom_bodyid[self.idx[rows]]
        extra = 0.0
        for k in range(3):
            p = self.items[f"pillow{k}"]
            hit = np.flatnonzero((self.body[rows] == p.body) & reactions.any(axis=1))
            if not len(hit):
                continue
            # A deeply trapped particle may project back and forth between
            # the seat and filling. Bound the explicit one-tick impulse.
            total = np.linalg.norm(reactions[hit, :3], axis=1).sum()
            scale = min(1.0, p.mass * 0.32 / (0.02 * max(total, 1e-9)))
            for i in hit:
                force = reactions[i, :3].astype(float) * scale
                torque = reactions[i, 3:].astype(float) * scale
                mj.mj_applyFT(
                    m,
                    d,
                    force,
                    torque,
                    centers[i].astype(float),
                    int(bodies[i]),
                    d.qfrc_applied,
                )
                extra += force[2]
        if not extra or not load.any():
            return load, support
        # A trapped layer pushes down on the seat as it lifts the pillow.
        # Conversely, cloth supported by the pillow unloads the seat.
        panels, points, weights = support
        ratio = max(0.0, 1 + extra / load.sum())
        return load * ratio, (panels, points, weights * ratio)

    def seat_load(self, compression):
        from upholstery_memory import blanket_support

        t = self.items["throw"]
        return blanket_support(t.p, compression, t.grab, t.mass, t.skin)

    def bounds(self, d):
        b = self.boxes
        axes = d.geom_xmat[self.idx].reshape(-1, 3, 3)
        b[:, :3] = d.geom_xpos[self.idx] + np.einsum("ijk,ik->ij", axes, self.offset)
        b[:, 6:15] = axes.transpose(0, 2, 1).reshape(-1, 9)
        extent = np.einsum("ijk,ik->ij", abs(axes), b[:, 3:6])
        extent[self.sphere] = b[self.sphere, 3:4]
        return b, extent

    def settle_fringe(self, d):
        # Start the camera with the light tassels already hanging clear
        # of one another. Keep the cloth and all rigid poses fixed.
        t = self.items["throw"]
        boxes, extent = self.bounds(d)
        for _ in range(24):
            # Dissipate the initial swing from projecting onto the rug.
            t.fringe.prev[:] = 0.5 * (t.fringe.p + t.fringe.prev)
            t.fringe.advance(t.p, boxes, extent, self.planes)
        t.fringe.prev[:] = t.fringe.p

    def settle_napkin(self, d):
        piece = self.items["napkin"]
        b, extent = self.bounds(d)
        support = self.napkin_support(b, piece)
        for _ in range(28):
            piece.step(d, support, extent, self.body, self.planes)
            if piece.sleep is not None:
                break
        piece.prev[:] = piece.p

    def napkin_support(self, boxes, piece):
        # Flat tabletop support follows the turned hem, while the
        # larger contact margin remains on fingers and folded layers.
        contacts = boxes.copy()
        contacts[self.table, 2] -= piece.skin - 0.0018
        return contacts

    def settle_towel(self, d):
        # Start the first RGB observation with the hem already supported.
        # Hold the rigid bodies fixed and leave the task clock untouched.
        t = self.items["towel"]
        if t.enabled:
            b, extent = self.bounds(d)
            for _ in range(18):
                t.step(d, b, extent, self.body, self.planes)
                if t.sleep is not None:
                    break
            t.prev[:] = t.p

    def step(self, d):
        b, extent = self.bounds(d)
        self.pinch.update(d, self.items)
        for piece in self.items.values():
            if piece.enabled:
                jaws = None
                if piece is self.pinch.piece:
                    jaws = self.pinch.m.geom_bodyid[self.pinch.tips[self.pinch.hand]]
                contacts = b
                if piece.name == "napkin":
                    contacts = self.napkin_support(b, piece)
                piece.step(d, contacts, extent, self.body, self.planes, jaws)
                if piece.fringe:
                    piece.fringe.advance(piece.p, b, extent, self.planes)
        self.pinch.feedback(d)

"""Free discharge from a spreading spill. Distances in m, volumes in m³."""

import math

import numpy as np

FILM = 0.0028
# axis, boundary coordinate, outward sign, span along the lip
TABLE = (
    (0, 0.54, -1, -0.78, 0.78),
    (0, 1.28, 1, -0.78, 0.78),
    (1, -0.78, -1, 0.54, 1.28),
    (1, 0.78, 1, 0.54, 1.28),
)
# The wall, appliances and raised sink trim interrupt the other edges.
COUNTER = ((1, 2.22, -1, -1.85, 3.15),)
GLASS = (
    (0, 1.74, -1, 2.28, 2.80),
    (0, 2.72, 1, 2.28, 2.80),
    (1, 2.28, -1, 1.74, 2.72),
    (1, 2.80, 1, 1.74, 2.72),
)
EDGES = {0.74: TABLE, 0.94: COUNTER, 0.964: GLASS}
SPACING = 0.046


def boundary(index, lip):
    # The same low spots collect water each time the edge gets wet.
    return SPACING * (index + 0.29 * math.sin(index * 3.84 + lip * 19.1))


def discharge(pools, dt, time):
    """Distribute outflow along the wetted chords, including both sides of a corner."""
    outlets = {}
    for pool in pools:
        _, _, z, volume, r = pool
        if z not in EDGES or volume <= 0:
            continue
        edges = EDGES[z]
        flows = []
        retained = volume
        for axis, lip, sign, start, end in edges:
            distance = sign * (lip - pool[axis])
            if distance < 0 or r <= distance:
                continue
            # When the footprint recedes to the lip, capillarity holds the
            # remaining film. Only liquid beyond this point can drain.
            minimum = math.pi * FILM * distance**2
            if volume <= minimum:
                continue
            retained = min(retained, minimum)
            half = math.sqrt(r * r - distance**2)
            mid = pool[1 - axis]
            left, right = max(start, mid - half), min(end, mid + half)
            if left >= right:
                continue
            # Broad weir approximation. The pool is still spreading during
            # the first few steps, so bound its transient hydraulic head.
            head = min(0.006, volume / (math.pi * r * r))
            rate = 0.42 * math.sqrt(19.62) * head**1.5
            # Nearby pools feed the same rivulet at a fixed point on the rim.
            for k in range(
                math.floor(left / SPACING) - 1, math.ceil(right / SPACING) + 1
            ):
                a, b = max(left, boundary(k, lip)), min(right, boundary(k + 1, lip))
                width = b - a
                if width > 0:
                    phase = k * 4.23 + lip * 61.0
                    offset = (
                        0.19 * math.sin(phase)
                        + 0.07 * math.sin(time * 13.0 + phase)
                        + 0.029 * math.sin(time * 37.0 - phase)
                    )
                    position = 0.5 * (a + b) + width * offset
                    flows.append(((z, axis, lip, sign, k), width * dt * rate, position))
        if not flows:
            continue
        total = sum(item[1] for item in flows)
        amount = min(volume - retained, total)
        pool[3] = volume - amount
        for key, flow, position in flows:
            part = amount * (flow / total)
            old, moment = outlets.get(key, (0.0, 0.0))
            outlets[key] = old + part, moment + position * part
    pools[:] = [p for p in pools if p[3] > 0]
    for key, (amount, moment) in outlets.items():
        if amount <= 0:
            continue
        z, axis, lip, sign, _ = key
        point = np.array([0.0, 0.0, z])
        point[axis] = lip
        point[1 - axis] = moment / amount
        normal = np.zeros(3)
        normal[axis] = sign
        yield key, point, normal, amount


# Ellipsoidal beads for parcels which have broken free from a jet.
def _bead():
    lat, lon = np.mgrid[-np.pi / 2 : np.pi / 2 : 7j, 0 : 2 * np.pi : 11j]
    v = np.stack(
        [np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)], axis=-1
    )
    a = np.arange(lat.size).reshape(lat.shape)[:-1, :-1]
    f = np.stack((a, a + 1, a + 12, a, a + 12, a + 11), axis=-1).ravel()
    return v.reshape(-1, 3)[f]


BEAD = _bead()


def falling_mesh(packets, impact, lip, dt):
    """Taper a continuous stream by local velocity, then separate into beads."""
    faces = []
    if impact is not None:
        packets = [impact, *packets]
    if lip is not None:
        packets = [*packets, lip]
    positions = np.array([p[0] for p in packets])
    speeds = np.linalg.norm([p[1] for p in packets], axis=1)
    volumes = np.array([p[2] for p in packets])
    times = np.array([p[4] for p in packets])
    radii = np.sqrt(volumes / (np.pi * dt * np.maximum(0.24, speeds)))
    # Surface tension overwhelms the thin tail. Break up sooner for a small flow.
    linked = (np.diff(times) < dt * 1.01) & (
        np.minimum(radii[:-1], radii[1:]) > 0.00105
    )
    if lip is not None:
        linked[-1] = True
    # Do not connect separate pours when the source moves abruptly.
    linked &= np.linalg.norm(np.diff(positions, axis=0), axis=1) < 0.155
    for ids in np.split(np.arange(len(packets)), np.where(~linked)[0] + 1):
        if len(ids) == 1:
            i = ids[0]
            if (impact is not None and i == 0) or (
                lip is not None and i == len(packets) - 1
            ):
                continue
            radius = (volumes[i] * 0.75 / np.pi) ** (1 / 3)
            scale = radius * np.array([0.91, 0.91, 1 / 0.91**2])
            normal = BEAD / scale
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            faces.append(
                np.c_[
                    positions[i] + BEAD * scale,
                    normal,
                    np.full(len(BEAD), -radius * 1000),
                    np.ones(len(BEAD)),
                ]
            )
            continue
        p = positions[ids]
        key = packets[0][3]
        if key[0] == "overflow":
            # Align the ribbon with the tangent of the moving mug rim.
            vx, vy = packets[ids[-1]][1][:2]
            across = np.array([-vy, vx, 0.0])
        else:
            across = np.eye(3)[1 - key[1]]
        direction = np.gradient(p, axis=0)
        outward = np.cross(across, direction)
        outward /= np.maximum(1.0e-9, np.linalg.norm(outward, axis=1, keepdims=True))
        across = np.cross(direction, outward)
        across /= np.maximum(1.0e-9, np.linalg.norm(across, axis=1, keepdims=True))
        angle = np.arange(12) * np.pi / 6
        s = np.sin(angle)[None, :, None] * outward[:, None, :]
        c = np.cos(angle)[None, :, None] * across[:, None, :]
        # A shallow sheet follows the lip, rounding up as it accelerates.
        source_z = packets[0][3][0]
        if isinstance(source_z, str):
            source_z = positions[-1, 2]
        spread = 1 + 2.6 * np.exp(
            -np.maximum(0.0, source_z - p[:, 2])[:, None, None] * 85
        )
        if packets[0][3][0] == "plate":
            # At most one sixteenth of the lip per outlet, converging
            # towards an elliptical stream as the water accelerates.
            drop = np.maximum(0.0, source_z - p[:, 2])
            half_width = np.minimum(0.0216, radii[ids] * 6.0)
            shape = 1.0 + np.maximum(
                0.0, half_width / np.maximum(1e-7, radii[ids]) - 1.0
            ) * np.exp(-drop * 39.0)
            spread = shape[:, None, None]
        if key[0] == "overflow":
            # Keep the sheet within its sector. Wrap its edges around the
            # curved glaze, tapering the curvature away from the rim.
            spread = np.minimum(spread, 0.29 * key[3] / radii[ids, None, None])
        normal = c / spread + s * spread
        normal /= np.maximum(1.0e-9, np.linalg.norm(normal, axis=2, keepdims=True))
        xyz = p[:, None, :] + radii[ids, None, None] * (c * spread + s / spread)
        if key[0] == "overflow":
            radial = np.array([vx, vy, 0.0])
            radial /= np.linalg.norm(radial)
            lateral = (xyz - p[:, None, :]) @ across[-1]
            curvature = np.exp(-np.maximum(0.0, source_z - p[:, 2]) * 100)[:, None]
            xyz -= (curvature * lateral**2 / (2 * key[3]))[:, :, None] * radial
        ring = np.empty((*xyz.shape[:2], 8))
        ring[:, :, :3], ring[:, :, 3:6] = xyz, normal
        ring[:, :, 6] = -1000 * radii[ids, None] / spread[:, :, 0]
        ring[:, :, 7] = 1
        other = np.roll(ring, -1, axis=1)
        faces.append(
            np.stack(
                (ring[:-1], ring[1:], other[1:], ring[:-1], other[1:], other[:-1]),
                axis=2,
            ).reshape(-1, 8)
        )
    return faces

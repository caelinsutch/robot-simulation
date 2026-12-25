"""Lay the blanket down once to avoid starting the viewer mid-fall."""

from pathlib import Path

import numpy as np

from run import Apartment

if __name__ == "__main__":
    with Apartment() as e:
        e.reset(seed=3)
        cloth = e.fabrics.items["throw"]
        # Start with an unbroken sheet following the seat's front roll.
        # Sampling the old 68-square pre-folded mesh aliases narrow creases.
        u, v = np.meshgrid(np.linspace(0, 1, cloth.n), np.linspace(0, 1, cloth.n))
        along = 1.09 * u - 0.55 + 0.13 * (v - 0.5)
        turn = np.clip(along / 0.096, 0, np.pi / 2)
        x = -2.30 + np.minimum(along, 0) + 0.096 * np.sin(turn)
        z = (
            0.611
            - 0.096 * (1 - np.cos(turn))
            - np.maximum(along - 0.096 * np.pi / 2, 0)
        )
        # Curl the rear edge up before it reaches the backrest. Otherwise
        # the first row starts inside the foam and can invert on extraction.
        rear = np.maximum(-along - 0.435, 0.0)
        arc = np.minimum(rear / 0.085, np.pi / 2)
        x += rear - 0.085 * np.sin(arc)
        z += 0.085 * (1 - np.cos(arc)) + np.maximum(rear - 0.085 * np.pi / 2, 0.0)
        # Arc length across the blanket is fixed. Gather fabric by turning
        # its cross section rather than shortening the rest lengths.
        phase = 2 * np.pi * (v * 5.1 + 0.19 * np.sin(8 * v + 2.9 * u)) + 2.1 * u
        angle = 1.22 * np.sin(phase) * (
            0.78 + 0.2 * np.sin(9 * v + 2 * u)
        ) + 0.26 * np.sin(14 * v - 2 * u)
        theta = (angle[1:] + angle[:-1]) * 0.5

        def integrate(f):
            return np.vstack(
                [np.zeros(cloth.n), np.cumsum(f * 1.21 / (cloth.n - 1), axis=0)]
            )

        y = integrate(np.cos(theta))
        y -= y.mean(axis=0) + 0.49
        wave = integrate(np.sin(theta))
        wave -= wave.min(axis=0)
        wave += 0.009 * np.sin(11 * u + 13 * v)
        cloth.p[:] = np.stack(
            [x + wave * np.sin(turn), y, z + wave * np.cos(turn)], axis=-1
        ).reshape(-1, 3)
        from folds import crossings

        cloth.prev[:] = cloth.p
        for i in range(300):
            e.fabrics.step(e.d)
            if i % 50 == 0:
                print(i, crossings(cloth), cloth.p[:, 2].max(), flush=True)
        assert np.isfinite(cloth.p).all()
        assert crossings(cloth) == 0
        np.save(Path("assets/throw_start.npy"), cloth.p)

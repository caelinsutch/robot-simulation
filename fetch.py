"""Fetch Poly Haven CC0 decorative models for the presentation pass."""

import concurrent.futures
import json
import subprocess
from pathlib import Path


def fetch(n):
    meta = json.loads(
        subprocess.check_output(
            ["curl", "-fsSL", "https://api.polyhaven.com/files/" + n]
        )
    )["gltf"]["1k"]["gltf"]
    for f, d in {n + ".gltf": meta, **meta["include"]}.items():
        path = Path("assets", n, f)
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            subprocess.run(
                ["curl", "--retry", "2", "-fsSL", d["url"], "-o", str(path)], check=True
            )
    print(n, flush=True)


with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(
        pool.map(
            fetch,
            [
                "throw_pillows_01",
                "potted_plant_01",
                "potted_plant_02",
                "potted_plant_04",
                "ceramic_vase_02",
                "wicker_basket_01",
                "wooden_bowl_01",
                "lemon",
            ],
        )
    )

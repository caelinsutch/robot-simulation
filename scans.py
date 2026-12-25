"""Fetch the CC0 surface maps used by the live renderer."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def fetch(name):
    folder = Path("assets/scans")
    folder.mkdir(exist_ok=True)
    files = json.loads(
        subprocess.check_output(
            ["curl", "-fsSL", "https://api.polyhaven.com/files/" + name]
        )
    )
    for kind, size in [("Diffuse", "4k"), ("nor_gl", "2k"), ("Rough", "2k")]:
        spec = files[kind][size]["jpg"]
        path = folder / f"{name}_{kind}.jpg"
        if path.exists() and path.stat().st_size == spec["size"]:
            continue
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", spec["url"], "-o", str(path)], check=True
        )
        assert path.stat().st_size == spec["size"]
        print(path, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                fetch, ["american_walnut_veneer", "denim_fabric", "herringbone_parquet"]
            )
        )
    carpet = Path("assets/scans/carpet-6761.jpg")
    if not carpet.exists():
        url = "https://www.artic.edu/iiif/2/8449e74a-c486-ef0a-481c-41e55c0adede/full/843,/0/default.jpg"
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", url, "-o", str(carpet)], check=True
        )

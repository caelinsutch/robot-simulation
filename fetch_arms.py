"""Download pinned Menagerie model descriptions, meshes, notices and licenses."""

import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "0b8773ab17a2472e819ac366cd9f73d4df352435"


def download(path):
    dest = Path("assets/arms") / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".partial")
        subprocess.run(
            [
                "curl",
                "--retry",
                "3",
                "-fsSL",
                f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REV}/{path}",
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(dest)
    return dest


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        for folder, name in [("robotstudio_so101", "so101"), ("agilex_piper", "piper")]:
            root = ET.parse(download(f"{folder}/{name}.xml"))
            files = ["LICENSE", "README.md", "CHANGELOG.md"] + [
                "assets/" + g.get("file")
                for g in root.findall("asset/*")
                if g.get("file")
            ]
            list(pool.map(download, [f"{folder}/{file}" for file in set(files)]))

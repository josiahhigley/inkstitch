# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Write downloads-arm64.txt and downloads-x86_64.txt: every file which install.sh downloads, with its size and SHA-256.

pip install uv packaging
python stitchwell/mac/lock.py

Everything is a wheel for macOS 14, or the source of a package which is nothing but Python files.
"""

import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from packaging.tags import cpython_tags, compatible_tags, mac_platforms
from packaging.utils import parse_wheel_filename

HERE = Path(__file__).parent
MACOS = (14, 0)
PYTHON = "3.12.16"
PYTHON_BUILD = "20261215"
PYTHON_URL = "https://github.com/astral-sh/python-build-standalone/releases/download/{build}/{name}"
# Packages without a wheel.  install.sh copies the folder with this name out of the source, without running anything.
SOURCE_ONLY = {"colormath2", "proxy-tools"}
# Dependencies which are only used by parts we don't use: GTK dialogs, plotters, the SVG optimizer
NOT_NEEDED = {"pygobject", "pycairo", "pyserial", "scour", "six"}
ARCHITECTURES = {"arm64": "aarch64-apple-darwin", "x86_64": "x86_64-apple-darwin"}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        content: bytes = response.read()
        return content


def resolve(platform: str) -> Dict[str, str]:
    overrides = HERE / "overrides.tmp"
    overrides.write_text("".join(f'{name} ; python_version < "3"\n' for name in sorted(NOT_NEEDED)))
    try:
        output = subprocess.run(
            [sys.executable, "-m", "uv", "pip", "compile", str(HERE / "requirements.in"), "--quiet", "--no-header", "--no-annotate",
             "--python-version", "3.12", "--python-platform", platform, "--overrides", str(overrides)],
            check=True, capture_output=True, text=True).stdout
    finally:
        overrides.unlink()
    return dict(re.findall(r"^([a-z0-9-]+)==(\S+)$", output, re.MULTILINE))


def best_file(name: str, version: str, architecture: str) -> Dict[str, Any]:
    files: List[Dict[str, Any]] = json.loads(fetch(f"https://pypi.org/pypi/{name}/{version}/json"))["urls"]
    if name in SOURCE_ONLY:
        return next(file for file in files if file["packagetype"] == "sdist")
    platforms = list(mac_platforms(MACOS, architecture))
    ranks = {tag: rank for rank, tag in enumerate([*cpython_tags((3, 12), platforms=platforms),
                                                   *compatible_tags((3, 12), "cp312", platforms=platforms)])}
    ranked = [(min(ranks[tag] for tag in parse_wheel_filename(file["filename"])[3] if tag in ranks), file["filename"], file)
              for file in files if file["packagetype"] == "bdist_wheel"
              and any(tag in ranks for tag in parse_wheel_filename(file["filename"])[3])]
    if not ranked:
        sys.exit(f"{name} {version} has no wheel for macOS {MACOS[0]} on {architecture}")
    return min(ranked, key=lambda entry: entry[:2])[2]


def python_line(platform: str) -> str:
    name = f"cpython-{PYTHON}+{PYTHON_BUILD}-{platform}-install_only_stripped.tar.gz"
    sums = fetch(PYTHON_URL.format(build=PYTHON_BUILD, name="SHA256SUMS")).decode()
    sha256 = next(line.split()[0] for line in sums.splitlines() if line.endswith("  " + name))
    url = PYTHON_URL.format(build=PYTHON_BUILD, name=name.replace("+", "%2B"))
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as response:
        size = response.headers["Content-Length"]
    return f"{sha256} {size} {url}\n"


def main() -> None:
    for architecture, platform in ARCHITECTURES.items():
        lines = [python_line(platform)]
        for name, version in sorted(resolve(platform).items()):
            file = best_file(name, version, architecture)
            lines.append(f"{file['digests']['sha256']} {file['size']} {file['url']}\n")
        path = HERE / f"downloads-{architecture}.txt"
        path.write_text("# Written by lock.py: SHA-256, bytes, address.  Python comes first.\n" + "".join(lines))
        total = sum(int(line.split()[1]) for line in lines) / 1e6
        print(f"{path.name}: {len(lines)} files, {total:.0f} MB")


if __name__ == "__main__":
    main()

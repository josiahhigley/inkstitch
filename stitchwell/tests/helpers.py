# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import tempfile
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
from unittest import TestCase
from zipfile import ZipFile

import pystitch
from PIL import Image, ImageDraw
from shapely.geometry import box

from stitchwell.artwork import Artwork, ArtShape
from stitchwell.progress import stage


class FolderTest(TestCase):
    """A test with its own empty folder."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)


def design_bytes(width: float, height: float, colors: Sequence[str] = ("#ed171f",), extension: str = "pes", spacing: float = 1.0) -> bytes:
    """A rectangle in mm for each color, filled with rows of stitches."""
    pattern = pystitch.EmbPattern()
    for index, color in enumerate(colors):
        if index:
            pattern.color_change()
        pattern.add_thread({"color": color})
        rows = round(height / spacing)
        for row in range(rows + 1):
            for column in range(round(width / 5) + 1):
                x = column / round(width / 5)
                pattern.add_stitch_absolute(pystitch.STITCH, 10 * width * (1 - x if row % 2 else x), 10 * height * row / rows)
        pattern.trim()
    pattern.end()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / f"design.{extension}"
        # only version 6 of PES keeps the exact colors
        pystitch.write(pattern, str(path), {"version": 6} if extension == "pes" else None)
        return path.read_bytes()


def picture_bytes(size: Tuple[int, int] = (300, 200), image_format: str = "PNG", mode: str = "RGB", **options) -> bytes:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((size[0] * 0.1, size[1] * 0.1, size[0] * 0.4, size[1] * 0.9), fill="#d92b3a")
    draw.ellipse((size[0] * 0.5, size[1] * 0.2, size[0] * 0.9, size[1] * 0.8), fill="#2b5fd9")
    file = BytesIO()
    image.convert(mode).save(file, image_format, **options)
    return file.getvalue()


def zip_bytes(files: Dict[str, bytes]) -> bytes:
    file = BytesIO()
    with ZipFile(file, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return file.getvalue()


class SlowDigitizer:
    """Stands in for the package digitize: a red and a blue square after some seconds."""

    def __init__(self, seconds: float = 0.0):
        self.seconds = seconds
        self.calls: List[Tuple[str, float]] = []
        self.finished = 0

    def digitize(self, path, width, settings, fabric) -> Artwork:
        self.calls.append((path, width))
        stage("Finding the colors of {name}", 0.25)
        # like real converters it doesn't look whether it has to stop
        end = time.monotonic() + self.seconds
        while time.monotonic() < end:
            time.sleep(0.005)
        self.finished += 1
        width = width or 60.0
        shapes = [ArtShape(color, f"M {x},{-width / 4} h {width / 2} v {width / 2} h {-width / 2} Z", "fill",
                           box(x, -width / 4, x + width / 2, width / 4)) for color, x in (("#ed171f", -width / 2), ("#0a55a3", 0.0))]
        return Artwork(width, width / 2, shapes)

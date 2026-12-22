# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""python -m stitchwell --self-test: use every part of the app once, as she would.  The installer only keeps an app which can do this."""

import importlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from http.client import HTTPConnection
from pathlib import Path
from typing import Any, Callable, Dict, List

HOOP_WIDTH, HOOP_HEIGHT = 130.0, 180.0
# A cat by Stéfan van der Walt, in the public domain (CC0)
PHOTO = Path(__file__).with_suffix(".jpg")
FONTS = Path(__file__).parents[1] / "fonts/src"
MODELS = Path(__file__).parent / "digitize/models"


def self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="stitchwell-test-") as folder:
        # Her own projects have nothing to do with this
        os.environ["STITCHWELL_HOME"] = folder
        test = _Test(Path(folder))
        steps: List[Callable[[], str]] = [test.libraries, test.photo, test.clip_art, test.name, test.design, test.machine_file, test.server]
        if sys.platform == "darwin":
            steps.append(test.mac)
        for step in steps:
            started = time.monotonic()
            try:
                result = step()
            except Exception:
                traceback.print_exc()
                print(f"FAILED: {step.__name__}")
                return 1
            print(f"ok  {step.__name__:<13} {time.monotonic() - started:5.1f} s  {result}", flush=True)
    print("Stitchwell works.")
    return 0


class _Test:
    def __init__(self, folder: Path):
        from .service import Service
        self.folder = folder
        self.service = Service(str(folder / "files"))
        self.items: List[Any] = []

    def libraries(self) -> str:
        """Everything has to be in the app, also what is only used now and then"""
        names = ["cv2", "shapely", "networkx", "lxml.etree", "inkex", "pystitch", "pillow_heif", "flask", "webview"]
        for name in names:
            importlib.import_module(name)
        import cv2
        import pillow_heif
        # Without them photos still work, only worse, so nobody would notice
        for model in ("face_yunet.onnx", "subject_u2netp.onnx"):
            assert not cv2.dnn.readNetFromONNX(str(MODELS / model)).empty(), f"{model} is empty"
        return f"Python {sys.version.split()[0]}, OpenCV {cv2.__version__}, libheif {pillow_heif.libheif_version()}"

    def _preview(self, items: List[Any]) -> Dict[str, Any]:
        from .model import Project
        preview = self.service.preview(Project(items=items))
        # The page gets it as JSON
        json.dumps(preview)
        for item in items:
            errors = preview["items"][item.id]["errors"]
            assert not errors, errors
        assert preview["stats"]["stitches"] > 100, "There are no stitches"
        return preview

    def photo(self) -> str:
        from .model import Item
        shutil.copy(PHOTO, self.service.files_dir / "photo.jpg")
        item = Item(type="picture", file="photo.jpg", width=100)
        preview = self._preview([item])
        return f"{preview['stats']['stitches']} stitches, {len(preview['blocks'])} threads"

    def clip_art(self) -> str:
        from PIL import Image, ImageDraw

        from .model import Item
        image = Image.new("RGB", (600, 600), "#ffffff")
        draw = ImageDraw.Draw(image)
        draw.ellipse((60, 60, 540, 540), fill="#d9486e")
        draw.rectangle((220, 200, 380, 400), fill="#2a5fb0")
        image.save(self.service.files_dir / "picture.png")
        item = Item(type="picture", file="picture.png", y=35, width=70)
        self.items.append(item)
        stats = self._preview([item])["stats"]
        assert 45 < stats["width"] < 75, f"The picture is {stats['width']} mm wide"
        return f"{stats['stitches']} stitches"

    def name(self) -> str:
        from . import lettering
        from .model import Item
        item = Item(type="text", y=-60, settings={"text": "Emma", "height": 20})
        self.items.append(item)
        stats = self._preview([item])["stats"]
        assert 10 < stats["height"] < 50, f"The name is {stats['height']} mm high"
        fonts = [font["id"] for font in lettering.catalogue()]
        missing = [font for font in fonts if not (FONTS / font).is_dir()]
        assert not missing, f"The fonts {', '.join(missing)} are not in the app"
        return f"{stats['stitches']} stitches, {len(fonts)} fonts"

    def design(self) -> str:
        """A purchased design"""
        import pystitch

        from .model import Item
        pattern = pystitch.EmbPattern()
        for color, offset in (("#1f7a3d", 0), ("#f2b705", 150)):
            pattern.add_thread(color)
            for row in range(0, 200, 4):
                pattern.add_stitch_absolute(pystitch.STITCH, offset, row)
                pattern.add_stitch_absolute(pystitch.STITCH, offset + 100, row)
            pattern.add_command(pystitch.COLOR_CHANGE)
        pystitch.write(pattern, str(self.service.files_dir / "design.pes"))
        item = Item(type="design", file="design.pes", x=-40, y=-20)
        self.items.append(item)
        return f"{self._preview([item])['stats']['stitches']} stitches"

    def machine_file(self) -> str:
        """All together in one file for the machine"""
        import pystitch

        from .model import Project
        preview = self._preview(self.items)
        path = self.folder / "Emma.pes"
        self.service.write(Project(name="Emma", items=self.items), str(path))
        assert path.read_bytes()[:4] == b"#PES", "This is not a PES file"
        pattern = pystitch.read(str(path))
        stitches = pattern.count_stitch_commands(pystitch.STITCH)
        left, top, right, bottom = (value / 10 for value in pattern.bounds())
        assert right - left <= HOOP_WIDTH and bottom - top <= HOOP_HEIGHT, f"{right - left} × {bottom - top} mm don't fit into the hoop"
        assert abs(stitches - preview["stats"]["stitches"]) < 0.1 * stitches, f"The file has {stitches} stitches, not {preview['stats']['stitches']}"
        assert len(pattern.threadlist) == len(preview["blocks"]), f"The file has {len(pattern.threadlist)} threads, not {len(preview['blocks'])}"
        return f"{stitches} stitches, {len(pattern.threadlist)} threads, {path.stat().st_size} bytes"

    def server(self) -> str:
        from .app import Server
        server = Server()
        server.start()
        try:
            connection = HTTPConnection("127.0.0.1", server.port, timeout=30)
            connection.request("GET", "/")
            response = connection.getresponse()
            page = response.read()
            assert response.status == 200 and b"<html" in page, f"The page has the status {response.status}"
        finally:
            server.stop()
        return f"{len(page)} bytes"

    def mac(self) -> str:
        """The parts of macOS.  Only what can be used without a window."""
        # Without this there is no window
        importlib.import_module("webview.platforms.cocoa")
        from . import native
        try:
            from . import cocoa
            types = f"{len(cocoa.file_types())} types of files"
        except Exception:
            # No reason not to install it: the app starts without it, too.  check_on_mac.sh looks for these words
            traceback.print_exc()
            types = "NOTHING of cocoa.py works"
        mask = native.subject_mask(str(self.service.files_dir / "photo.jpg"))
        found = "not found" if mask is None else "found"
        return f"{types}, {len(native.drives())} USB sticks, subject of the photo {found}"

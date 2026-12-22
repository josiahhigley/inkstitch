# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import re
from base64 import b64decode
from dataclasses import replace
from io import BytesIO
from typing import Any, List, Tuple

from PIL import Image

from stitchwell.model import Item, Project
from stitchwell.service import Service
from stitchwell.sheet import color_sheet

from .helpers import FolderTest, design_bytes


class SheetTest(FolderTest):
    def sheet(self, width: float, height: float, colors: List[str] = ["#ed171f", "#0a55a3"], **project: Any) -> str:
        (self.folder / "rose.pes").write_bytes(design_bytes(width, height, colors, spacing=4))
        service = Service(str(self.folder))
        return color_sheet(service.result(Project(items=[Item(type="design", file="rose.pes")], **project)))

    def picture_size(self, sheet: str) -> Tuple[float, float]:
        found = re.search(r'class="picture" style="width:([\d.]+)mm;height:([\d.]+)mm"', sheet)
        assert found
        return float(found[1]), float(found[2])

    def test_what_is_needed_at_the_machine(self) -> None:
        sheet = self.sheet(60, 80, name="Emma's bib", fabric="towel")
        for words in ("Emma&#x27;s bib", "Emmas-bib", "60 × 80 mm (2.4 × 3.1 in)", "1 thread change<", "5 × 7 in hoop", "Red", "Blue", "2 layers",
                      "Water-soluble film", "75/11", "background:#ed171f", "minutes"):
            self.assertIn(words, sheet)
        self.assertLess(sheet.index("background:#ed171f"), sheet.index("background:#0a55a3"))

    def test_name_was_changed(self) -> None:
        (self.folder / "rose.pes").write_bytes(design_bytes(60, 80))
        service = Service(str(self.folder))
        project = Project(name="Rose", items=[Item(type="design", file="rose.pes")])
        self.assertIn("On the machine: Rose<", color_sheet(service.result(project)))
        sheet = color_sheet(service.result(replace(project, name="Emma bib")))
        self.assertIn("On the machine: Emma-bib<", sheet)
        self.assertNotIn("Rose", sheet)

    def test_picture_has_the_real_size(self) -> None:
        sheet = self.sheet(60, 80)
        self.assertEqual(self.picture_size(sheet), (66, 86))
        data = re.search(r'src="data:image/png;base64,([^"]+)"', sheet)
        assert data
        image = Image.open(BytesIO(b64decode(data[1])))
        self.assertAlmostEqual(image.width / image.height, 66 / 86, delta=0.01)
        # sharp enough for paper
        self.assertGreater(image.width / (66 / 25.4), 250)

    def test_wide_designs_stay_on_the_paper(self) -> None:
        sheet = self.sheet(170, 100)
        self.assertEqual(self.picture_size(sheet), (176, 106))
        self.assertIn("stitched sideways", sheet)
        self.assertIn('class="sheet wide"', sheet)

    def test_many_threads(self) -> None:
        colors = [f"#{red:02x}{green:02x}80" for red in (0, 80, 160, 240) for green in (0, 40, 80, 120, 160, 200, 240)]
        sheet = self.sheet(60, 80, colors)
        self.assertEqual(len(re.findall("<li>", sheet)), 28)
        self.assertIn("compact", sheet)

    def test_names_do_no_harm(self) -> None:
        sheet = self.sheet(60, 80, name="<script>alert(1)</script>\"'&")
        self.assertNotIn("<script", sheet)
        self.assertIn("&lt;script&gt;", sheet)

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

from stitchwell.applique import CUT_OUT, PLACE
from stitchwell.model import Item, Project
from stitchwell.service import Service
from stitchwell.sheet import _duration, color_sheet

from .appliques import circle, satin_circle, steps_bytes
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
        for words in ("Emma&#x27;s bib", "Emmas-bib", "60 × 80 mm (2.4 × 3.1 in)", "1 thread change<", "5 × 7 in hoop", "Red", "Blue", "two layers",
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

    def test_same_words_as_in_the_app(self) -> None:
        (self.folder / "rose.pes").write_bytes(design_bytes(90, 90, spacing=0.2))
        rose = Item(type="design", file="rose.pes", x=-10, y=-30.4)
        result = Service(str(self.folder)).result(Project(items=[rose], fabric="baby"))
        sheet = color_sheet(result)
        self.assertIn(f"<dd>{result.stats.stabilizer}</dd>", sheet)
        self.assertIn("two layers", result.stats.stabilizer)
        self.assertIn("Move it 30 mm (1.2 in) up and 10 mm (0.4 in) left with the arrows", sheet)
        rose.x = -12.5
        self.assertIn("and 13 mm (0.5 in) left", color_sheet(Service(str(self.folder)).result(Project(items=[rose]))))
        self.assertNotIn("Position", self.sheet(60, 80))
        # turned for the machine it is as long as the hoop
        (self.folder / "long.pes").write_bytes(design_bytes(170, 60))
        long = Item(type="design", file="long.pes", x=20)
        self.assertIn("there is no room to move it", color_sheet(Service(str(self.folder)).result(Project(items=[long]))))

    def test_steps_of_an_applique(self) -> None:
        steps = [("#ff9900", [circle(35)]), ("#fff08d", [circle(35)]), ("#ffc8c8", [satin_circle(35)]), ("#000000", [satin_circle(3)])]
        (self.folder / "bear.pes").write_bytes(steps_bytes(steps, [62, 63, 64, 20]))
        sheet = color_sheet(Service(str(self.folder)).result(Project(items=[Item(type="design", file="bear.pes")])))
        rows = [re.sub("<[^>]*>", " ", row) for row in re.findall("<li>(.*?)</li>", sheet)]
        for row, words in zip(rows, (("Applique material", CUT_OUT), ("Applique position", PLACE), ("Applique ",), ("Black 900",))):
            for text in words:
                self.assertIn(text, row)
        self.assertEqual(sheet.count('class="hint"'), 2)

    def test_time_is_rounded_as_in_the_app(self) -> None:
        for minutes, text in ((1, "1 minute"), (45, "45 minutes"), (60, "1 hour"), (83, "1 hour 25 minutes"), (118, "2 hours"),
                              (152, "2 hours 30 minutes")):
            self.assertEqual(_duration(minutes), text)

    def test_many_threads(self) -> None:
        colors = [f"#{red:02x}{green:02x}80" for red in (0, 80, 160, 240) for green in (0, 40, 80, 120, 160, 200, 240)]
        sheet = self.sheet(60, 80, colors)
        self.assertEqual(len(re.findall("<li>", sheet)), 28)
        self.assertIn("compact", sheet)

    def test_names_do_no_harm(self) -> None:
        sheet = self.sheet(60, 80, name="<script>alert(1)</script>\"'&")
        self.assertNotIn("<script", sheet)
        self.assertIn("&lt;script&gt;", sheet)

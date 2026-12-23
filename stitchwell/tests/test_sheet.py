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
from stitchwell.sheet import color_sheet
from stitchwell.units import duration, in_unit

from .appliques import TAG, circle, satin_circle, steps_bytes
from .helpers import FolderTest, design_bytes


class SheetTest(FolderTest):
    def sheet(self, width: float, height: float, colors: List[str] = ["#ed171f", "#0a55a3"], unit: str = "in", **project: Any) -> str:
        (self.folder / "rose.pes").write_bytes(design_bytes(width, height, colors, spacing=4))
        service = Service(str(self.folder))
        return color_sheet(service.result(Project(items=[Item(type="design", file="rose.pes")], **project)), unit)

    def picture_size(self, sheet: str) -> Tuple[float, float]:
        found = re.search(r'class="picture" style="width:([\d.]+)mm;height:([\d.]+)mm"', sheet)
        assert found
        return float(found[1]), float(found[2])

    def test_what_is_needed_at_the_machine(self) -> None:
        sheet = self.sheet(60, 80, name="Emma's bib", fabric="towel")
        for words in ("Emma&#x27;s bib", "Emmas-bib", "2.36 × 3.15 in", "1 thread change<", "5 × 7 in hoop", "Red", "Blue", "two layers",
                      "Water-soluble film", "75/11", "background:#ed171f", "minutes"):
            self.assertIn(words, sheet)
        self.assertLess(sheet.index("background:#ed171f"), sheet.index("background:#0a55a3"))

    def test_names_which_mean_another_color(self) -> None:
        sheet = self.sheet(60, 60, ["#8d5a4a", "#ed171f"])
        self.assertIn("<b>Brown</b>", sheet)
        self.assertIn("The machine calls it Amber Red.", sheet)
        self.assertNotRegex(sheet, r"Amber Red \d")
        self.assertRegex(sheet, r"<b>Red \d+</b>")
        self.assertIn("Where there is none, take the closest color you have.", sheet)
        # here the spool with this name is the right one
        sheet = self.sheet(60, 60, ["#d15c00", "#ed171f"])
        self.assertIn("<b>Orange</b>", sheet)
        self.assertIn("The machine calls it Reddish Brown 337.", sheet)
        self.assertNotIn("closest color", sheet)
        self.assertIn("The lighter one of two.", self.sheet(60, 60, ["#000000", "#141414"]))

    def test_film_only_for_small_letters(self) -> None:
        self.assertNotIn("film", self.sheet(60, 60, fabric="tshirt"))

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
        sheet = color_sheet(result, "mm")
        self.assertIn(f"<dd>{result.stats.stabilizer}</dd>", sheet)
        self.assertIn("two layers", result.stats.stabilizer)
        self.assertIn("Move it 30 mm up and 10 mm left with the arrows", sheet)
        self.assertIn("Move it 1.18 in up and 0.39 in left with the arrows", color_sheet(result, "in"))
        rose.x = -12.5
        self.assertIn("and 13 mm left", color_sheet(Service(str(self.folder)).result(Project(items=[rose])), "mm"))
        self.assertNotIn("Position", self.sheet(60, 80))
        # turned for the machine it is as long as the hoop
        (self.folder / "long.pes").write_bytes(design_bytes(170, 60))
        long = Item(type="design", file="long.pes", x=20)
        self.assertIn("there is no room to move it", color_sheet(Service(str(self.folder)).result(Project(items=[long]))))

    def test_only_the_unit_which_is_chosen(self) -> None:
        def text(sheet: str) -> str:
            return re.sub(r"<style>.*?</style>|<[^>]*>", " ", sheet, flags=re.DOTALL)

        # a design which is off center, on a cap, which has a length in its recipe
        (self.folder / "rose.pes").write_bytes(design_bytes(60, 40))
        project = Project(items=[Item(type="design", file="rose.pes", x=20, y=-30)], fabric="cap")
        result = Service(str(self.folder)).result(project)
        for unit, other, words in (("in", r"\d (mm|cm|m)\b",
                                    ("2.36 × 1.57 in", "below 1.77 in high", "1.18 in up and 0.79 in right", "is 2 in long")),
                                   ("mm", r"\d (in|yd)\b(?! hoop)", ("60 × 40 mm", "below 45 mm high", "30 mm up and 20 mm right", "is 5 cm long"))):
            page = text(color_sheet(result, unit))
            self.assertNotRegex(page, other)
            for expected in words:
                self.assertIn(expected, page)

    def test_lengths_in_sentences(self) -> None:
        for before, after in (("It is 130.4 × 170 mm, the hoop has 130 × 180 mm.", "It is 5.13 × 6.69 in, the hoop has 5.12 × 7.09 in."),
                              ("Make it 25.4 mm", "Make it 1.0 in"), ("Only 13 mm high", "Only 0.51 in high"), ("5 mmm, 5 hoops", "5 mmm, 5 hoops")):
            self.assertEqual(in_unit(before, "in"), after)
            self.assertEqual(in_unit(before, "mm"), before)

    def test_steps_of_an_applique(self) -> None:
        steps = [("#ff9900", [circle(35)]), ("#fff08d", [circle(35)]), ("#ffc8c8", [satin_circle(35)]), ("#000000", [satin_circle(3)])]
        (self.folder / "bear.pes").write_bytes(steps_bytes(steps, [62, 63, 64, 20]))
        sheet = color_sheet(Service(str(self.folder)).result(Project(items=[Item(type="design", file="bear.pes")])))
        rows = [re.sub("<[^>]*>", " ", row) for row in re.findall("<li>(.*?)</li>", sheet)]
        for row, words in zip(rows, (("Applique material", CUT_OUT), ("Applique position", PLACE), ("Applique ",), ("Black 900",))):
            for text in words:
                self.assertIn(text, row)
        self.assertEqual(sheet.count('class="hint"'), 2)

    def notes(self, **project: Any) -> List[List[str]]:
        sheet = color_sheet(Service(str(self.folder)).result(Project(**project)))
        return [[re.sub("</?i>", "", note) for note in re.findall('class="own"><svg.*?</svg>(.*?)</small>', row)]
                for row in re.findall("<li>(.*?)</li>", sheet)]

    def test_notes(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        first, second = [Item(type="design", file="tag.pes", name="Tag", y=y, notes={**notes, "#ffd911": "Mom's <gold> & 3 mm felt"})
                         for notes, y in (({"#0a55a3": "gingham", "#878787": "blue"}, -40), ({"#0a55a3": "cream", "#878787": "red"}, 40))]
        # both copies are made at the same time
        gold = "Mom&#x27;s &lt;gold&gt; &amp; 3 mm felt"
        upper, lower = "The upper “Tag”: ", "The lower “Tag”: "
        # Copies take turns, so the way is short, but the notes always have the same order
        for items in ([first, second], [second, first]):
            self.assertEqual(self.notes(items=items), [[f"{upper}gingham", f"{lower}cream"], [], [f"{upper}blue", f"{lower}red"], [], [gold], []])
        # a piece of fabric which is only for one of them
        self.assertEqual(self.notes(items=[first, replace(second, notes={})])[0], [f"{upper}gingham"])
        self.assertEqual(self.notes(items=[replace(first, name="<Emma>"), replace(second, notes={})])[0], ["“&lt;Emma&gt;”: gingham"])
        self.assertEqual(self.notes(items=[replace(second, hidden=True), first]), [["gingham"], [], ["blue"], [], [gold], []])
        # the note belongs to the color of the design, also with another thread
        self.assertEqual(self.notes(items=[replace(first, colors={"#0a55a3": "#ed171f", "#878787": None})]), [["gingham"], [], [], [gold], []])

    def test_a_note_for_a_step_with_the_thread_of_a_motif(self) -> None:
        """The machine doesn't stop between them.  The row is about the step of the tag, so its note doesn't have to say what it is for."""
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        (self.folder / "scissors.pes").write_bytes(steps_bytes([("#878787", [circle(8)])]))
        tag = Item(type="design", file="tag.pes", name="Tag", notes={"#878787": "lay the felt here"})
        motif = Item(type="design", file="scissors.pes", name="Scissors")
        self.assertEqual(self.notes(items=[tag, motif]), [[], [], ["lay the felt here"], [], [], []])
        shiny = replace(motif, notes={"#878787": "shiny"})
        self.assertEqual(self.notes(items=[tag, shiny])[2], ["lay the felt here", "“Scissors”: shiny"])
        self.assertEqual(self.notes(items=[replace(tag, notes={}), shiny])[2], ["“Scissors”: shiny"])
        # several tags, and each of them has this motif
        places = (-30, -40), (30, -40), (-30, 40), (30, 40)
        tags = [replace(tag, id=f"tag{number}", x=x, y=y, width=55, notes={}) for number, (x, y) in enumerate(places)]
        motifs = [replace(shiny, id=f"motif{number}", x=item.x, y=item.y) for number, item in enumerate(tags)]
        self.assertEqual(self.notes(items=[*tags, *motifs])[2], ["“Scissors”: shiny"])
        motifs[1].notes = {}
        self.assertEqual(self.notes(items=[*tags, *motifs])[2],
                         ["The upper left “Scissors”, the lower left “Scissors” and the lower right “Scissors”: shiny"])

    def test_notes_for_three_things(self) -> None:
        (self.folder / "dot.pes").write_bytes(steps_bytes([("#878787", [circle(8)])]))
        items = [Item(type="design", file="dot.pes", name=name, y=y, notes={"#878787": "the old spool"} if y < 50 else {})
                 for name, y in (("Heart", -60), ("Rose", -20), ("Star", 20), ("Bear", 60))]
        self.assertEqual(self.notes(items=items), [["“Heart”, “Rose” and “Star”: the old spool"]])

    def test_notes_about_steps_with_the_same_color(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes([("#ffffff", lines) for _color, lines in TAG]))
        tag = Item(type="design", file="tag.pes", notes={"#ffffff": "white", "#ffffff/2": "gingham", "#ffffff/3": ""})
        self.assertEqual(self.notes(items=[tag]), [["white"], ["white"], ["gingham"], [], ["white"], ["white"]])

    def test_names_in_hints(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        tags = [Item(type="design", file="tag.pes", name=name, y=y) for name, y in (("Mia <s>old", -40), ("Tom & <br>x", 40))]
        sheet = color_sheet(Service(str(self.folder)).result(Project(items=tags, sort_colors=False)))
        self.assertIn("“Mia &lt;s&gt;old”: If it gets a back", sheet)
        self.assertIn("“Tom &amp; &lt;br&gt;x”: If it gets a back", sheet)

    def test_time_is_rounded_as_in_the_app(self) -> None:
        for minutes, text in ((1, "1 minute"), (45, "45 minutes"), (60, "1 hour"), (83, "1 hour 25 minutes"), (118, "2 hours"),
                              (152, "2 hours 30 minutes")):
            self.assertEqual(duration(minutes), text)

    def test_many_threads(self) -> None:
        colors = [f"#{red:02x}{green:02x}80" for red in (0, 80, 160, 240) for green in (0, 40, 80, 120, 160, 200, 240)]
        sheet = self.sheet(60, 80, colors)
        self.assertEqual(len(re.findall("<li>", sheet)), 28)
        self.assertIn("compact", sheet)

    def test_names_do_no_harm(self) -> None:
        sheet = self.sheet(60, 80, name="<script>alert(1)</script>\"'&")
        self.assertNotIn("<script", sheet)
        self.assertIn("&lt;script&gt;", sheet)

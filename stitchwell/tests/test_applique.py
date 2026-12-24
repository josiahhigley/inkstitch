# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import hashlib
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from stitchwell.applique import BACK, CUT_OUT, PLACE, TRIM, TRIM_IF_TOLD, UNKNOWN
from stitchwell.model import Item, Project
from stitchwell.service import Service

from .appliques import TAG, TAG_WITH_BATTING, circle, oval, satin_circle, steps_bytes
from .helpers import FolderTest, design_bytes

BLACK, BLUE, PINK, GREEN = "#000000", "#0a55a3", "#f64a8a", "#237f3a"
LINE, SATIN, EYES = circle(35), satin_circle(35), satin_circle(3)
Steps = List[Tuple[str, List[np.ndarray]]]


def zigzag(radius: float, x: float = 0.0) -> np.ndarray:
    """An open one, which only holds the fabric."""
    points = circle(radius, stitch=2.0)
    return points * (1 + np.where(np.arange(len(points)) % 2, 1, -1) * 1.5 / radius)[:, None] + (x, 0)


class HintTest(FolderTest):
    def setUp(self) -> None:
        super().setUp()
        self.service = Service(str(self.folder))

    def design(self, steps: Steps, indexes: Sequence[int] = (), name: str = "bear", **item: object) -> Item:
        content = steps_bytes(steps, indexes)
        # like uploads.py, the same name is always the same file
        file = f"{hashlib.sha256(content).hexdigest()[:32]}.pes"
        (self.folder / file).write_bytes(content)
        return Item(type="design", file=file, name=name, **item)  # type: ignore[arg-type]

    def hints(self, *items: Item) -> List[str]:
        return [block["hint"] for block in self.service.preview(Project(items=list(items)))["blocks"]]

    def test_steps_with_colors_of_their_own(self) -> None:
        for hold in (LINE, circle(34), zigzag(35)):
            bear = self.design([(BLACK, [LINE]), (BLUE, [hold]), (PINK, [SATIN]), (BLACK, [EYES])])
            self.assertEqual(self.hints(bear), [PLACE, TRIM, "", ""])
            for changes in ({"width": 60.0}, {"rotation": 30.0, "x": 12.0}, {"mirrored": True}):
                with self.subTest(changes=changes):
                    self.assertEqual(self.hints(self.design([(BLACK, [LINE]), (BLUE, [hold]), (PINK, [SATIN])], **changes)), [PLACE, TRIM, ""])

    def test_steps_with_the_same_thread(self) -> None:
        self.assertEqual(self.hints(self.design([(PINK, [LINE]), (PINK, [LINE]), (PINK, [SATIN])])), [PLACE, TRIM, ""])

    def test_piece_which_is_cut_before(self) -> None:
        self.assertEqual(self.hints(self.design([(BLACK, [LINE]), (PINK, [SATIN]), (BLUE, [EYES])])), [PLACE, "", ""])

    def test_two_pieces(self) -> None:
        def ear(line: np.ndarray) -> np.ndarray:
            return line * 0.4 + (52, 0)

        together = self.design([(BLACK, [LINE, ear(LINE)]), (BLUE, [LINE, ear(LINE)]), (PINK, [SATIN, ear(SATIN)])])
        self.assertEqual(self.hints(together), [PLACE, TRIM, ""])
        after = self.design([(BLACK, [LINE]), (BLUE, [LINE]), (PINK, [SATIN]), (BLACK, [ear(LINE)]), (BLUE, [ear(LINE)]), (PINK, [ear(SATIN)])])
        self.assertEqual(self.hints(after), [PLACE, TRIM, "", PLACE, TRIM, ""])
        # the thread which holds the first piece also shows where the second one goes
        mixed = self.design([(BLACK, [LINE]), (BLUE, [LINE, ear(LINE)]), (GREEN, [ear(LINE)]), (PINK, [SATIN, ear(SATIN)])])
        self.assertEqual(self.hints(mixed), [PLACE, UNKNOWN, TRIM, ""])

    def test_many_pieces(self) -> None:
        # like the letters of a name
        places = [(x, y) for y in (-40, 0, 40) for x in (-45, -15, 15, 45)]
        for hold in (circle(12), zigzag(12)):
            steps = [(color, [line + place for place in places]) for color, line in ((BLACK, circle(12)), (BLUE, hold), (PINK, satin_circle(12)))]
            self.assertEqual(self.hints(self.design(steps)), [PLACE, TRIM, ""])

    def test_more_lines_than_pieces_of_fabric(self) -> None:
        lines = [np.stack([np.linspace(-60, 60, 20), np.full(20, y)], axis=1) for y in np.linspace(-80, 80, 400)]
        started = time.monotonic()
        self.assertEqual(self.hints(self.design([(BLACK, lines), (BLUE, lines), (PINK, lines)])), ["", "", ""])
        self.assertLess(time.monotonic() - started, 5)
        # what comes before is still known
        bear = [(BLACK, [LINE]), (BLUE, [LINE]), (PINK, [SATIN])]
        self.assertEqual(self.hints(self.design([*bear, (GREEN, lines), (BLACK, lines)]))[:3], [PLACE, TRIM, ""])

    def test_only_what_is_certain(self) -> None:
        arc = LINE[:44]
        for name, steps, hints in (
                ("nothing covers the edge", [(BLACK, [LINE]), (BLUE, [LINE])], [UNKNOWN, ""]),
                ("two layers", [(BLACK, [LINE]), (BLUE, [LINE]), (GREEN, [LINE]), (PINK, [SATIN])], [PLACE, UNKNOWN, UNKNOWN, ""]),
                ("open line", [(BLACK, [arc]), (BLUE, [arc]), (PINK, [satin_circle(35)[:272]])], [UNKNOWN, UNKNOWN, ""]),
                ("a stop for another reason", [(BLACK, [LINE]), (BLACK, [EYES]), (PINK, [SATIN])], [UNKNOWN, "", ""])):
            with self.subTest(name=name):
                self.assertEqual(self.hints(self.design(steps)), hints)

    def test_tag_with_a_back(self) -> None:
        self.assertEqual(self.hints(self.design(TAG)), [PLACE, TRIM_IF_TOLD, BACK, TRIM_IF_TOLD, "", ""])
        zigzag_oval = oval(69, 45, 1.0) * np.where(np.arange(len(oval(69, 45, 1.0))) % 2, 0.97, 1.03)[:, None]
        self.assertEqual(self.hints(self.design([*TAG[:3], (GREEN, [zigzag_oval]), *TAG[4:]]))[2], BACK)
        # without a decoration the second line could also be for another reason
        self.assertNotIn(BACK, self.hints(self.design([step for number, step in enumerate(TAG) if number != 2])))
        # Without a step which holds the fabric nobody knows whether it is there already
        self.assertNotIn(PLACE, self.hints(self.design([TAG[0], TAG[0], *TAG[1:]])))
        # The back comes when everything on the front is finished, also what is not part of the design
        motif = self.design([(PINK, [satin_circle(6)]), (GREEN, [satin_circle(3)])], name="motif")
        self.assertEqual(self.hints(self.design(TAG), motif), [PLACE, TRIM_IF_TOLD, "", "", BACK, TRIM_IF_TOLD, "", ""])
        # it is also a decoration
        blank = self.design([step for number, step in enumerate(TAG) if number != 2], before_step=None)
        motif.before_step = 2
        self.assertEqual(self.hints(blank, motif), [PLACE, TRIM_IF_TOLD, "", BACK, TRIM_IF_TOLD, "", ""])

    def test_finished_front_is_not_covered_with_fabric(self) -> None:
        """The first line is not stitched or can't be recognized, and the next line which can be is the one for the back."""
        tag = [*TAG[:4], (PINK, [satin_circle(35) * [1, 23 / 35]])]
        gaps = [TAG[0][1][0][start:start + 4] for start in range(0, len(TAG[0][1][0]) - 4, 6)]
        for name, design in (("left out", self.design(tag, colors={TAG[0][0]: None})), ("starts with the second step", self.design(tag[1:])),
                             ("has gaps", self.design([(BLACK, gaps), *tag[1:]]))):
            with self.subTest(name=name):
                hints = self.hints(design)
                self.assertNotIn(PLACE, hints[1:])

    def test_frame_of_lines_is_no_applique(self) -> None:
        rose = [satin_circle(8), satin_circle(4)]
        badge = [(BLUE, [circle(30)]), (GREEN, [circle(31.5)]), (PINK, rose), (BLUE, [circle(28.5)])]
        self.assertLessEqual(set(self.hints(self.design(badge))), {UNKNOWN, ""})

    def test_thin_line_around_a_finished_applique(self) -> None:
        self.assertEqual(self.hints(self.design([(BLACK, [LINE]), (BLUE, [LINE]), (PINK, [SATIN]), (GREEN, [EYES]), (BLACK, [LINE])])),
                         [PLACE, TRIM, "", "", ""])

    def test_hints_for_several_appliques(self) -> None:
        def hints(first: Item, second: Item, **settings: bool) -> List[str]:
            first.y, second.y = -45, 45
            return [block["hint"] for block in self.service.preview(Project(items=[first, second], **settings))["blocks"]]  # type: ignore[arg-type]

        other = [(color, [line * 0.9 for line in lines]) for color, lines in TAG]
        # all fronts are finished before the first back, because somebody could attach all backs at once
        both = hints(self.design(TAG, name="Star"), self.design(other, name="Moon"))
        self.assertEqual([hint for hint in both if BACK in hint], [BACK])
        # one after another
        both = hints(self.design(TAG, name="Star"), self.design(other, name="Moon"), sort_colors=False)
        self.assertEqual([hint for hint in both if BACK in hint], [f"“Star”: {BACK}", f"“Moon”: {BACK}"])
        # two reasons for the same stop
        bear = [(BLACK, [LINE]), (BLUE, [LINE]), (PINK, [SATIN])]
        cat = [(BLUE, [circle(30)]), (GREEN, [circle(30)]), (PINK, [satin_circle(30)])]
        self.assertEqual(hints(self.design(bear, name="Bear"), self.design(cat, name="A cat with a very long name")),
                         [PLACE, f"“Bear”: {TRIM}. “A cat with a very long n…”: {PLACE}", TRIM, ""])
        self.assertEqual(hints(self.design(bear, name="Bear"), self.design(cat, name="Bear"))[1],
                         f"The upper “Bear”: {TRIM}. The lower “Bear”: {PLACE}")

    def test_each_tag_has_its_own_name_in_hints(self) -> None:
        """A back under the wrong tag ruins it."""
        white: Dict[str, Optional[str]] = {color: "#f0f0f0" for color, _lines in TAG}

        def backs(names: List[str], places: List[Tuple[float, float]]) -> List[str]:
            colors = [white, {color: "#c8a030" for color in white}, {color: "#0a55a3" for color in white}]
            items = [self.design(TAG, name=name, width=45.0) for name in names]
            for item, (x, y), threads in zip(items, places, colors):
                item.x, item.y, item.colors = x, y, dict(threads)
            hints = [block["hint"] for block in self.service.preview(Project(items=items))["blocks"]]
            return sorted(hint.removesuffix(f": {BACK}") for hint in hints if BACK in hint)

        copies = ["Lace Tag"] * 2
        self.assertEqual(backs(copies, [(0, -30), (0, 30)]), ["The lower “Lace Tag”", "The upper “Lace Tag”"])
        self.assertEqual(backs(copies, [(-28, 0), (28, 5)]), ["The left “Lace Tag”", "The right “Lace Tag”"])
        self.assertEqual(backs(copies, [(28, -30), (-28, 30)]), ["The lower left “Lace Tag”", "The upper right “Lace Tag”"])
        # the hint is about the tag whose next step holds the back
        upper, lower = (self.design(TAG, name="Lace Tag", y=y, colors={color: thread for color in white})
                        for y, thread in ((-30, "#c8a030"), (30, "#f0f0f0")))
        blocks = self.service.preview(Project(items=[lower, upper]))["blocks"]
        told = {block["hint"].split(" ")[1]: {run["item"] for run in after["runs"]}
                for block, after in zip(blocks, blocks[1:]) if BACK in block["hint"]}
        self.assertEqual(told, {"upper": {upper.id}, "lower": {lower.id}})
        # nothing tells them apart
        self.assertEqual(backs(["Lace Tag"] * 3, [(0, -50), (0, 0), (0, 50)]), [BACK] * 3)
        # the files of a set are only different at the end
        self.assertEqual(backs([f"Vintage Lace Gift Tag Design {number}" for number in (1, 2)], [(0, -30), (0, 30)]),
                         ["“Vintage Lace…Tag Design 1”", "“Vintage Lace…Tag Design 2”"])

    def test_hints_do_not_depend_on_the_size(self) -> None:
        for steps in (TAG, [step for number, step in enumerate(TAG) if number != 2]):
            motif = self.design([("#c8a030", [satin_circle(4)])], name="Motif")
            motif.before_step = len(steps) - 3
            expected = self.hints(self.design(steps), motif)
            self.assertIn(BACK, expected)
            for width in (45.0, 60.0, 120.0):
                self.assertEqual(self.hints(self.design(steps, width=width), motif), expected)

    def test_tag_with_batting(self) -> None:
        """Two steps hold something before the motif, and the design doesn't tell which one holds the back."""
        tag = self.design(TAG_WITH_BATTING, name="Tag")
        motif = self.design([("#c8a030", [satin_circle(6)])], name="Motif")
        for step, expected in ((2, 2), (3, 3), (None, None)):
            motif.before_step = step
            hints = [block["hint"] for block in self.service.preview(Project(items=[tag, motif], fabric="film"))["blocks"]]
            self.assertEqual([number for number, hint in enumerate(hints) if BACK in hint], [] if expected is None else [expected], hints)

    def test_hint_about_the_back_is_where_somebody_wants_it(self) -> None:
        motif = self.design([("#c8a030", [satin_circle(6)])], name="Motif", before_step=2)
        outline, tack, _decoration, *edge = TAG
        again, last, inner = (GREEN, outline[1]), (BLUE, outline[1]), (PINK, [line * 0.85 for line in outline[1]])
        for name, steps in (("two passes", [outline, tack, again, last]), ("inner line", [outline, tack, again, inner, last]),
                            ("lace", [outline, tack, *edge])):
            with self.subTest(name=name):
                hints = self.hints(self.design(steps), motif)
                self.assertEqual([number for number, hint in enumerate(hints) if BACK in hint], [2], hints)
                self.assertTrue(all(hints[:3]), hints)

    def test_places_in_a_turned_hoop(self) -> None:
        """The file for the machine is turned if a layout only fits sideways, and the hint is about the hoop."""
        threads = ("#f0f0f0", "#c8a030", "#0a55a3", "#ec0000")
        tags = [self.design(TAG, name="Lace Tag", width=72.0, x=x, y=y, colors={color: thread for color, _lines in TAG})
                for (x, y), thread in zip(((-37, -27), (37, -27), (-37, 27), (37, 27)), threads)]
        preview = self.service.preview(Project(items=tags, fabric="film"))
        self.assertIn("turned", [check["id"] for check in preview["checks"]])
        told = {after["runs"][0]["item"]: block["hint"] for block, after in zip(preview["blocks"], preview["blocks"][1:]) if BACK in block["hint"]}
        self.assertEqual([told[tag.id] for tag in tags],
                         [f"The {place} “Lace Tag” in the hoop: {BACK}" for place in ("upper right", "lower right", "upper left", "lower left")])

    def test_files_for_trying_it_out(self) -> None:
        """These are in the instructions for somebody who tests the app on a Mac."""
        for name in ("lace-tag", "scissors"):
            shutil.copy(Path(__file__).parent.parent / "mac" / "samples" / f"{name}.pes", self.folder)
        tag, scissors = (Item(type="design", file=f"{name}.pes", name=name) for name in ("lace-tag", "scissors"))
        self.assertEqual(self.hints(tag, scissors), [PLACE, TRIM_IF_TOLD, "", "", BACK, TRIM_IF_TOLD, "", ""])
        copies = [replace(item, id=f"{item.id}{y}", y=y) for y in (-31, 31) for item in (tag, scissors)]
        self.assertEqual(self.hints(*copies), self.hints(tag, scissors))

    def test_applique_with_a_decoration_has_no_back(self) -> None:
        self.assertEqual(self.hints(self.design([(BLACK, [LINE]), (BLUE, [LINE]), (GREEN, [EYES]), (PINK, [SATIN])])), [PLACE, TRIM, "", ""])

    def test_normal_designs_have_no_hint(self) -> None:
        (self.folder / "rose.pes").write_bytes(design_bytes(60, 60, [BLACK, PINK, BLUE], spacing=0.4))
        rings = self.design([(BLACK, [satin_circle(20)]), (PINK, [satin_circle(24)]), (BLUE, [circle(30)])], name="rings")
        for item in (Item(type="design", file="rose.pes"), rings, Item(type="text", settings={"text": "Emma", "height": 20})):
            self.assertEqual(set(self.hints(item)), {""})

    def test_steps_of_brothers_software(self) -> None:
        steps = [("#ff9900", [LINE]), ("#fff08d", [LINE]), ("#ffc8c8", [SATIN]), (BLACK, [EYES])]
        self.assertEqual(self.hints(self.design(steps, [62, 63, 64, 20])), [CUT_OUT, PLACE, "", ""])
        self.assertEqual(self.hints(self.design(steps[1:], [63, 64, 20])), [PLACE, "", ""])
        # this could be the line for the piece or for its place
        self.assertEqual(self.hints(self.design([steps[0], *steps[2:]], [62, 64, 20])), [UNKNOWN, "", ""])

    def test_steps_of_brothers_software_with_other_threads(self) -> None:
        """The machine shows the thread then, but there is the same to do."""
        steps = [("#ff9900", [LINE]), ("#fff08d", [LINE]), ("#ffc8c8", [SATIN]), (BLACK, [EYES])]
        material, place, _satin, _eyes = colors = [color for color, _lines in steps]
        cases: List[Tuple[Dict[str, Optional[str]], List[str]]] = [
            ({material: BLUE}, [CUT_OUT, PLACE, "", ""]), ({place: BLUE}, [CUT_OUT, PLACE, "", ""]),
            ({color: BLUE for color in colors}, [CUT_OUT, PLACE, UNKNOWN, ""]),
            ({material: None}, [PLACE, "", ""]), ({material: BLUE, place: None}, [UNKNOWN, "", ""])]
        for chosen, hints in cases:
            with self.subTest(chosen=chosen):
                bear = self.design(steps, [62, 63, 64, 20])
                bear.colors = chosen
                self.assertEqual(self.hints(bear), hints)

    def test_two_designs(self) -> None:
        bear = self.design([(BLACK, [LINE]), (BLUE, [LINE]), (PINK, [SATIN])], width=50, y=-40)
        fish = self.design([(BLACK, [LINE]), (BLUE, [LINE]), (PINK, [SATIN])], width=50, y=40, name="fish")
        self.assertEqual(self.hints(bear, fish), [PLACE, TRIM, ""])
        name = Item(type="text", settings={"text": "Leo", "font": "venezia", "height": 15}, y=30)
        self.assertEqual(self.hints(bear, name)[:3], [PLACE, TRIM, ""])

    def test_step_which_is_left_out(self) -> None:
        bear = self.design([(BLACK, [LINE]), (BLUE, [LINE]), (PINK, [SATIN])])
        bear.colors = {BLUE: None}
        self.assertEqual(self.hints(bear), [PLACE, ""])

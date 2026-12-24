# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import math
import os
import subprocess
import sys
import tracemalloc
from pathlib import Path
from time import process_time
from typing import List
from unicodedata import normalize
from unittest import TestCase

import cv2
import numpy as np
from lib.stitch_plan.stitch_group import StitchGroup
from lib.svg import PIXELS_PER_MM
from shapely.affinity import scale as scaled
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, box
from stitchwell import lettering
from stitchwell.artwork import Artwork
from stitchwell.engine import Engine
from stitchwell.fabrics import Fabric, get_fabric
from stitchwell.fonts import CIRCLE_FONT, FONTS, font_folders
from stitchwell.glyphs import font_file
from stitchwell.lettering import Letter, StitchedText, initials, layout, sample, stitch
from stitchwell.model import Item, Project, TextSettings

SCRIPT, SERIF, BLOCK = "magnolia_KOR", "venezia", "cyrillic"
LINES = [font.id for font in FONTS if font.bold_sizes]


def stitched(text: str, font: str = SCRIPT, fabric: str = "cotton", **settings: object) -> StitchedText:
    return stitch(TextSettings(text=text, font=font, **settings), get_fabric(fabric))  # type: ignore[arg-type]


def placed(text: str, font: str = SCRIPT, **settings: object) -> List[Letter]:
    return layout(TextSettings(text=text, font=font, **settings))[0]  # type: ignore[arg-type]


def notes(text: str, font: str = SCRIPT, **settings: object) -> List[str]:
    return layout(TextSettings(text=text, font=font, **settings))[1]  # type: ignore[arg-type]


def names(letters: List[Letter]) -> List[str]:
    return [letter.glyph.name for letter in letters]


def trims(text: StitchedText) -> int:
    return sum(group.trim_after for layer in text.layers for group in layer.groups[:-1])


def points(text: StitchedText) -> np.ndarray:
    """All needle points in mm."""
    return np.array([(stitch.x, stitch.y) for layer in text.layers for group in layer.groups for stitch in group.stitches]) / PIXELS_PER_MM


def needle_points(text: StitchedText) -> List[np.ndarray]:
    """The same for each group: a line or a dot."""
    return [np.array([(stitch.x, stitch.y) for stitch in group.stitches]) / PIXELS_PER_MM for layer in text.layers for group in layer.groups]


def lengths(group: StitchGroup) -> np.ndarray:
    """Of the stitches in mm."""
    return np.hypot(*np.diff([(stitch.x, stitch.y) for stitch in group.stitches], axis=0).T) / PIXELS_PER_MM


def no_pictures(item: Item, fabric: Fabric) -> Artwork:
    raise AssertionError("There are only letters")


class CatalogueTest(TestCase):
    def test_choice(self) -> None:
        self.assertTrue(40 <= len(FONTS) <= 61, len(FONTS))
        self.assertEqual(len(FONTS), len({font.id for font in FONTS}))
        self.assertEqual(len(FONTS), len({font.name for font in FONTS}))
        # scripts and classic letters for names come first
        self.assertTrue(all(font.script for font in FONTS[:5]))
        self.assertGreaterEqual(sum(font.monogram for font in FONTS), 15)
        for font in FONTS:
            with self.subTest(font=font.id):
                self.assertTrue(4 <= font.min < font.size < font.max, font)
                self.assertGreater(font.max, 1.3 * font.min)
                self.assertEqual(font.colors > 1, bool(font.main_color))

    def test_for_the_page(self) -> None:
        fonts = lettering.catalogue()
        self.assertEqual([font.id for font in FONTS], [font["id"] for font in fonts])
        self.assertTrue(all(font["styles"] and isinstance(font["styles"], list) for font in fonts))
        options = lettering.monogram_options()
        self.assertEqual({"none", "classic", "same", "single", "pair", "circle"}, {option["id"] for option in options["monograms"]})
        classic = next(option for option in options["monograms"] if option["id"] == "classic")
        self.assertIn("last name", classic["help"])

    def test_folders(self) -> None:
        for folder in font_folders():
            self.assertTrue(os.path.isdir(font_file(folder).path), folder)
        self.assertIn(CIRCLE_FONT.id, font_folders())
        self.assertLessEqual(set(lettering.COMPANIONS.values()), set(font_folders()))

    def test_the_list_needs_no_packages(self) -> None:
        """The installer reads it before anything is installed."""
        code = "import sys; import stitchwell.fonts as fonts; assert len(fonts.font_folders()) > 40; " \
               "assert not {'numpy', 'inkex', 'lxml', 'shapely', 'lib'} & set(sys.modules)"
        subprocess.run([sys.executable, "-S", "-c", code], check=True, cwd=Path(lettering.__file__).parent.parent)

    def test_unknown_font(self) -> None:
        self.assertEqual(FONTS[0].id, lettering.get_font("removed").id)
        self.assertTrue(stitched("Emma", font="").layers)


class AllFontsTest(TestCase):
    """Every font has what it promises."""

    def test_letters_and_accents(self) -> None:
        for font in FONTS:
            with self.subTest(font=font.id):
                remarks = lettering.Remarks()
                self.assertTrue(all(lettering._letters(font, character, font.size, remarks) for character in "AZaz&.,éñüçÉ"))
                self.assertEqual([], remarks.texts())

    def test_accents_lean_to_the_right_side(self) -> None:
        """Some fonts have mixed them up."""
        def lean(font: str, character: str) -> float:
            letter, plain = placed(character, font=font)[0].glyph, placed(normalize('NFD', character)[0], font=font)[0].glyph
            points = np.vstack([curve[:, [0, 3]].reshape(-1, 2) for stroke in letter.strokes for curve in stroke.curves])
            x, y = points[points[:, 1] < min(stroke.bounds[0, 1] for stroke in plain.strokes)].T
            return float(np.corrcoef(x, y)[0, 1])
        for font in ("barstitch_regular", "bluenesia_satin", "precious", "roman_ags", "tt_directors", "venezia"):
            for grave, acute in ("ÈÉ", "ÀÁ", "ùú"):
                self.assertGreater(lean(font, grave), 0.1, (font, grave))
                self.assertLess(lean(font, acute), -0.1, (font, acute))

    def test_height_and_baseline(self) -> None:
        for font in FONTS:
            with self.subTest(font=font.id):
                bounds = np.array([lettering._letters(font, character, 20, lettering.Remarks())[0].shape.bounds for character in "EHT"])
                self.assertAlmostEqual(20, -np.median(bounds[:, 1]) / PIXELS_PER_MM, delta=1.7)
                # some capital letters end in a swash below the line
                self.assertTrue(-1.3 < np.median(bounds[:, 3]) / PIXELS_PER_MM < 7)

    def test_stitches(self) -> None:
        for font in FONTS:
            with self.subTest(font=font.id), self.assertNoLogs(lettering.logger):
                text = stitched("E", font=font.id, height=font.min)
                self.assertEqual([], text.notes)
                self.assertLessEqual(len(text.layers), font.colors)
                self.assertIn(lettering.TEXT_COLOR, [layer.color for layer in text.layers])
                size = np.ptp(points(text), axis=0)
                self.assertTrue(0.85 * font.min < size[1] < 1.9 * font.min, size)
                # the fur of the cats sticks out
                np.testing.assert_allclose(size, (text.width, text.height), atol=5 if font.id == "cats" else 2.5)


class TextTest(TestCase):
    def test_joined_letters_are_not_cut(self) -> None:
        for font in ("magnolia_KOR", "pacificlo", "aventurina", "learning_curve"):
            self.assertEqual(0, trims(stitched("mama", font=font)), font)

    def test_separate_letters_are_cut(self) -> None:
        # the gaps between block letters would show the thread
        self.assertEqual(3, trims(stitched("HOHO", font=BLOCK)))

    def test_from_left_to_right(self) -> None:
        letters = placed("Emma", font=BLOCK)
        self.assertEqual(sorted(letters, key=lambda letter: letter.matrix[0, 2]), letters)

    def test_caps_from_the_center(self) -> None:
        letters, _notes = layout(TextSettings(text="ABCDE", font=BLOCK), get_fabric("cap"))
        self.assertEqual(list("CDEBA"), names(letters))

    def test_lines(self) -> None:
        for align, column in (("left", 0), ("right", 2)):
            letters = placed("MM\nM", font=BLOCK, align=align)
            first, last = (letters[0], letters[2]) if align == "left" else (letters[1], letters[2])
            self.assertAlmostEqual(first.shape.bounds[column], last.shape.bounds[column], delta=0.1)
            self.assertGreater(last.shape.bounds[1], first.shape.bounds[3])
        near, far = (placed("M\nM", font=BLOCK, line_spacing=spacing)[1].matrix[1, 2] for spacing in (1.0, 1.5))
        self.assertGreater(far, near)

    def test_letter_spacing(self) -> None:
        tight, wide = (stitched("Emma", font=BLOCK, letter_spacing=spacing).width for spacing in (0, 2))
        self.assertAlmostEqual(6, wide - tight, delta=0.3)

    def test_missing_letters_are_named(self) -> None:
        self.assertEqual(["None of the fonts has 日, so it is left out. Please write it with the letters A to Z."], notes("Emma日"))
        self.assertIn("日 and 本, so they are", notes("日本日")[0])
        self.assertEqual([], stitched("日").layers)
        self.assertEqual(["None of the fonts has 🙂, so it is left out."], notes("Emma 🙂"))
        # there is a way out, so nobody has to look through all of them
        [note] = notes("Анна")
        self.assertRegex(note, "^This font has no А, н and а. The font “.+” has them.$")
        name = note.split("“")[1].split("”")[0]
        self.assertEqual([], notes("Анна", font=next(info.id for info in FONTS if info.name == name)))

    def test_accents(self) -> None:
        file = font_file("dejavufont")
        self.assertIsNone(file.glyph("ñ"))
        letter, plain = placed("ñ", font="dejavufont")[0], placed("n", font="dejavufont")[0]
        self.assertEqual("ñ", letter.glyph.name)
        self.assertGreater(len(letter.glyph.strokes), len(plain.glyph.strokes))
        self.assertAlmostEqual(plain.width, letter.width)
        # the dot of the i makes room for the accent
        self.assertLess(placed("í", font="dejavufont")[0].shape.bounds[3] * 2, 1.3 * placed("i", font="dejavufont")[0].shape.bounds[3] * 2)
        self.assertEqual(["This font doesn't have every accent: ø is stitched as o."], notes("Søren", font="dejavufont"))

    def test_nothing(self) -> None:
        self.assertEqual([], stitched("").layers)
        self.assertEqual([], stitched(" \n ").layers)

    def test_through_the_engine(self) -> None:
        item = Item(id="a", type="text", settings={"text": "Emma", "font": SCRIPT, "frame": "circle"}, colors={lettering.TEXT_COLOR: "#1f3a68"})
        result = Engine(str, no_pictures).stitch(Project(items=[item]))
        self.assertEqual([], result.items["a"].errors)
        # the frame has the thread of the letters until it gets its own
        self.assertEqual([lettering.TEXT_COLOR, lettering.FRAME_COLOR], [unit.source_color for unit in result.items["a"].units])
        assert result.plan
        self.assertEqual({"#1f3a68"}, {block.color.to_hex_str().lower() for block in result.plan})

    def test_speed(self) -> None:
        stitched("x", font=SCRIPT)
        start = process_time()
        stitched("Emma", font=SCRIPT)
        # 0.2 s on the computer where this was written
        self.assertLess(process_time() - start, 1.5)


class HandStitchedTest(TestCase):
    """Fonts of single lines can have thick ones, which look as if they were stitched by hand."""

    def test_fonts(self) -> None:
        for font in FONTS:
            file = font_file(font.id)
            glyphs = [glyph for glyph in map(file.glyph, "ABCMRSabcegmrsx") if glyph]
            only_lines = all(not stroke.is_satin and not stroke.filled for glyph in glyphs for stroke in glyph.strokes)
            # the flowers of this one are lines too
            self.assertEqual(only_lines and font.id != "paquerette", bool(font.bold_sizes), font.id)
            if font.bold_sizes:
                smallest, size, largest = font.bold_sizes
                self.assertTrue(8 < smallest < size < largest)
        page = {font["id"]: font["bold"] for font in lettering.catalogue()}
        self.assertEqual(LINES, [font for font in page if page[font]])
        self.assertEqual({"size", "min", "max", "note"}, set(page["learning_curve"]))
        self.assertIsNone(page[SCRIPT])

    def test_thin_lines_stay_as_they_are(self) -> None:
        """Nothing may change in the projects which are there already."""
        for font, stitches, thread in (("sacramarif", 172, 236.2), ("learning_curve", 514, 754.1), ("allegria20", 613, 822.7)):
            text = stitched("Emma", font=font)
            groups = [group for layer in text.layers for group in layer.groups]
            self.assertEqual(stitches, sum(len(group.stitches) for group in groups))
            self.assertAlmostEqual(thread, float(sum(lengths(group).sum() for group in groups)), delta=0.1)
            np.testing.assert_array_equal(points(text), points(stitched("Emma", font=font, line="thin")))
        # dots and signs
        for font, stitches, cuts in (("sacramarif", 419, 11), ("learning_curve", 932, 11), ("allegria20", 839, 16)):
            text = stitched("Jöri, å?!", font=font)
            self.assertEqual((stitches, cuts), (len(points(text)), sum(group.trim_after for layer in text.layers for group in layer.groups)))

    def test_other_fonts_ignore_it(self) -> None:
        for font in (SCRIPT, "digory_doodles_bean", "paquerette"):
            np.testing.assert_array_equal(points(stitched("Emma", font=font)), points(stitched("Emma", font=font, line="bold")))

    def test_width(self) -> None:
        for font in LINES:
            for height in (14, 40):
                text = stitched("l", font=font, height=height, line="bold")
                line = box(*text.layers[0].shape.bounds)
                needle = points(text) * PIXELS_PER_MM
                # the threads fill the line: this much thread for each mm² of it
                density = sum(lengths(group).sum() for group in text.layers[0].groups) / (text.layers[0].shape.area / PIXELS_PER_MM ** 2)
                self.assertTrue(3.5 < density < 10, (font, height, density))
                self.assertTrue(line.buffer(2).contains(box(*needle.min(axis=0), *needle.max(axis=0))))

    def test_thickness_grows_with_the_letter(self) -> None:
        """A larger letter has a thicker hand-stitched line, also in a monogram."""
        for font in LINES:
            thin, thick = (placed("I", font=font, height=height, line="bold")[0] for height in (14, 40))
            self.assertGreater(thick.bold_width_mm(), 1.5 * thin.bold_width_mm(), font)
            small, large = (stitched("I", font=font, height=height, line="bold", monogram="single") for height in (14, 40))
            self.assertGreater(np.ptp(points(large)[:, 0]), 1.4 * np.ptp(points(small)[:, 0]), font)

    def test_the_machine_can_stitch_it(self) -> None:
        for font in LINES:
            info = lettering.get_font(font).with_bold_lines()
            for height in (info.min, 24, info.max):
                for character in "ABGKQWaegikmswz&!?.,-éöñ27":
                    [letter] = lettering._letters(info, character, height, lettering.Remarks())
                    with self.subTest(font=font, height=height, character=character):
                        for groups in lettering._thick_lines(letter.glyph.strokes, letter).values():
                            for group in groups:
                                self.assertGreater(lengths(group).min(), 0.4)
                                self.assertLess(lengths(group).max(), 3)
                                needle = np.array([(stitch.x, stitch.y) for stitch in group.stitches]) / PIXELS_PER_MM
                                same_hole = np.hypot(*(needle[:, None] - needle).transpose(2, 0, 1)) < 0.05
                                self.assertLessEqual(same_hole.sum(axis=1).max(), 5)

    def test_small_letters_are_easy_to_read(self) -> None:
        """The threads stay near the line of the font, also in curves."""
        for font in LINES:
            info = lettering.get_font(font).with_bold_lines()
            for character in "aeosg":
                [letter] = lettering._letters(info, character, info.min, lettering.Remarks())
                thread = MultiLineString([[(stitch.x, stitch.y) for stitch in group.stitches]
                                          for groups in lettering._thick_lines(letter.glyph.strokes, letter).values() for group in groups])
                self.assertTrue(letter.shape.buffer(0.4 * PIXELS_PER_MM).contains(thread), (font, character))

    def test_dots(self) -> None:
        for font in LINES:
            for height in (14, 40):
                text = stitched("i", font=font, height=height, line="bold")
                _stem, *dot = sorted((np.ptp(np.array([(stitch.x, stitch.y) for stitch in group.stitches]), axis=0).max() / PIXELS_PER_MM
                                      for group in text.layers[0].groups), reverse=True)
                self.assertTrue(dot and 0.9 < dot[-1] < 6 * height / 14, (font, height, dot))
        # signs which are as small as dots stay what they are
        plus = points(stitched("+", font="sacramarif", height=14, line="bold"))
        self.assertGreater(np.ptp(plus, axis=0).min(), 4.5)

    def test_dots_and_accents_of_sacramento(self) -> None:
        """Dots which are drawn in one go with the letter would be a scribble, and the roof of â is not a dot."""
        def parts(character: str) -> List[np.ndarray]:
            return needle_points(stitched(character, font="sacramarif", height=20, line="bold"))

        for character in "ëöäü":
            above = [part for part in parts(character) if part[:, 1].max() < -2]
            self.assertEqual(2, len(above), character)
            # closely filled from one side to the other
            self.assertTrue(all(len(part) > 8 and np.ptp(part, axis=0).max() < 3 for part in above), character)
        for character in "âôû":
            [roof] = [part for part in parts(character) if part[:, 1].max() < -2]
            # the lower ends are far from each other, a dot is round
            low = roof[roof[:, 1] > np.quantile(roof[:, 1], 0.7), 0]
            self.assertGreater(np.ptp(low), 0.7 * np.ptp(roof[:, 0]), character)

    def test_the_thread_to_a_dot_is_cut(self) -> None:
        """It is as thick as the letter, so an i would look like an l.  Large letters have the most room, so there all of them are cut."""
        for font in LINES:
            info = lettering.get_font(font).with_bold_lines()
            for character in "ij?!äöü":
                expected = trims(stitched(character, font=font, height=40, line="bold"))
                # both dots are away from the letter and from each other
                self.assertGreaterEqual(expected, 2 if character in "äöü" else 1, (font, character))
                for height in (info.min, info.min + 1, info.size):
                    self.assertEqual(expected, trims(stitched(character, font=font, height=height, line="bold")), (font, character, height))

    def test_stars_and_rings(self) -> None:
        """School script draws the dots of some signs as stars, and there is a ring on an å which has to be more than a dot."""
        for height in (12, 16, 24):
            for sign in "?!:.":
                parts = needle_points(stitched(sign, font="learning_curve", height=height, line="bold"))
                dot = min(parts, key=lambda part: np.ptp(part, axis=0).max())
                self.assertTrue(len(dot) < 40 * max(height / 16, 1) and np.ptp(dot, axis=0).max() < 2.5 * max(height / 16, 1),
                                (sign, height, len(dot), np.ptp(dot, axis=0).max()))
        self.assertGreater(len(points(stitched("*", font="learning_curve", line="bold"))), 40)
        for font in LINES:
            info = lettering.get_font(font).with_bold_lines()
            for height in (info.min, info.size, 24):
                ring = min(needle_points(stitched("å", font=font, height=height, line="bold")), key=lambda part: part[:, 1].mean())
                middle = (ring.min(axis=0) + ring.max(axis=0)) / 2
                self.assertGreater(LineString(ring).distance(Point(middle)), 0.5, (font, height))

    def test_signs_do_not_touch_letters(self) -> None:
        for font in LINES:
            info = lettering.get_font(font).with_bold_lines()
            for height in (info.min, info.size, 24):
                for text in ("r.", "f!", "K?", "g,", "o:", "d'", "’M", "‘N", "“E", "l”", "1.2", "7:8"):
                    letters = placed(text, font=font, height=height, line="bold")
                    for letter, following in zip(letters, letters[1:]):
                        self.assertGreater(letter.shape.distance(following.shape) / PIXELS_PER_MM, 0.45, (font, height, text))

    def test_signs_of_another_font_have_the_same_line(self) -> None:
        for font in ("nick_ainley", "sacramarif"):
            for character in '"-.ñå':
                [letter] = placed(character, font=font, line="bold")
                self.assertTrue(letter.info.bold)
                self.assertFalse(any(stroke.is_satin or stroke.filled for stroke in letter.glyph.strokes), (font, character))

    def test_quotes_and_dashes(self) -> None:
        """A Mac writes these signs by itself."""
        for font in LINES:
            for line in ("thin", "bold") if font == "nick_ainley" else ("bold",):
                letters, notes = layout(TextSettings("“Leo” – Rose…", font=font, line=line))
                self.assertEqual((13, []), (len(letters), notes), (font, line))
        # projects which are there already stay as they are
        self.assertEqual(3, len(placed("“Leo”", font="sacramarif")))

    def test_very_large_letters(self) -> None:
        """A slip while a corner is pulled must not need gigabytes."""
        tracemalloc.start()
        try:
            stitched("B", font="sacramarif", height=162, line="bold")
            self.assertLess(tracemalloc.get_traced_memory()[1], 100e6)
        finally:
            tracemalloc.stop()

    def test_smallest_height(self) -> None:
        cotton = get_fabric("cotton")
        for font in LINES:
            info = lettering.get_font(font)
            self.assertEqual(info.bold_sizes[0], lettering.smallest_height(TextSettings("Emma", font, line="bold"), cotton))
            self.assertEqual(info.min, lettering.smallest_height(TextSettings("Emma", font), cotton))

    def test_only_rough_fabric_hides_it(self) -> None:
        self.assertEqual([], stitched("Emma", font="learning_curve", line="bold").notes)
        self.assertRegex(stitched("Emma", font="learning_curve", line="bold", fabric="towel").notes[0], "Towel.*hide a part of the line")
        # a thin line is even harder to see
        self.assertEqual([], stitched("Emma", font="learning_curve").notes)
        [note] = stitched("Emma", font="learning_curve", fabric="towel").notes
        self.assertRegex(note, "thin line sinks into.*Towel.*“Hand-stitched” is easier to see")
        self.assertEqual([], stitched("Emma", font=BLOCK, fabric="towel").notes)

    def test_joined_letters_are_not_cut(self) -> None:
        for font in ("learning_curve", "sacramarif"):
            self.assertEqual(0, trims(stitched("mama", font=font, line="bold")), font)


class FabricTest(TestCase):
    def test_wider_on_stretchy_fabric(self) -> None:
        """A tall letter I is one satin column."""
        cotton, towel = (np.ptp(points(stitched("l", font=BLOCK, fabric=fabric))[:, 0]) for fabric in ("cotton", "towel"))
        self.assertAlmostEqual(0.4, towel - cotton, delta=0.15)

    def test_smallest_height(self) -> None:
        def smallest(fabric: str, **settings: str) -> float:
            return lettering.smallest_height(TextSettings(font=SCRIPT, **settings), get_fabric(fabric))  # type: ignore[arg-type]
        self.assertEqual(12, smallest("cotton", text="Emma"))
        self.assertEqual(20, smallest("towel", text="Emma"))
        # the letters at the sides are smaller
        self.assertEqual(18, smallest("cotton", text="ESM", monogram="classic"))
        self.assertEqual(CIRCLE_FONT.min, smallest("cotton", text="ESM", monogram="circle"))

    def test_big_letters_are_readable_on_every_fabric(self) -> None:
        for font in ("animals", "cherryforinkstitch", "emilio_20", "chopin"):
            info = lettering.get_font(font)
            self.assertEqual(max(info.min, 30), lettering.smallest_height(TextSettings(text="Em", font=font), get_fabric("towel")))

    def test_long_stitches_are_split(self) -> None:
        for fabric in ("cotton", "baby"):
            text = stitched("H", font=BLOCK, fabric=fabric, height=60)
            longest = max(np.hypot(*np.diff([(stitch.x, stitch.y) for stitch in group.stitches], axis=0).T).max()
                          for layer in text.layers for group in layer.groups) / PIXELS_PER_MM
            self.assertLess(longest, get_fabric(fabric).max_satin_width + 0.9)

    def test_thin_strokes_get_wide_enough(self) -> None:
        """The serifs of a small letter would be narrower than the thread can show."""
        glyph = font_file("roman_ags").glyph("l")
        assert glyph

        def compensation(scale: float) -> float:
            return max(float(lettering._params(stroke, scaled(lettering._stroke_shape(stroke), scale, scale), scale, get_fabric("cotton"))[
                'pull_compensation_mm']) for stroke in glyph.strokes if stroke.is_satin)
        self.assertGreater(compensation(0.3), compensation(2))


class CurveTest(TestCase):
    def test_letters_are_only_turned(self) -> None:
        for curve in ("arch", "valley"):
            for letter in placed("Charlotte", curve=curve, curve_amount=0.7):
                turn = letter.matrix[:, :2]
                np.testing.assert_allclose(turn @ turn.T, np.eye(2), atol=1e-9)
                self.assertAlmostEqual(1, float(np.linalg.det(turn)))

    def test_direction(self) -> None:
        for curve, sign in (("arch", 1), ("valley", -1)):
            letters = placed("HHHHH", font=BLOCK, curve=curve)
            centers = [letter.shape.centroid.y for letter in letters]
            self.assertGreater(sign * (centers[0] - centers[2]), 10)
            self.assertAlmostEqual(centers[0], centers[4], delta=1)

    def test_amount(self) -> None:
        """The full amount is half a circle."""
        def bend(amount: float) -> float:
            letters = placed("HAPPY BIRTHDAY", font=BLOCK, curve="arch", curve_amount=amount)
            first, last = (math.degrees(math.atan2(letter.matrix[1, 0], letter.matrix[0, 0])) for letter in (letters[0], letters[-1]))
            return last - first
        self.assertTrue(140 < bend(1) < 200, bend(1))
        self.assertAlmostEqual(bend(1) / 2, bend(0.5), delta=12)
        self.assertEqual(0, bend(0))

    def test_gaps_stay(self) -> None:
        def gaps(letters: List[Letter]) -> np.ndarray:
            return np.array([left.shape.distance(right.shape) for left, right in zip(letters, letters[1:])]) / PIXELS_PER_MM
        straight = gaps(placed("Birthday", font=BLOCK))
        for curve in ("arch", "valley"):
            np.testing.assert_allclose(straight, gaps(placed("Birthday", font=BLOCK, curve=curve, curve_amount=0.8)), atol=0.4)

    def test_two_lines(self) -> None:
        letters = placed("THE SMITHS\nEST. 2019", font=BLOCK, curve="arch")
        shapes = [letter.shape for letter in letters]
        self.assertGreater(min(first.distance(second) for first in shapes[:9] for second in shapes[9:]), 0)


class MonogramTest(TestCase):
    def test_initials(self) -> None:
        for text, monogram, expected in (
                ("Emma Marie Smith", "classic", "ESM"), ("Emma Marie Smith", "same", "EMS"), ("esm", "classic", "ESM"), ("E S M", "classic", "ESM"),
                ("Emma", "single", "E"), ("Emma and Liam", "pair", "EL"), ("E & L", "pair", "EL"), ("Emma Smith", "classic", "ES"),
                ("Anna Maria Lena Berg", "same", "AMB"), ("Émile", "single", "É"), ("", "classic", ""), ("&", "pair", "")):
            self.assertEqual(list(expected), initials(text, monogram), (text, monogram))

    def test_classic(self) -> None:
        first, last, middle = placed("ESM", font=SERIF, monogram="classic", height=40)
        heights = [np.ptp(np.array(letter.shape.bounds)[[1, 3]]) / PIXELS_PER_MM for letter in (first, last, middle)]
        self.assertAlmostEqual(40, heights[1], delta=2)
        self.assertAlmostEqual(lettering.SIDE_LETTERS * 40, heights[0], delta=2)
        # they share their middle and don't touch
        self.assertAlmostEqual(first.shape.envelope.centroid.y, last.shape.envelope.centroid.y, delta=4)
        self.assertTrue(1 < first.shape.distance(last.shape) / PIXELS_PER_MM < 5)

    def test_thickness_scales_with_the_monogram(self) -> None:
        """Satin letters already grow thicker with the monogram.  Hand-stitched ones have to do the same."""
        for font, extra in (("venezia", {}), ("nick_ainley", {"line": "bold"})):
            small, large = (placed("I", font=font, height=height, monogram="single", **extra)[0] for height in (20, 40))
            self.assertGreater(large.shape.area / small.shape.area, 3.2, font)
            if extra:
                self.assertGreater(large.bold_width_mm(), 1.5 * small.bold_width_mm(), font)
        first, middle, last = placed("ESM", font="nick_ainley", monogram="classic", height=40, line="bold")
        self.assertLess(first.bold_width_mm(), middle.bold_width_mm())
        self.assertAlmostEqual(first.bold_width_mm(), last.bold_width_mm())
        self.assertAlmostEqual(first.bold_width_mm() / middle.bold_width_mm(), lettering.SIDE_LETTERS, delta=0.08)

    def test_pair(self) -> None:
        self.assertEqual(["E", "&", "L"], names(placed("Emma Liam", font=SERIF, monogram="pair")))

    def test_small_letters(self) -> None:
        for monogram, expected in (("classic", "esm"), ("same", "esm"), ("single", "e"), ("pair", "e&s")):
            letters = placed("ESM", font="learning_curve", monogram=monogram, small_letters=True)
            self.assertEqual(list(expected), names(letters))
            # they stand on a line like in a word
            self.assertEqual(1, len({round(letter.matrix[1, 2], 3) for letter in letters}))
        self.assertEqual(list("ESM"), names(placed("esm", font="learning_curve", monogram="same")))
        np.testing.assert_allclose(points(stitched("ems", font="learning_curve", line="bold")),
                                   points(stitched("EMS", font="learning_curve", line="bold", monogram="same", small_letters=True)))

    def test_no_small_letters(self) -> None:
        """Some fonts and the circle only have capital letters."""
        for settings in ({"font": "emilio_20", "monogram": "classic"}, {"monogram": "circle"}):
            capitals, small = (points(stitched("ESM", height=60, small_letters=small, **settings)) for small in (False, True))
            np.testing.assert_array_equal(capitals, small)

    def test_circle_letters(self) -> None:
        letters = placed("WAO", monogram="circle", height=50)
        self.assertEqual(["W.init", "A.medi", "O.fina"], names(letters))
        text = stitched("WAO", monogram="circle", height=50)
        self.assertAlmostEqual(1, text.width / text.height, delta=0.15)
        self.assertEqual([], text.notes)

    def test_every_letter_in_the_circle(self) -> None:
        for character in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            self.assertEqual(3, len(placed(character * 3, monogram="circle")), character)

    def test_frames(self) -> None:
        for frame in lettering.FRAMES[1:]:
            with self.subTest(frame=frame["id"]), self.assertNoLogs(lettering.logger):
                *letters, line = placed("ESM", font=SERIF, monogram="classic", height=30, frame=frame["id"])
                distance = min(letter.shape.distance(line.shape) for letter in letters) / PIXELS_PER_MM
                self.assertTrue(2 < distance < 12, distance)
                self.assertTrue(line.shape.convex_hull.contains(letters[1].shape))
                text = stitched("ESM", font=SERIF, monogram="classic", height=30, frame=frame["id"])
                self.assertEqual([lettering.TEXT_COLOR, lettering.FRAME_COLOR], [layer.color for layer in text.layers])
                self.assertLessEqual(sum(group.trim_after for group in text.layers[1].groups[:-1]), 1)

    def test_letters_are_in_the_middle_of_the_frame(self) -> None:
        for font in ("magnolia_KOR", "venezia", "auberge_marif"):
            for frame in ("circle", "scallop", "diamond"):
                *letters, line = placed("ASM", font=font, monogram="classic", height=40, frame=frame)
                left, top, right, bottom = MultiPolygon([box(*letter.shape.bounds) for letter in letters]).bounds
                middle = line.shape.bounds
                off = np.array([left + right - middle[0] - middle[2], top + bottom - middle[1] - middle[3]]) / 2 / PIXELS_PER_MM
                self.assertLess(np.abs(off).max(), 0.2, (font, frame))

    def test_no_thread_between_a_letter_and_its_dot(self) -> None:
        """The dot of the i is a part of its stroke in some fonts, and a thread lay between them."""
        for layer in stitched("i", font="auberge_marif", height=30).layers:
            for group, following in zip(layer.groups, layer.groups[1:]):
                start, end = group.stitches[-1], following.stitches[0]
                if math.hypot(end.x - start.x, end.y - start.y) > 2.5 * PIXELS_PER_MM:
                    self.assertTrue(group.trim_after)


class SampleTest(TestCase):
    def read(self, data: bytes) -> np.ndarray:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        assert image is not None
        return image

    def test_picture(self) -> None:
        image = self.read(sample(SCRIPT, "Emma", 88, "#aa3355"))
        self.assertEqual((88, 4), (image.shape[0], image.shape[2]))
        self.assertEqual(0, image[0, 0, 3])
        solid = image[image[..., 3] == 255]
        self.assertGreater(len(solid), 1000)
        np.testing.assert_allclose(np.median(solid[:, :3], axis=0), (0x55, 0x33, 0xaa), atol=1)

    def test_line(self) -> None:
        """The pictures show the line which will be stitched."""
        for font in LINES:
            thin, bold = (self.read(sample(font, "Emma", 88, line=line))[..., 3].sum() / 255 for line in ("thin", "bold"))
            self.assertGreater(bold, 1.25 * thin, font)
        self.assertEqual(sample(SCRIPT, "Emma", 88), sample(SCRIPT, "Emma", 88, line="bold"))

    def test_widest(self) -> None:
        self.assertLessEqual(self.read(sample(SCRIPT, "Happy Birthday Charlotte", 88, max_width_px=400)).shape[1], 401)

    def test_without_text(self) -> None:
        self.assertGreater(self.read(sample(SCRIPT, "", 64))[..., 3].max(), 200)
        self.assertEqual(0, self.read(sample(SCRIPT, "日", 64))[..., 3].max())

    def test_speed(self) -> None:
        sample(SCRIPT, "Emma", 88)
        start = process_time()
        sample(SCRIPT, "Emma!", 88)
        self.assertLess(process_time() - start, 0.3)

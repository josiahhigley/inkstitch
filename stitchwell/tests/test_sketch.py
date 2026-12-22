# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Photos which are drawn with lines: the styles "sketch" and "outline"."""

import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from stitchwell.artwork import Artwork
from stitchwell.digitize import chains, digitize, features, sketch, strokes
from stitchwell.digitize.flow import directions
from stitchwell.digitize.photo import People, Study, Tone
from stitchwell.digitize.picture import read_picture
from stitchwell.digitize.shapes import Maker
from stitchwell.fabrics import get_fabric
from stitchwell.model import PictureSettings
from stitchwell.tests.test_digitize_photo import assert_eyes, is_dark, pet_photo

COTTON = get_fabric("cotton")
WIDTH = 100.0


def flower() -> Tuple[np.ndarray, np.ndarray]:
    """Lightness and mask, 400 x 400: eight petals around a dark middle, which is as big as an eye."""
    light, mask = np.full((400, 400), 90, dtype=np.float32), np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(light, (200, 200), 30, 78, -1)
    cv2.circle(mask, (200, 200), 30, 1, -1)
    for angle in np.arange(8) * np.pi / 4:
        middle = int(200 + 90 * np.cos(angle)), int(200 + 90 * np.sin(angle))
        for image, value in ((light, 78), (mask, 1)):
            cv2.ellipse(image, middle, (85, 40), float(np.degrees(angle)), 0, 360, value, -1)
    cv2.circle(light, (200, 200), 12, 10, -1, cv2.LINE_AA)
    return light, mask > 0


class SketchTest(TestCase):
    directory: tempfile.TemporaryDirectory
    # a conversion takes some seconds, so several tests look at the same one
    done: Dict[str, Artwork]

    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.done = {}
        cv2.imwrite(cls.path("pet"), pet_photo()[..., ::-1])

    @classmethod
    def path(cls, name: str) -> str:
        return str(Path(cls.directory.name) / f"{name}.png")

    def convert(self, name: str, **settings) -> Artwork:
        key = repr((name, settings))
        if key not in self.done:
            self.done[key] = digitize(self.path(name), WIDTH, PictureSettings(**settings), COTTON)
        return self.done[key]

    def maker(self) -> Maker:
        return Maker(read_picture(self.path("pet"), WIDTH, None), COTTON)

    def test_sketch_is_light(self) -> None:
        artwork = self.convert("pet", style="sketch", color_count=3)
        self.assertLessEqual(len({shape.color for shape in artwork.shapes}), 3)
        self.assertLess(sum(shape.geometry.area for shape in artwork.shapes), 0.35 * artwork.width * artwork.height)
        self.assertEqual([], [shape for shape in artwork.shapes if shape.role == "fill" and shape.geometry.area > 60])
        assert_eyes(self, artwork)
        self.assertEqual("good", artwork.grade, artwork.advice)
        self.assertEqual("", artwork.advice)

    def test_outline_has_one_color(self) -> None:
        artwork = self.convert("pet", style="outline")
        self.assertEqual(1, len({shape.color for shape in artwork.shapes}))
        assert_eyes(self, artwork)

    def test_outline_has_the_beard(self) -> None:
        """In this style there are no lines with the thread of the hair, where it would be otherwise."""
        draw_pet = features.draw_pet
        # beside everything else
        beard = strokes.Stroke(np.array([[40.0, 60.0], [40.0, 160.0], [70.0, 60.0]]), np.full(3, 4.0))
        with patch.object(features, "draw_pet", lambda *args: replace(draw_pet(*args), beard=[beard])):
            with_beard = digitize(self.path("pet"), WIDTH, PictureSettings(style="outline"), COTTON)
        self.assertGreater(with_beard.shapes[0].geometry.area, self.convert("pet", style="outline").shapes[0].geometry.area + 5)

    def test_dark_photo_is_never_good(self) -> None:
        cv2.imwrite(self.path("dark"), (pet_photo(noise=10)[..., ::-1] * 0.3).astype(np.uint8))
        self.assertNotEqual("good", self.convert("dark", style="sketch", color_count=3).grade)

    def test_small_sketch_keeps_the_ears(self) -> None:
        """Short lines are left out, but never a piece of the outline."""
        artwork = digitize(self.path("pet"), 45, PictureSettings(style="sketch", color_count=3), COTTON)
        thread = unary_union([shape.geometry for shape in artwork.shapes])
        scale = artwork.height / (450 - 70)
        for x in (-95 * scale, 95 * scale):
            self.assertGreater(thread.intersection(Point(x, -artwork.height / 2 + 3).buffer(4)).area, 1.5)

    def test_lines_of_a_sketch_are_connected(self) -> None:
        """The thread is only cut a few times, although a sketch has a lot of lines."""
        artwork = self.convert("pet", style="sketch", color_count=3)
        cuts = sum(shape.d.count("M") for shape in artwork.shapes)
        self.assertLess(cuts, 25)

    def test_nose_is_not_connected_with_the_mouth(self) -> None:
        nose, mouth = np.array([[-3.0, 0.0], [3.0, 0.0]]), np.array([[-6.0, 1.0], [6.0, 1.0]])
        nothing = np.zeros(self.maker().picture.size, dtype=bool)
        for alone, expected in ((False, 1), (True, 2)):
            lines = [chains.Line(line.copy(), alone=alone) for line in (nose, mouth)]
            self.assertEqual(expected, len(chains.connected(lines, 2.2, nothing, self.maker())))
            # and none of them bends to the other one
            self.assertEqual(alone, bool(np.array_equal(lines[0].center, nose) and np.array_equal(lines[1].center, mouth)))
        # the thread between the two is cut, although it is short
        self.assertEqual({"1"}, {shape.params["min_jump_stitch_length_mm"] for shape in self.convert("pet", style="sketch", color_count=3).shapes})

    def test_chain_goes_back_on_its_own_line(self) -> None:
        """A comb: every tooth ends far from the next one, but the back of the comb leads there."""
        picture = read_picture(self.path("pet"), 40, None)
        hidden = np.zeros(picture.size, dtype=bool)
        comb = [np.array([[-12.0, 0.0], [12.0, 0.0]])] + [np.array([[x, 0.5], [x, 12.0]]) for x in (-10.0, 0.0, 10.0)]
        found = chains.connected([chains.Line(line) for line in comb], 1.5, hidden, Maker(picture, COTTON))
        self.assertEqual(1, len(found))
        shape = chains.to_shape(found, "#202020", COTTON)
        assert shape is not None
        self.assertEqual(1, shape.d.count("M"))

    def test_everything_is_in_the_picture(self) -> None:
        for settings in ({"style": "sketch", "color_count": 3}, {"style": "outline"}):
            artwork = self.convert("pet", **settings)
            for shape in artwork.shapes:
                left, top, right, bottom = shape.geometry.bounds
                self.assertLess(max(-left, right), artwork.width / 2 + 0.6, settings)
                self.assertLess(max(-top, bottom), artwork.height / 2 + 0.6, settings)

    def test_both_eyes_of_a_pet_look_alike(self) -> None:
        artwork = self.convert("pet", style="sketch", color_count=3)
        dark = unary_union([shape.geometry for shape in artwork.shapes if is_dark(shape.color)])
        scale = artwork.height / (450 - 70)
        left, right = (dark.intersection(Point(x * scale, (185 - 70) * scale - artwork.height / 2).buffer(7)).area for x in (-45, 45))
        self.assertLess(max(left, right) / min(left, right), 1.25)

    def test_eye_with_a_light_is_stitched(self) -> None:
        """It has a notch, which must not be a reason to leave it out."""
        maker = self.maker()
        ppm = maker.picture.pixels_per_mm
        for radius in (0.8, 1.5, 3.0, 5.0):
            eye = strokes.spot(features.with_light(radius * ppm, ppm) + 50 * ppm, maker)
            assert eye is not None, radius
            shape = chains.to_shape([[(eye, False)]], "#202020", COTTON)
            assert shape is not None, radius
            self.assertGreater(shape.geometry.area, 0.6 * np.pi * radius ** 2, radius)

    def test_open_mouth_has_short_stitches(self) -> None:
        """It is a spot like an eye, but as wide as an area."""
        ppm = self.maker().picture.pixels_per_mm
        across = np.linspace(-15, 15, 41)
        for slant in (0.0, 0.3):
            outline = np.vstack([np.stack([across, slant * across], axis=1), np.stack([across, slant * across + 9 - across ** 2 / 25], axis=1)[::-1]])
            mouth = strokes.spot(outline * ppm + 200, self.maker())
            assert mouth is not None
            for backwards in (False, True):
                points = chains._stitches_of(mouth, backwards, COTTON.satin_spacing / 2, True)
                lengths = np.hypot(*np.diff(points, axis=0).T)
                self.assertLess(lengths.max(), 5)
                # as much thread as in other areas, and it is everywhere
                area = chains._area_of(mouth).area
                self.assertAlmostEqual(1.0, lengths.sum() * COTTON.fill_spacing / area, delta=0.2)
                self.assertGreater(LineString(points).buffer(0.3).intersection(chains._area_of(mouth)).area, 0.98 * area)

    def test_flower_has_no_eye(self) -> None:
        light, mask = flower()
        self.assertEqual([], features.draw_pet(light, mask, [], 4.0).spots)

    def test_single_eye_is_beside_the_middle(self) -> None:
        """A bird which is seen from the side."""
        light, mask = np.full((300, 400), 80, dtype=np.float32), np.zeros((300, 400), dtype=np.uint8)
        cv2.ellipse(mask, (200, 150), (180, 110), 0, 0, 360, 1, -1)
        cv2.circle(light, (320, 120), 9, 10, -1, cv2.LINE_AA)
        spots = features.draw_pet(light, mask > 0, [], 4.0).spots
        self.assertEqual(1, len(spots))
        self.assertLess(float(np.hypot(*(spots[0].mean(axis=0) - (320, 120)))), 5)

    def test_parallel_lines_end_in_points(self) -> None:
        """Neighbours meet between their ends, like without lifting the pen.  Square steps look like a maze."""
        where = np.zeros((200, 200), dtype=bool)
        where[40:160, 40:160] = True
        lines = sketch.parallel(where, 12.0, 20.0)
        self.assertEqual(1, len(lines))
        steps = np.diff(lines[0], axis=0)
        places = lines[0][1:][np.hypot(*steps.T) > 0.5]
        steps = steps[np.hypot(*steps.T) > 0.5]
        cosines = (steps[1:] * steps[:-1]).sum(axis=1) / np.hypot(*steps[1:].T) / np.hypot(*steps[:-1].T)
        corners = places[:-1][cosines < 0.5]
        self.assertGreater(len(corners), 5)
        # a square step has two corners which are as far from each other as the lines
        self.assertGreater(float(np.hypot(*np.diff(corners, axis=0).T).min()), 20)

    @staticmethod
    def _skins(*colors: Tuple[float, float, float]) -> Tuple[People, List[Tone]]:
        where = np.ones((4, 4), dtype=bool)
        tones = [Tone(np.array(color), np.array(color), where) for color in colors]
        return People(tones, None, where, ~where, where), tones

    def test_only_dark_skin_has_a_tone(self) -> None:
        for colors, expected in ((((75.0, 14.0, 18.0),), 0), (((36.0, 14.0, 18.0),), 1), (((75.0, 14.0, 18.0), (36.0, 14.0, 18.0)), 1)):
            people, tones = self._skins(*colors)
            dark = sketch._dark_skins(people, 40.0)
            self.assertEqual(expected, len(dark), colors)
            self.assertTrue(all(tone is tones[-1] for tone in dark), colors)

    def test_neck_in_the_shade_is_skin(self) -> None:
        """It was hatched with orange zigzags like clothes."""
        ppm, size = 2.0, (400, 300)
        lab = np.zeros((*size, 3), dtype=np.float32)
        lab[...] = (80, -5, -20)
        cv2.rectangle(lab, (0, 280), (300, 400), (40.0, 10.0, -35.0), -1)
        cv2.rectangle(lab, (110, 180), (190, 300), (46.0, 21.0, 27.0), -1)
        cv2.ellipse(lab, (150, 130), (70, 90), 0, 0, 360, (72.0, 14.0, 18.0), -1)
        face = cv2.ellipse(np.zeros(size, dtype=np.uint8), (150, 130), (70, 90), 0, 0, 360, 1, -1) > 0
        everywhere, nowhere = np.ones(size, dtype=bool), np.zeros(size, dtype=bool)
        study = Study(ppm, everywhere, lab, np.ones(size), lab[..., 0], directions(lab, ppm), np.zeros(size), False)
        color = np.array((72.0, 14.0, 18.0))
        people = People([Tone(color, color, face)], None, face, nowhere, nowhere)
        plan = sketch.Plan(study, np.ones(size), np.ones(size), people, nowhere, nowhere, ppm)
        skin = sketch._skin_of(plan)
        self.assertGreater(skin[225:295, 115:185].mean(), 0.95)
        self.assertLess(skin[310:].mean(), 0.01)
        self.assertLess(skin[:200, :60].mean(), 0.01)

    def test_no_thread_for_a_handful_of_stitches(self) -> None:
        def layer(color: Tuple[float, float, float], length: float) -> Tuple[sketch.Layer, List[List[chains.Step]]]:
            return sketch.Layer(np.array(color)), [[(chains.Line(np.array([[0.0, 0.0], [length, 0.0]])), True)]]

        brown, light_brown, green, dark = (55.0, 20.0, 30.0), (62.0, 18.0, 32.0), (60.0, -40.0, 30.0), (20.0, 5.0, 5.0)
        kept = sketch._without_rare_threads([layer(light_brown, 40), layer(green, 60), layer(brown, 900), layer(dark, 3000)])
        self.assertEqual([tuple(found.color) for found, _chains in kept], [brown, dark])
        # what looks nearly the same is stitched with the other thread, and a green line would be wrong in brown
        self.assertEqual([len(parts) for _found, parts in kept], [2, 1])
        # the lines themselves stay, however few they are
        self.assertEqual(len(sketch._without_rare_threads([layer(green, 60), layer(dark, 50)])), 1)

    def test_no_stray_marks_in_a_face(self) -> None:
        """A short crease beside an eye looks like a mistake, the rim of glasses doesn't."""
        ppm, size = 4.0, (480, 400)
        light = np.full(size, 80.0, dtype=np.float32)
        for start, end in (((100, 150), (170, 150)), ((250, 150), (260, 150))):
            cv2.line(light, start, end, 10.0, 4, cv2.LINE_AA)
        # a wrinkle as wide as a part of the rim, but curled up
        cv2.ellipse(light, (120, 320), (10, 10), 0, 40, 320, 10.0, 4, cv2.LINE_AA)
        lab = np.dstack([light, np.zeros(size), np.zeros(size)]).astype(np.float32)
        everywhere, nowhere = np.ones(size, dtype=bool), np.zeros(size, dtype=bool)
        study = Study(ppm, everywhere, lab, np.ones(size), light, directions(lab, ppm), np.zeros(size), False)
        face = cv2.ellipse(np.zeros(size, dtype=np.uint8), (200, 240), (180, 230), 0, 0, 360, 1, -1) > 0
        for faces, expected in ((face, 1), (nowhere, 3)):
            people = People([], None, faces, nowhere, nowhere)
            plan = sketch.Plan(study, np.ones(size), np.ones(size), people, nowhere, nowhere, ppm)
            self.assertEqual(expected, len(sketch._pen_lines(plan, 0.5, True)))

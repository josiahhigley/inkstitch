# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

from stitchwell.artwork import Artwork
from stitchwell.digitize import convert, digitize, faces, grade, photo, subject
from stitchwell.digitize.background import add_margin
from stitchwell.digitize.memory import Memory
from stitchwell.digitize.picture import HIGHEST, LARGEST_AREA, ColorCounts, Picture, find_kind, read_picture
from stitchwell.fabrics import get_fabric
from stitchwell.model import PictureSettings

COTTON = get_fabric("cotton")
WIDTH = 100.0


def pet_photo(noise: float = 4.0) -> np.ndarray:
    """RGB, 600 x 450: a bright round head with two dark eyes, a nose and ears, in front of a blurred green garden."""
    random = np.random.default_rng(3)
    garden = cv2.resize(random.normal(0, 1, (9, 12)).astype(np.float32), (600, 450), interpolation=cv2.INTER_CUBIC)
    image = np.stack([55 + 14 * garden, 95 + 18 * garden, 45 + 10 * garden], axis=2).astype(np.float32)
    fur = (232, 214, 190)
    cv2.ellipse(image, (300, 420), (120, 150), 0, 0, 360, (215, 190, 160), -1, cv2.LINE_AA)
    for side in (-1, 1):
        ear = np.array([[300 + side * 105, 190], [300 + side * 95, 70], [300 + side * 25, 120]])
        cv2.fillPoly(image, [ear], (190, 150, 115), cv2.LINE_AA)
    cv2.circle(image, (300, 210), 115, fur, -1, cv2.LINE_AA)
    # light comes from the left
    shade = np.clip((np.arange(600) - 300) / 115, 0, 1)[None, :, None] * 38
    image -= shade * (np.linalg.norm(image - fur, axis=2) < 30)[..., None]
    for x in (255, 345):
        cv2.circle(image, (x, 185), 13, (35, 25, 22), -1, cv2.LINE_AA)
    cv2.ellipse(image, (300, 235), (20, 13), 0, 0, 360, (45, 32, 30), -1, cv2.LINE_AA)
    cv2.ellipse(image, (300, 255), (38, 22), 0, 20, 160, (70, 45, 40), 4, cv2.LINE_AA)
    return np.clip(image + random.normal(0, noise, image.shape), 0, 255).astype(np.uint8)


def noise_photo() -> np.ndarray:
    random = np.random.default_rng(5)
    return cv2.resize(random.integers(0, 256, (56, 75, 3), dtype=np.uint8), (600, 450), interpolation=cv2.INTER_CUBIC)


def is_dark(color: str) -> bool:
    return sum(int(color[start:start + 2], 16) for start in (1, 3, 5)) < 3 * 90


def assert_eyes(test: TestCase, artwork: Artwork) -> None:
    """There is something dark where both eyes are, and nothing dark between and above them."""
    dark = unary_union([shape.geometry for shape in artwork.shapes if is_dark(shape.color)])
    # the animal is as high as the picture was, from the ears at 70 to the lower edge at 450
    scale = artwork.height / (450 - 70)
    eye, top = 45 * scale, (185 - 70) * scale - artwork.height / 2
    found = [dark.intersection(Point(x, top).buffer(4)).area for x in (-eye, eye)]
    test.assertGreater(min(found), 2, "an eye is lost")
    test.assertLess(dark.intersection(Point(0, top - 3).buffer(3)).area, 2)


class PhotoTest(TestCase):
    directory: tempfile.TemporaryDirectory
    # a conversion takes a second or two, so several tests look at the same one
    done: Dict[Tuple[str, str], Artwork]

    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.done = {}
        for name, image in (("pet", pet_photo()), ("noise", noise_photo())):
            cv2.imwrite(cls.path(name), image[..., ::-1])

    @classmethod
    def path(cls, name: str) -> str:
        return str(Path(cls.directory.name) / f"{name}.png")

    def convert(self, name: str, **settings) -> Artwork:
        key = name, repr(settings)
        if key not in self.done:
            self.done[key] = digitize(self.path(name), WIDTH, PictureSettings(**settings), COTTON)
        return self.done[key]

    def test_subject_is_found(self) -> None:
        path = self.path("pet")
        picture = read_picture(path, WIDTH, None)
        self.assertEqual("photo", picture.kind)
        found = subject.find(picture, path, PictureSettings())
        self.assertEqual("cut", found.kind)
        height, width = found.mask.shape
        for x, y in ((300, 210), (300, 110), (220, 210), (205, 100), (395, 100), (300, 400)):
            self.assertTrue(found.mask[y * height // 450, x * width // 600], (x, y))
        for x, y in ((40, 40), (560, 200), (60, 420)):
            self.assertFalse(found.mask[y * height // 450, x * width // 600], (x, y))
        # one piece without islands of garden
        self.assertEqual(2, cv2.connectedComponents(found.mask.astype(np.uint8))[0])

    def test_pale_animal_has_dark_eyes(self) -> None:
        """Its few dark places get lighter with the fur around them, but its eyes need a dark thread."""
        with patch.object(photo, "_clear_colors", lambda colors, *_args: np.maximum(colors, (55, -128, -128))):
            assert_eyes(self, digitize(self.path("pet"), WIDTH, PictureSettings(style="filled"), COTTON))

    def test_eyes_are_never_red(self) -> None:
        """The dark thread gets its color from every dark place, for example from the shadows of a red collar."""
        def red_shadows(colors: np.ndarray, *_args: Any) -> np.ndarray:
            return np.where(colors[:, :1] == colors[:, 0].min(), (18.0, 45.0, 28.0), colors)

        with patch.object(photo, "_clear_colors", red_shadows):
            artwork = digitize(self.path("pet"), WIDTH, PictureSettings(style="filled"), COTTON)
        dark = min((shape.color for shape in artwork.shapes), key=lambda color: sum(bytes.fromhex(color[1:])))
        red, green, _blue = bytes.fromhex(dark[1:])
        self.assertLess(red - green, 35, dark)
        assert_eyes(self, artwork)

    def test_unclear_subject_gets_a_frame(self) -> None:
        picture = read_picture(self.path("pet"), WIDTH, None)
        # the same picture everywhere: there is nothing special to look at
        picture.lab = np.tile(picture.lab[:80, :80], (12, 12, 1))[:picture.size[0], :picture.size[1]]
        picture.rgb = np.tile(picture.rgb[:80, :80], (12, 12, 1))[:picture.size[0], :picture.size[1]]
        picture.glance = picture.look = None
        found = subject.find(picture, self.path("pet"), PictureSettings())
        self.assertEqual("frame", found.kind)
        self.assertGreater(found.mask.mean(), 0.3)
        self.assertFalse(found.mask[0, 0])

    def test_filled_photo_is_clean(self) -> None:
        artwork = self.convert("pet", color_count=5)
        self.assertTrue(artwork.background_removed)
        self.assertLessEqual(len({shape.color for shape in artwork.shapes}), 5)
        self.assertLess(len(artwork.shapes), 60)
        crumbs = [shape for shape in artwork.shapes if shape.role == "fill" and shape.geometry.area < 9]
        self.assertEqual([], crumbs)
        self.assertFalse([shape.color for shape in artwork.shapes if self._is_green(shape.color)])
        assert_eyes(self, artwork)

    def test_filled_photo_has_calm_areas(self) -> None:
        """Large areas with the eyes on top, no strokes and no patches in the fur."""
        artwork = self.convert("pet", color_count=5)
        areas = [shape for shape in artwork.shapes if shape.role != "run"]
        self.assertLess(len(areas), 12)
        self.assertLessEqual(sum(shape.role == "run" for shape in artwork.shapes), 1)
        self.assertGreater(min(shape.geometry.area for shape in areas), 9)
        # the dark thread is only used for the face
        dark = unary_union([shape.geometry for shape in artwork.shapes if is_dark(shape.color)])
        self.assertLess(dark.area, 0.05 * artwork.width * artwork.height)
        self.assertLess(dark.bounds[3], 0.1 * artwork.height)

    def test_subject_is_as_wide_as_asked(self) -> None:
        for settings in ({"color_count": 5}, {"style": "sketch", "color_count": 3}, {"style": "outline"}):
            for width in (60.0, WIDTH):
                artwork = digitize(self.path("pet"), width, PictureSettings(**settings), COTTON)
                left, _top, right, _bottom = unary_union([shape.geometry for shape in artwork.shapes]).bounds
                self.assertLess(abs(right - left - width), 1, (settings, width))
                self.assertLess(abs(artwork.width - width), 1, (settings, width))
                # where the animal is in the photo: from the left to the right edge of the body, from the ears to the lower edge
                np.testing.assert_allclose(artwork.part, [180 / 600, 70 / 450, 420 / 600, 1], atol=0.03, err_msg=str((settings, width)))

    def test_same_photo_as_jpeg(self) -> None:
        """Somebody saves the photo again, and the design is nearly the same."""
        # with less noise it would be clip art as a JPEG file
        photo, copy = pet_photo(noise=8)[..., ::-1], str(Path(self.directory.name) / "copy.jpg")
        cv2.imwrite(self.path("original"), photo)
        cv2.imwrite(copy, photo, [cv2.IMWRITE_JPEG_QUALITY, 85])
        first = self.convert("original", color_count=5)
        second = digitize(copy, WIDTH, PictureSettings(color_count=5), COTTON)
        self.assertAlmostEqual(first.height, second.height, delta=1)
        self.assertEqual(len({shape.color for shape in first.shapes}), len({shape.color for shape in second.shapes}))
        same = 0.0
        for shape in first.shapes:
            for other in second.shapes:
                if shape.role != "run" != other.role and self._distance(shape.color, other.color) < 25:
                    same += shape.geometry.buffer(0).intersection(other.geometry.buffer(0)).area
        self.assertGreater(same, 0.85 * unary_union([shape.geometry.buffer(0) for shape in first.shapes]).area)

    @staticmethod
    def _distance(first: str, second: str) -> float:
        """0...441"""
        return float(np.linalg.norm([int(first[start:start + 2], 16) - int(second[start:start + 2], 16) for start in (1, 3, 5)]))

    @staticmethod
    def _is_green(color: str) -> bool:
        red, green, blue = (int(color[start:start + 2], 16) for start in (1, 3, 5))
        return green > red + 15 and green > blue + 15

    def test_everything_is_in_the_picture(self) -> None:
        artwork = self.convert("pet", color_count=5)
        for shape in artwork.shapes:
            left, top, right, bottom = shape.geometry.bounds
            self.assertLess(max(-left, right), artwork.width / 2 + 0.6)
            self.assertLess(max(-top, bottom), artwork.height / 2 + 0.6)

    def test_noise_gets_a_bad_grade(self) -> None:
        artwork = self.convert("noise")
        self.assertEqual("poor", artwork.grade)
        self.assertTrue(artwork.advice.endswith("."))

    def test_grade_measures_what_is_lost(self) -> None:
        path = self.path("pet")
        picture = read_picture(path, WIDTH, None)
        artwork = digitize(path, WIDTH, PictureSettings(background="keep"), COTTON)
        whole = grade.measure(picture, artwork, COTTON)
        artwork.shapes = [shape for shape in artwork.shapes if not is_dark(shape.color)]
        without_eyes = grade.measure(picture, artwork, COTTON)
        self.assertLess(without_eyes.details, whole.details - 0.1)

    def tower(self) -> str:
        """A bright narrow thing in a wide garden."""
        image = cv2.resize(pet_photo(), (900, 600))
        garden = image[:, :200]
        image = np.concatenate([garden, garden[:, ::-1]] * 3, axis=1)
        cv2.rectangle(image, (570, 60), (612, 560), (236, 226, 214), -1, cv2.LINE_AA)
        for y in range(120, 540, 90):
            cv2.circle(image, (591, y), 11, (150, 30, 30), -1, cv2.LINE_AA)
        path = self.path("tower")
        cv2.imwrite(path, image[..., ::-1])
        return path

    def test_work_for_a_narrow_subject(self) -> None:
        """At 100 mm it is much higher than every hoop.  That needs minutes and gigabytes if somebody isn't careful."""
        passes: List[int] = []
        convert_once = convert._convert

        def count(picture: Picture, *args: Any) -> Artwork:
            passes.append(picture.lab.shape[0] * picture.lab.shape[1])
            return convert_once(picture, *args)

        for style in ("sketch", "filled"):
            passes.clear()
            with patch.object(convert, "_convert", count):
                artwork = digitize(self.tower(), WIDTH, PictureSettings(style=style), COTTON)
            self.assertTrue(artwork.shapes)
            self.assertLess(artwork.height, HIGHEST + 1)
            self.assertLessEqual(len(passes), 4, style)
            self.assertLess(max(passes), 1.5 * LARGEST_AREA, style)

    def test_everything_is_looked_for_once(self) -> None:
        """Every style and every size of a photo asks for the same subject, and that takes longer than all the rest."""
        with patch.object(subject, "_known", Memory(12)), patch.object(faces, "_known", Memory(40)), \
                patch.object(subject, "_look_at_all", wraps=subject._look_at_all) as look:
            for width, style in ((WIDTH, "sketch"), (WIDTH, "filled"), (WIDTH, "outline")):
                digitize(self.path("pet"), width, PictureSettings(style=style), COTTON)
            count = look.call_count
            digitize(self.path("pet"), 90, PictureSettings(style="sketch", detail=0.7), COTTON)
        self.assertLessEqual(count, 3)
        self.assertLessEqual(look.call_count, count + 1)

    def test_few_colors_make_no_clip_art(self) -> None:
        """Something white on a dark table: nearly everything has two colors, but hardly a pixel has exactly the same one as another."""
        picture = read_picture(self.path("pet"), WIDTH, None)
        rgba = np.dstack([picture.rgb, np.full(picture.size, 255, dtype=np.uint8)])
        for exact, kind in ((0.26, "photo"), (0.6, "flat")):
            self.assertEqual(kind, find_kind(picture, ColorCounts(0.06, exact, 0.62), rgba))

    def test_copies_are_the_same_in_every_size(self) -> None:
        first, second = (read_picture(self.path("pet"), width, None) for width in (30.0, 160.0))
        np.testing.assert_array_equal(first.glance, second.glance)
        np.testing.assert_array_equal(first.look, second.look)

    def test_eyes_are_at_the_same_place_in_every_size(self) -> None:
        places = []
        for width in (60.0, 85.0, 100.0, 130.0):
            picture = read_picture(self.path("pet"), width, None)
            photo.pets_of(picture, photo.look_at(picture, self.path("pet"), PictureSettings(), Artwork(width, width, [])))
            assert picture.pets
            left, top, right, bottom = picture.region
            share = np.array([right - left, bottom - top]) / picture.size[::-1]
            places.append([(left, top) + (spot.middle + 0.5) * share for spot in (*picture.pets[0].eyes, picture.pets[0].nose) if spot])
        self.assertEqual(3, len(places[0]))
        for other in places[1:]:
            np.testing.assert_allclose(places[0], other, atol=1e-3)
        # where pet_photo() has them
        np.testing.assert_allclose(places[0], np.array([(255, 185), (345, 185), (300, 235)]) / (600, 450), atol=0.012)

    def test_margin_is_around_every_copy(self) -> None:
        image = np.zeros((300, 400, 4), dtype=np.uint8)
        cv2.circle(image, (200, 150), 140, (40, 80, 160, 255), -1)
        cv2.imwrite(self.path("ball"), image)
        picture = read_picture(self.path("ball"), WIDTH, None)
        before = np.array(picture.close_look.shape[:2]) / picture.size
        add_margin(picture, None)
        np.testing.assert_allclose(before, np.array(picture.close_look.shape[:2]) / picture.size, rtol=0.003)

    def test_nothing_to_stitch(self) -> None:
        artwork = Artwork(50, 50, [])
        picture = read_picture(self.path("pet"), WIDTH, None)
        grade.judge(picture, artwork, PictureSettings(), COTTON)
        self.assertEqual("poor", artwork.grade)
        self.assertTrue(artwork.advice)

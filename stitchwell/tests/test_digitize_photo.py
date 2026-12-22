# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import tempfile
from pathlib import Path
from typing import Dict, Tuple
from unittest import TestCase

import cv2
import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

from stitchwell.artwork import Artwork
from stitchwell.digitize import chains, digitize, grade, subject
from stitchwell.digitize.picture import read_picture
from stitchwell.digitize.shapes import Maker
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

    def assert_eyes(self, artwork: Artwork) -> None:
        """There is something dark where both eyes are, and nothing dark between and above them."""
        dark = unary_union([shape.geometry for shape in artwork.shapes if is_dark(shape.color)])
        # the animal is as high as the picture was, from the ears at 70 to the lower edge at 450
        scale = artwork.height / (450 - 70)
        eye, top = 45 * scale, (185 - 70) * scale - artwork.height / 2
        found = [dark.intersection(Point(x, top).buffer(4)).area for x in (-eye, eye)]
        self.assertGreater(min(found), 2, "an eye is lost")
        self.assertLess(dark.intersection(Point(0, top - 3).buffer(3)).area, 2)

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

    def test_unclear_subject_gets_a_frame(self) -> None:
        picture = read_picture(self.path("pet"), WIDTH, None)
        # the same picture everywhere: there is nothing special to look at
        picture.lab = np.tile(picture.lab[:80, :80], (12, 12, 1))[:picture.size[0], :picture.size[1]]
        picture.rgb = np.tile(picture.rgb[:80, :80], (12, 12, 1))[:picture.size[0], :picture.size[1]]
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
        self.assert_eyes(artwork)

    @staticmethod
    def _is_green(color: str) -> bool:
        red, green, blue = (int(color[start:start + 2], 16) for start in (1, 3, 5))
        return green > red + 15 and green > blue + 15

    def test_sketch_is_light(self) -> None:
        artwork = self.convert("pet", style="sketch", color_count=3)
        self.assertLessEqual(len({shape.color for shape in artwork.shapes}), 3)
        self.assertLess(sum(shape.geometry.area for shape in artwork.shapes), 0.35 * artwork.width * artwork.height)
        self.assertEqual([], [shape for shape in artwork.shapes if shape.role == "fill" and shape.geometry.area > 60])
        self.assert_eyes(artwork)
        self.assertEqual("good", artwork.grade, artwork.advice)
        self.assertEqual("", artwork.advice)

    def test_outline_has_one_color(self) -> None:
        artwork = self.convert("pet", style="outline")
        self.assertEqual(1, len({shape.color for shape in artwork.shapes}))
        self.assert_eyes(artwork)

    def test_everything_is_in_the_picture(self) -> None:
        for settings in ({"color_count": 5}, {"style": "sketch", "color_count": 3}, {"style": "outline"}):
            artwork = self.convert("pet", **settings)
            for shape in artwork.shapes:
                left, top, right, bottom = shape.geometry.bounds
                self.assertLess(max(-left, right), artwork.width / 2 + 0.6, settings)
                self.assertLess(max(-top, bottom), artwork.height / 2 + 0.6, settings)

    def test_noise_gets_a_bad_grade(self) -> None:
        artwork = self.convert("noise")
        self.assertEqual("poor", artwork.grade)
        self.assertTrue(artwork.advice.endswith("."))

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

    def test_grade_measures_what_is_lost(self) -> None:
        path = self.path("pet")
        picture = read_picture(path, WIDTH, None)
        artwork = digitize(path, WIDTH, PictureSettings(background="keep"), COTTON)
        whole = grade.measure(picture, artwork, COTTON)
        artwork.shapes = [shape for shape in artwork.shapes if not is_dark(shape.color)]
        without_eyes = grade.measure(picture, artwork, COTTON)
        self.assertLess(without_eyes.details, whole.details - 0.1)

    def test_nothing_to_stitch(self) -> None:
        artwork = Artwork(50, 50, [])
        picture = read_picture(self.path("pet"), WIDTH, None)
        grade.judge(picture, artwork, PictureSettings(), COTTON)
        self.assertEqual("poor", artwork.grade)
        self.assertTrue(artwork.advice)

    def test_lines_of_a_sketch_are_connected(self) -> None:
        """The thread is only cut a few times, although a sketch has a lot of lines."""
        artwork = self.convert("pet", style="sketch", color_count=3)
        cuts = sum(shape.d.count("M") for shape in artwork.shapes)
        self.assertLess(cuts, 25)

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

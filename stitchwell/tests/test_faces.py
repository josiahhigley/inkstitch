# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Faces of people and animals: who it is, what is drawn, and the threads for skin, hair and beards."""

import tempfile
from pathlib import Path
from typing import List, Optional, Tuple
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from stitchwell.digitize import faces, features, photo, sketch
from stitchwell.digitize.chains import Line
from stitchwell.digitize.faces import Face
from stitchwell.digitize.memory import Memory
from stitchwell.digitize.picture import Picture, read_picture

Color = Tuple[int, int, int]
SKIN: Color = (226, 178, 150)
SHADE: Color = (165, 120, 97)
GRAY: Color = (176, 176, 178)
DARK: Color = (48, 36, 32)
# pixels: from one eye to the other one
APART = 160


def face_at(x: float, y: float, score: float = 0.95, apart: float = APART) -> Face:
    points = np.array([[-0.5, 0], [0.5, 0], [0, 0.55], [-0.4, 1.05], [0.4, 1.05]]) * apart + (x, y)
    return Face(x - 1.05 * apart, y - 0.95 * apart, 2.1 * apart, 2.7 * apart, points, score)


def portrait(mouth: Optional[Color] = None, chin: Color = SKIN, lip: Color = SKIN) -> features.Features:
    """What is drawn for a face of 60 mm.  mouth: between open lips, chin and lip: the color of the skin there"""
    image = np.full((600, 500, 3), (120, 150, 180), dtype=np.uint8)
    cv2.ellipse(image, (250, 280), (180, 240), 0, 0, 360, SKIN, -1, cv2.LINE_AA)
    x, y = 250, 200
    cv2.ellipse(image, (x, y + 250), (120, 60), 0, 0, 360, chin, -1, cv2.LINE_AA)
    cv2.ellipse(image, (x, y + 130), (70, 20), 0, 0, 360, lip, -1, cv2.LINE_AA)
    for side in (-1, 1):
        cv2.circle(image, (x + side * APART // 2, y), 12, DARK, -1, cv2.LINE_AA)
    # the lips, the corners are the highest places
    down = int(1.05 * APART)
    curve = [(x + int(0.4 * APART * share), y + down + int(25 * (1 - share ** 2))) for share in np.linspace(-1, 1, 21)]
    if mouth:
        cv2.fillPoly(image, [np.array(curve)], mouth, cv2.LINE_AA)
        cv2.line(image, curve[0], curve[-1], (150, 70, 70), 3, cv2.LINE_AA)
    cv2.polylines(image, [np.array(curve)], False, (150, 70, 70), 4, cv2.LINE_AA)
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "face.png")
        cv2.imwrite(path, image[..., ::-1])
        picture: Picture = read_picture(path, 60, None)
    return features.draw(picture, face_at(x, y).moved(0, 0, picture.size[1] / 500))


def chroma_of(rgb: Color) -> np.ndarray:
    lab: np.ndarray = cv2.cvtColor(np.array([[rgb]], dtype=np.float32) / 255, cv2.COLOR_RGB2Lab)[0, 0]
    return lab


class FinderTest(TestCase):
    """The scores are made up: nobody's photo belongs into this repository."""

    def find(self, scores: List[float], mirrored: List[float]) -> List[Face]:
        """scores: from the whole picture to the smallest one"""
        picture = np.zeros((400, 600, 3), dtype=np.uint8)
        picture[:, :10] = 255
        sizes = [round(faces.LOOK_AT * factor) for factor in faces.SIZES]

        def look(rgb: np.ndarray, look_at: int, _lowest: float) -> List[Face]:
            in_mirror = not rgb[0, 0].any()
            return [face_at(400 if in_mirror else 200, 150, (mirrored if in_mirror else scores)[sizes.index(look_at)], 60)]
        with patch.object(faces, "_find_once", look), patch.object(faces, "_known", Memory(1)):
            return faces.find(picture)

    def test_person(self) -> None:
        [face] = self.find([0.95, 0.94, 0.93, 0.9], [0.94, 0.94, 0.92, 0.6])
        self.assertTrue(face.person)
        self.assertAlmostEqual(200, face.points[:2, 0].mean())

    def test_dog_with_the_score_of_a_person(self) -> None:
        """It is one in some sizes only, or only if it looks to this side."""
        for scores, mirrored in (([0.87, 0.87, 0.84, 0.83], [0.82, 0.8, 0.8, 0.82]), ([0.9, 0.75, 0.7, 0.7], [0.74, 0.72, 0.9, 0.7])):
            [face] = self.find(scores, mirrored)
            self.assertFalse(face.person, scores)
            self.assertGreaterEqual(face.score, faces.ANIMAL)


class PersonTest(TestCase):
    def test_closed_mouth_is_friendly(self) -> None:
        found = portrait()
        mouth = max(found.lines, key=lambda stroke: float(stroke.points[:, 1].mean())).points
        self.assertGreater(mouth[len(mouth) // 2, 1], mouth[[0, -1], 1].max())
        self.assertEqual([], found.beard)

    def test_open_mouth(self) -> None:
        for color, white, spots in (((240, 238, 232), 1, 0), (DARK, 0, 1)):
            closed, found = portrait(), portrait(color)
            self.assertEqual((white, spots), (len(found.white) - len(closed.white), len(found.spots) - len(closed.spots)), color)

    def test_beard(self) -> None:
        self.assertEqual(1, len(portrait(chin=GRAY).beard))
        self.assertEqual(2, len(portrait(chin=GRAY, lip=GRAY).beard))
        # a shadow has the color of the skin
        self.assertEqual([], portrait(chin=SHADE, lip=SHADE).beard)

    def test_dark_moustache_is_a_bold_line(self) -> None:
        widest = [max(float(stroke.widths.max()) for stroke in found.lines) for found in (portrait(), portrait(lip=DARK))]
        self.assertGreater(widest[1], 2 * widest[0])

    def head(self, top: Color, side: Color) -> np.ndarray:
        """The color of the hair of somebody with dark skin, Lab."""
        lab = np.full((400, 400, 3), chroma_of((90, 110, 160)), dtype=np.float32)
        where = np.zeros((400, 400), dtype=np.uint8)
        cv2.ellipse(where, (200, 210), (110, 160), 0, 0, 360, 1, -1)
        lab[where > 0] = chroma_of(side)
        lab[(where > 0) & (np.hypot(*(np.mgrid[0:400, 0:400] - np.array([70, 200])[:, None, None])) < 85)] = chroma_of(top)
        skin = np.array([43.0, 26.0, 22.0])
        face = Face(110, 120, 180, 230, np.zeros((5, 2)), 0.95)
        lab[face.oval((400, 400), 0.95, 1.0, 1.0)] = skin
        color, _where = faces.hair_of(lab, face, skin, where > 0)
        assert color is not None
        return color

    def test_dark_hair_in_the_sun_is_still_dark(self) -> None:
        self.assertLess(self.head((236, 218, 208), (40, 30, 28))[0], 50)
        # white hair is nowhere dark
        self.assertGreater(self.head((236, 234, 230), (205, 204, 202))[0], 70)

    def test_eyes_have_a_dark_thread(self) -> None:
        """The only dark color of the photo is the least important one, and teeth need a thread too."""
        size = (40, 40)
        seen = np.ones(size, dtype=bool)
        calm = np.full((*size, 3), (45.0, 73.0, 61.0), dtype=np.float32)
        study = photo.Study(4.0, seen, calm, np.ones(size), calm[..., 0], np.zeros((*size, 2)), np.zeros(size), False)
        skin = np.array([82.0, 13.0, 14.0])
        where = np.zeros(size, dtype=bool)
        where[:20] = True
        palette = np.array([[45.0, 73.0, 61.0], [64.0, 33.0, 28.0], [20.0, 0.0, 0.0]])
        with patch.object(photo, "_palette", lambda *_args, **_kwargs: palette):
            chosen, colors = photo._colors_to_find(calm, study, [photo.Tone(skin, skin, where)], 4, True)
        self.assertEqual((1, 4), (len(chosen), len(colors)))
        self.assertLess(colors[:, 0].min(), photo.INK)
        self.assertGreater(colors[:, 0].max(), 90)

    def test_eyes_leave_room_for_hair(self) -> None:
        """Three people have more eyes and mouths than there should be pieces."""
        def chain(weight: float) -> list:
            return [(Line(np.array([[0.0, 0.0], [20.0, 0.0]]), weight=weight), False)]
        ink, hair = [chain(np.inf) for _piece in range(30)], [chain(4.0) for _piece in range(6)]
        sketch._drop_small_pieces([ink, hair])
        self.assertEqual((30, 6), (len(ink), len(hair)))


class AnimalTest(TestCase):
    PPM = 6.0

    def draw(self, eyes: List[Tuple[int, int]], noses: List[Tuple[int, int]], heads: List[Tuple[int, int]],
             lightness: float = 12.0, ppm: float = PPM) -> features.Features:
        """Heads of 200 pixels with dark spots.  lightness: of these, the fur has 80"""
        light, mask = np.full((400, 900), 80, dtype=np.float32), np.zeros((400, 900), dtype=np.uint8)
        for head in heads:
            cv2.circle(mask, head, 100, 1, -1)
        for places, radius in ((eyes, 11), (noses, 13)):
            for place in places:
                cv2.circle(light, place, radius, lightness, -1, cv2.LINE_AA)
        found = [face_at(x, y - 25, 0.7, 70) for x, y in heads]
        return features.draw_pet(light, mask > 0, found, ppm)

    def test_two_dogs_have_two_faces(self) -> None:
        found = self.draw([(165, 175), (235, 175), (665, 175), (735, 175)], [(200, 240), (700, 240)], [(200, 200), (700, 200)])
        self.assertEqual([2, 2], [len(pet.eyes) for pet in found.pets])
        # two eyes and a nose
        self.assertEqual(6, len(found.spots))

    def test_eye_at_the_outline(self) -> None:
        """A dog which looks a little to the side: the second eye is as high as the first one, so it isn't the nose."""
        found = self.draw([(212, 175), (284, 175)], [(250, 235)], [(200, 200)], 42.0)
        self.assertEqual([2], [len(pet.eyes) for pet in found.pets])
        self.assertEqual(3, len(found.spots))

    def test_size_of_the_design_changes_no_face(self) -> None:
        """From 60 to 300 mm: the same eyes, or none.  Dark patches of a fur must not become a face only because they get larger."""
        eyes, heads = [(165, 175), (235, 175)], [(200, 200)]
        for noses, lightness, count in (([(200, 240)], 30.0, 1), ([], 44.0, 0)):
            found = [self.draw(eyes, noses, heads, lightness, ppm) for ppm in (15.0, 9.0, 6.0, 3.0)]
            self.assertEqual([count] * 4, [len(drawn.pets) for drawn in found])
            for drawn in found[1:]:
                for pet, same in zip(found[0].pets, drawn.pets):
                    np.testing.assert_array_equal([eye.middle for eye in pet.eyes], [eye.middle for eye in same.eyes])

    def test_of_two_noses_the_lower_one_is_a_mouth(self) -> None:
        nose = self.draw([(165, 175), (235, 175)], [(200, 218), (200, 255)], [(200, 200)]).pets[0].nose
        assert nose is not None
        self.assertAlmostEqual(218, nose.middle[1], delta=3)

    def test_dog_from_the_side_has_one_eye(self) -> None:
        found = self.draw([(225, 180)], [(290, 215)], [(200, 200)])
        self.assertEqual([1], [len(pet.eyes) for pet in found.pets])
        self.assertEqual(2, len(found.spots))
        self.assertLess(float(np.hypot(*(found.spots[0].mean(axis=0) - (225, 180)))), 5)

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from typing import Any, List, Optional, Sequence, Tuple
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from stitchwell.artwork import Artwork, ArtShape
from stitchwell.digitize import grade, photo, remarks
from stitchwell.digitize.color import to_lab
from stitchwell.digitize.faces import Face
from stitchwell.digitize.picture import Picture
from stitchwell.fabrics import get_fabric
from stitchwell.model import PictureSettings
from stitchwell.units import LENGTH

COTTON = get_fabric("cotton")
WHITE, RED, BLUE, GREEN, BLACK = "#ffffff", "#d02030", "#2040b0", "#30a050", "#101010"
SKIN, FUR, SHADOW = "#e0b090", "#e8d8c0", "#503828"
# pixels per mm of all pictures here
SCALE = 5

Colored = Tuple[str, Polygon]


def picture_of(areas: Sequence[Colored], kind: str = "flat", size: Tuple[int, int] = (100, 100), ground: str = WHITE,
               opaque: Optional[Polygon] = None) -> Picture:
    """size: width and height in mm.  The coordinates start in the middle, like the ones of shapes."""
    width, height = size
    image = np.full((height * SCALE, width * SCALE, 3), _rgb(ground), dtype=np.uint8)
    for color, area in areas:
        _fill(image, area, _rgb(color))
    seen = None
    if opaque is not None:
        seen = np.zeros(image.shape[:2], dtype=np.uint8)
        _fill(seen, opaque, 1)
    return Picture(image, to_lab(image), None if seen is None else seen > 0, SCALE, width, height, kind,
                   plain=to_lab(np.full((1, 1, 3), _rgb(ground), dtype=np.uint8))[0, 0] if kind == "flat" and seen is None else None)


def _rgb(color: str) -> List[int]:
    return [int(color[start:start + 2], 16) for start in (1, 3, 5)]


def _fill(image: np.ndarray, area: Polygon, value: Any) -> None:
    middle = np.array([image.shape[1], image.shape[0]]) / 2 - 0.5
    cv2.fillPoly(image, [(np.array(area.exterior.coords) * SCALE + middle).round().astype(np.int32)], value)


def shape(area: BaseGeometry, color: str) -> ArtShape:
    return ArtShape(color, "", "fill", area)


def lines_of(areas: Sequence[Colored], color: Optional[str] = None) -> List[Colored]:
    return [(color or own, area.exterior.buffer(0.6)) for own, area in areas]


def face_at(x: float, y: float, height: float, picture: Picture, score: float = 0.95) -> Face:
    """height in mm.  Its eyes and its mouth are where features_of() has them."""
    middle = np.array(picture.size[::-1]) / 2 - 0.5
    points = np.array([[-0.2, -0.12], [0.2, -0.12], [0, 0.05], [-0.15, 0.22], [0.15, 0.22]]) * height + (x, y)
    return Face(float((x - 0.4 * height) * SCALE + middle[0]), float((y - 0.5 * height) * SCALE + middle[1]), 0.8 * height * SCALE, height * SCALE,
                points * SCALE + middle, score)


def features_of(x: float, y: float, height: float) -> List[Colored]:
    eyes = [(SHADOW, Point(x + side * 0.2 * height, y - 0.12 * height).buffer(0.05 * height)) for side in (-1, 1)]
    return [*eyes, (SHADOW, box(x - 0.15 * height, y + 0.2 * height, x + 0.15 * height, y + 0.24 * height))]


class GradeTest(TestCase):
    def judge(self, picture: Picture, shapes: Sequence[Colored], fabric: str = "cotton", notes: Sequence[str] = (), words: Sequence[str] = (),
              **settings) -> Artwork:
        result = Artwork(picture.width_mm, picture.height_mm, [shape(area, color) for color, area in shapes], list(notes), list(words))
        grade.judge(picture, result, PictureSettings(**settings), get_fabric(fabric))
        self.assertEqual(result.grade == "good", result.advice == "")
        return result

    def assert_grade(self, wanted: str, advice: str, result: Artwork) -> None:
        self.assertEqual((wanted, advice), (result.grade, result.advice))


FLAG = [(RED, box(-40, -30, 40, 0)), (BLUE, box(-40, 0, 40, 30)), (BLACK, Point(0, 0).buffer(12))]


class FlatTest(GradeTest):
    def test_nothing_is_left(self) -> None:
        self.assert_grade("poor", grade.NOTHING_LEFT, self.judge(picture_of(FLAG), []))
        self.assert_grade("poor", grade.NOTHING_LEFT, self.judge(picture_of(FLAG), [(RED, Polygon())]))
        self.assert_grade("poor", "All of it is background.", self.judge(picture_of(FLAG), [], notes=["All of it is background."]))

    def test_everything_is_there(self) -> None:
        self.assert_grade("good", "", self.judge(picture_of(FLAG), FLAG))
        self.assert_grade("good", "", self.judge(picture_of(FLAG), FLAG, fabric="towel"))

    def test_one_shape_of_one_color(self) -> None:
        """There is nothing small in it which could get lost."""
        star = [(BLUE, Point(0, 0).buffer(40))]
        self.assert_grade("good", "", self.judge(picture_of(star), star))

    def test_missing_part(self) -> None:
        self.assert_grade("poor", grade.MISSING, self.judge(picture_of(FLAG), FLAG[:1]))
        dots = [(GREEN, box(-40, 35, -22, 47))]
        self.assert_grade("fair", grade.MISSING, self.judge(picture_of([*FLAG, *dots, (RED, box(20, 32, 40, 48))]), FLAG))

    def test_what_is_transparent_is_not_missing(self) -> None:
        """There are colors below it, but nobody has seen them."""
        circle = Point(0, 0).buffer(35)
        picture = picture_of([(RED, box(-50, -50, 50, 50)), (BLACK, Point(0, 0).buffer(10))], opaque=circle)
        self.assert_grade("good", "", self.judge(picture, [(RED, circle), (BLACK, Point(0, 0).buffer(10))]))

    def test_empty_margin_moves_nothing(self) -> None:
        """An empty margin around the picture makes the image bigger, but not width_mm."""
        picture = picture_of(FLAG, size=(120, 120))
        picture.width_mm = picture.height_mm = 100.0
        self.assert_grade("good", "", self.judge(picture, FLAG))

    def test_blurry_rim_of_a_line(self) -> None:
        """It fades far beyond the thread, but nothing is missing.  A pale line next to it is another part."""
        places = range(-30, 31, 15)
        lines = [(BLACK, box(-40, y - 1.6, 40, y + 1.6)) for y in places]
        thread = [(BLACK, box(-40, y - 1.2, 40, y + 1.2)) for y in places]
        picture = picture_of(lines)
        picture.rgb = cv2.GaussianBlur(picture.rgb, (0, 0), 0.5 * SCALE)
        picture.lab = to_lab(picture.rgb)
        self.assert_grade("good", "", self.judge(picture, thread))
        self.assertLess(grade.measure(picture, Artwork(100, 100, [shape(area, color) for color, area in thread]), COTTON).missing, 0.02)
        # a pencil or a crayon has an even wider rim
        picture = picture_of(lines, "drawing")
        picture.rgb = cv2.GaussianBlur(picture.rgb, (0, 0), 0.65 * SCALE)
        picture.lab = to_lab(picture.rgb)
        self.assert_grade("good", "", self.judge(picture, thread))
        beside = [(RED, box(-40, y + 1.6, 40, y + 2.8)) for y in places]
        self.assertEqual(grade.MISSING, self.judge(picture_of([*lines, *beside]), lines).advice)

    def judge_drawn_faces(self, height: float, count: int = 1, score: float = 0.95) -> Artwork:
        picture = picture_of(FLAG)
        faces = [face_at(20 * index, 0, height, picture, score) for index in range(count)]
        with patch.object(grade.face_finder, "find", lambda *_args: faces):
            return self.judge(picture, FLAG)

    def test_small_faces_in_clip_art(self) -> None:
        small = self.judge_drawn_faces(12)
        self.assertEqual("fair", small.grade)
        self.assertIn("The face is only 12 mm high", small.advice)
        self.assertIn("The faces are only 12 mm high", self.judge_drawn_faces(12, count=2).advice)
        self.assert_grade("good", "", self.judge_drawn_faces(25))
        # a round thing
        self.assert_grade("good", "", self.judge_drawn_faces(12, score=0.8))

    def test_other_colors(self) -> None:
        self.assert_grade("fair", grade.MORE_COLORS, self.judge(picture_of(FLAG), [*FLAG[:2], (GREEN, FLAG[2][1])]))
        self.assert_grade("poor", grade.MORE_COLORS, self.judge(picture_of(FLAG), [(RED, box(-40, -30, 40, 30)), FLAG[2]]))

    def test_small_parts_are_lost(self) -> None:
        stripes = [(BLACK, box(-40, y, 40, y + 1.5)) for y in range(-28, 28, 5)]
        cloth = ("#909090", box(-40, -30, 40, 30))
        self.assert_grade("good", "", self.judge(picture_of([cloth, *stripes]), [cloth, *stripes]))
        lost = self.judge(picture_of([cloth, *stripes]), [cloth])
        self.assertNotEqual("good", lost.grade)

    def test_crowded(self) -> None:
        def tiles(size: float) -> List[Colored]:
            return [((RED, BLUE, GREEN)[(x + 2 * y) % 3], box(x * size, y * size, (x + 0.9) * size, (y + 0.9) * size))
                    for x in range(-5, 5) for y in range(-5, 5)]

        self.assert_grade("good", "", self.judge(picture_of(tiles(8)), tiles(8)))
        self.assert_grade("fair", grade.CROWDED_PIECES, self.judge(picture_of(tiles(4)), tiles(4)))

    def test_words(self) -> None:
        """The note says from which size on they can be read, and that is the best advice."""
        for text in remarks.ABOUT_WORDS:
            note = text.format(height="3", width=90)
            self.assert_grade("fair", note, self.judge(picture_of(FLAG), FLAG, notes=["Something else.", note], words=[text]))

    def test_outline(self) -> None:
        self.assert_grade("good", "", self.judge(picture_of(FLAG), lines_of(FLAG), style="outline"))
        self.assert_grade("poor", grade.MISSING_LINES, self.judge(picture_of(FLAG), lines_of(FLAG[2:]), style="outline"))
        self.assert_grade("fair", grade.PALE_LINES, self.judge(picture_of(FLAG), lines_of(FLAG, "#f4e8c0"), style="outline"))

    def test_outline_of_short_pieces(self) -> None:
        def ring(share: float) -> List[Colored]:
            return [(BLACK, Point(0, 0).buffer(40).exterior.intersection(
                Polygon([(0, 0), *((90 * np.cos(angle), 90 * np.sin(angle)) for angle in (turn, turn + share * np.pi / 24))])).buffer(0.6))
                    for turn in np.arange(48) * np.pi / 24]

        picture = picture_of([(BLUE, Point(0, 0).buffer(40))])
        self.assert_grade("fair", grade.BROKEN_LINES, self.judge(picture, ring(0.8), style="outline"))
        self.assert_grade("good", "", self.judge(picture, [(BLACK, Point(0, 0).buffer(40).exterior.buffer(0.6))], style="outline"))

    def test_crayons_get_no_advice_about_photos(self) -> None:
        for kind in ("photo", "drawing"):
            picture = picture_of(FLAG, kind=kind)
            picture.crayons = True
            self.assert_grade("good", "", self.judge(picture, lines_of(FLAG[:2], BLACK), style="outline"))

    def test_sketch_is_for_photos(self) -> None:
        self.assert_grade("fair", grade.USE_FILLED, self.judge(picture_of(FLAG), lines_of(FLAG, BLACK), style="sketch"))

    def test_drawing_on_colored_paper(self) -> None:
        ink = [(BLUE, box(-30, y, 30, y + 2)) for y in (-20, 0, 20)]
        picture = picture_of([*ink, (BLUE, box(-1, -38, 1, 38))], kind="drawing", ground="#c0a890")
        self.assert_grade("good", "", self.judge(picture, [*ink, (BLUE, box(-1, -38, 1, 38))]))
        self.assert_grade("poor", grade.MISSING, self.judge(picture, ink[:2]))


class PhotoGradeTest(GradeTest):
    """faces.py has tests of its own, here somebody says where the faces are."""

    def judge_people(self, height: float, count: int = 1, lost: bool = False, skin: str = SKIN, size: Tuple[int, int] = (100, 100),
                     **settings) -> Artwork:
        places = [(x, 0.0) for x in ([0.0] if count == 1 else [-25.0, 25.0])]
        heads = [(SKIN, Point(place).buffer(0.5 * height)) for place in places]
        details = [part for place in places for part in features_of(*place, height)]
        picture = picture_of([*heads, *details], "photo", size, ground="#8090a0")
        shapes = [(skin, area) for _color, area in heads] if settings.get("style", "filled") == "filled" else lines_of(heads, BLACK)
        faces = [face_at(*place, height, picture) for place in places]
        with patch.object(grade.face_finder, "find", lambda *_args: faces):
            return self.judge(picture, shapes if lost else [*shapes, *details], **settings)

    def test_big_face(self) -> None:
        for style in ("filled", "sketch", "outline"):
            self.assert_grade("good", "", self.judge_people(50, style=style))

    def test_small_face(self) -> None:
        alone = self.judge_people(20, style="sketch")
        self.assertEqual("fair", alone.grade)
        self.assertIn("20 mm high", alone.advice)
        self.assertIn("Crop closer to the face", alone.advice)
        group = self.judge_people(20, count=2, style="sketch")
        self.assertEqual("fair", group.grade)
        self.assertIn("one or two of them", group.advice)
        self.assertEqual("poor", self.judge_people(12, count=2, style="sketch").grade)

    def test_never_crop_closer_if_the_face_fills_the_picture(self) -> None:
        advice = self.judge_people(28, size=(40, 40), style="sketch").advice
        self.assertNotIn("rop closer", advice)
        self.assertIn("Make the picture 40 mm wide", advice)
        self.assertNotIn("rop closer", self.judge_people(28, size=(40, 40), lost=True).advice)

    def test_bigger_only_if_it_fits_into_the_hoop(self) -> None:
        self.assertNotIn("wide", self.judge_people(8, count=2, style="sketch").advice)
        self.assertIn("mm wide", self.judge_people(28, count=2, style="sketch").advice)

    def test_lengths_can_be_shown_in_inches(self) -> None:
        advice = self.judge_people(28, count=2, style="sketch").advice
        self.assertEqual(2, len(LENGTH.findall(advice)))

    def test_lost_face(self) -> None:
        filled = self.judge_people(50, lost=True)
        self.assertEqual("poor", filled.grade)
        self.assertIn("Sketch", filled.advice)
        sketch = self.judge_people(50, lost=True, style="sketch")
        self.assertEqual("poor", sketch.grade)
        self.assertNotIn("Sketch", sketch.advice)

    def test_wrong_skin(self) -> None:
        self.assert_grade("fair", grade.FACE_HAS_PATCHES, self.judge_people(50, skin="#c08060"))

    def test_thin_lines_on_a_towel(self) -> None:
        self.assert_grade("fair", grade.THIN_LINES, self.judge_people(50, style="sketch", fabric="towel"))
        self.assert_grade("good", "", self.judge_people(50, fabric="towel"))

    def judge_pet(self, apart: float = 24, eyes: bool = True, **settings) -> Artwork:
        head = Point(0, 0).buffer(1.4 * apart)
        height = apart / 0.4
        details = [(BLACK, Point(side * 0.5 * apart, -0.12 * height).buffer(0.13 * apart)) for side in (-1, 1)]
        details.append((BLACK, Point(0, 0.2 * height).buffer(0.14 * apart)))
        picture = picture_of([(FUR, head), *details], "photo", ground="#507040")
        shapes = [(FUR, head)] if settings.get("style", "filled") == "filled" else lines_of([(FUR, head)], BLACK)
        face = face_at(0, 0, height, picture, score=0.6)
        with patch.object(grade.face_finder, "find", lambda *_args: [face]):
            return self.judge(picture, [*shapes, *details] if eyes else shapes, **settings)

    def test_pet(self) -> None:
        self.assert_grade("good", "", self.judge_pet(style="sketch"))
        self.assert_grade("fair", grade.FUR_HAS_PATCHES, self.judge_pet())
        small = self.judge_pet(apart=7, style="sketch")
        self.assertEqual("fair", small.grade)
        self.assertIn("dots", small.advice)

    def test_dark_patches_hide_the_face_of_a_pet(self) -> None:
        apart, height = 24.0, 60.0
        head = Point(0, 0).buffer(1.4 * apart)
        details = [(BLACK, Point(side * 0.5 * apart, -0.12 * height).buffer(0.13 * apart)) for side in (-1, 1)]
        details.append((BLACK, Point(0, 0.2 * height).buffer(0.14 * apart)))
        cheeks = [Point(side * 0.75 * apart, 0.3 * apart).buffer(0.3 * apart) for side in (-1, 1)]
        for fur, wanted, advice in (("#a08060", "poor", grade.PET_HAS_PATCHES), ("#201810", "fair", grade.FUR_HAS_PATCHES)):
            # the same black cheeks are wrong for a brown dog and right for a black one
            picture = picture_of([(FUR, head), *((fur, cheek) for cheek in cheeks), *details], "photo", ground="#507040")
            face = face_at(0, 0, height, picture, score=0.6)
            with patch.object(grade.face_finder, "find", lambda *_args: [face]):
                self.assert_grade(wanted, advice, self.judge(picture, [(FUR, head), *((BLACK, cheek) for cheek in cheeks), *details]))

    def test_pet_without_eyes(self) -> None:
        self.assert_grade("poor", grade.PET_LOOKS_AWAY, self.judge_pet(eyes=False, style="sketch"))
        self.assert_grade("poor", grade.FILLED_THING, self.judge_pet(eyes=False))

    def test_lines_which_look_like_a_face(self) -> None:
        """Nobody knows where the eyes are in this photo, so what looks like some in the design is wrong."""
        apart = 24.0
        head = [(FUR, Point(0, 0).buffer(1.4 * apart))]
        details = [(BLACK, Point(x, y).buffer(3.2)) for x, y in ((-0.5 * apart, -7), (0.5 * apart, -7), (0, 12))]
        picture = picture_of(head, "photo", ground="#507040")
        face = face_at(0, 0, 60, picture, score=0.8)
        with patch.object(grade.face_finder, "find", lambda *_args: [face]):
            self.assert_grade("poor", grade.PET_LOOKS_AWAY, self.judge(picture, [*lines_of(head, BLACK), *details], style="sketch"))

    def test_second_pet_without_eyes(self) -> None:
        places = [(-25.0, 0.0), (25.0, 0.0)]
        heads = [(FUR, Point(place).buffer(20)) for place in places]
        details = [[(BLACK, Point(x + side * 6.5, -4).buffer(1.7)) for side in (-1, 1)] + [(BLACK, Point(x, 5).buffer(1.9))] for x, _y in places]
        picture = picture_of([*heads, *details[0], *details[1]], "photo", ground="#507040")
        faces = [face_at(*place, 32, picture, score=0.7) for place in places]
        with patch.object(grade.face_finder, "find", lambda *_args: faces):
            for drawn, wanted, advice in ((details, "good", ""), (details[:1], "fair", grade.MORE_ANIMALS), ([], "poor", grade.PET_LOOKS_AWAY)):
                shapes = [*lines_of(heads, BLACK), *(part for parts in drawn for part in parts)]
                self.assert_grade(wanted, advice, self.judge(picture, shapes, style="sketch"))

    def judge_thing(self, area: Polygon, ground: str = "#8090a0", notes: Sequence[str] = (), **settings) -> Artwork:
        picture = picture_of([(RED, area)], "photo", ground=ground)
        with patch.object(grade.face_finder, "find", lambda *_args: []):
            return self.judge(picture, lines_of([(RED, area)], BLACK), notes=notes, style="sketch", **settings)

    def test_things_are_never_good(self) -> None:
        self.assert_grade("fair", grade.NO_FACE, self.judge_thing(box(-30, -20, 30, 20)))
        self.assert_grade("fair", grade.NO_FACE, self.judge_thing(box(-30, -20, 30, 50)))
        self.assert_grade("poor", grade.NO_SUBJECT, self.judge_thing(box(-30, -20, 30, 20), notes=[photo.ROUND_FRAME]))

    def test_cut_off(self) -> None:
        for area in (box(-50, -20, 30, 20), box(-30, -20, 50, 20), box(-30, -50, 30, 20)):
            self.assert_grade("poor", grade.CUT_OFF, self.judge_thing(area))

    def test_dark_photo(self) -> None:
        """It only changes the advice.  A result which is good stays good."""
        with patch.object(grade, "DARK", 101.0):
            self.assert_grade("good", "", self.judge_people(50))
            self.assert_grade("fair", grade.TOO_DARK, self.judge_thing(box(-30, -20, 30, 20)))
        self.assert_grade("fair", grade.NO_FACE, self.judge_thing(box(-30, -20, 30, 20)))


class ViewTest(TestCase):
    def test_parts_of_a_shape(self) -> None:
        both = MultiPolygon([box(-40, -10, -20, 10), box(20, -10, 40, 10)])
        picture = picture_of([(RED, part) for part in both.geoms])
        lost = grade.measure(picture, Artwork(100, 100, [shape(both, RED)]), COTTON)
        self.assertLess(lost.missing, 0.01)
        self.assertLess(lost.recolored, 0.01)
        self.assertGreater(lost.details, 0.9)

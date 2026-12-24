# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from typing import Callable, List, Optional, Set, Tuple
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from stitchwell.artwork import Artwork, ArtShape
from stitchwell.digitize import digitize
from stitchwell.digitize import background, drawing
from stitchwell.digitize import picture as picture_module
from stitchwell.digitize import remarks
from stitchwell.digitize.color import difference, to_lab
from stitchwell.digitize.lines import find_line_art
from stitchwell.digitize.masks import components
from stitchwell.digitize.picture import read_picture
from stitchwell.digitize.shapes import Maker
from stitchwell.digitize.words import Words
from stitchwell.fabrics import get_fabric
from stitchwell.machine import HOOP_MM
from stitchwell.model import PictureSettings
from stitchwell.tests.helpers import FolderTest

RED, BLUE, YELLOW, GREEN = "#d92b3a", "#2b5fd9", "#ffd530", "#2f9e44"
Draw = Callable[[ImageDraw.ImageDraw], None]


def rgb(color: str) -> np.ndarray:
    return np.array([int(color[start:start + 2], 16) for start in (1, 3, 5)])


def colors(artwork: Artwork) -> Set[str]:
    return {shape.color for shape in artwork.shapes}


def closest(artwork: Artwork, color: str) -> List[ArtShape]:
    """The shapes in the thread color which is most like this one."""
    best = min(colors(artwork), key=lambda other: np.abs(rgb(other) - rgb(color)).sum())
    return [shape for shape in artwork.shapes if shape.color == best]


def covers(shapes: List[ArtShape], x: float, y: float) -> bool:
    return any(shape.geometry.intersects(Point(x, y).buffer(0.3)) for shape in shapes)


class DigitizeTest(FolderTest):
    def setUp(self) -> None:
        super().setUp()
        # less exact than normal, but much faster
        smaller = patch.object(picture_module, "WORKING_SIZE", 600)
        smaller.start()
        self.addCleanup(smaller.stop)

    def picture(self, draw: Draw, size: Tuple[int, int] = (500, 500), background: object = "white", mode: str = "RGB", name: str = "picture.png",
                blur: float = 0) -> str:
        """A smooth picture: it is drawn four times as big."""
        big = Image.new(mode, (size[0] * 4, size[1] * 4), background)  # type: ignore[arg-type]
        draw(ImageDraw.Draw(big))
        image = big.resize(size, Image.Resampling.LANCZOS)
        path = str(self.folder / name)
        (image.filter(ImageFilter.GaussianBlur(blur)) if blur else image).save(path)
        return path

    def svg(self, content: str, header: str = 'viewBox="0 0 100 100"') -> str:
        path = self.folder / "picture.svg"
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" {header}>{content}</svg>')
        return str(path)

    def compressed(self, path: str, quality: int) -> str:
        Image.open(path).convert("RGB").save(path + ".jpg", quality=quality)
        return path + ".jpg"

    def convert(self, path: str, width: float = 56, fabric: str = "cotton", **settings: object) -> Artwork:
        """width: of what is in the picture.  The pictures here are 80 mm wide with their margins, 25 pixels for each mm."""
        return digitize(path, width, PictureSettings(**settings), get_fabric(fabric))  # type: ignore[arg-type]


def snowman(draw: ImageDraw.ImageDraw) -> None:
    """White with a black outline on white: only what is inside of the outline belongs to it."""
    draw.ellipse((600, 900, 1400, 1700), fill="white", outline="black", width=50)
    draw.ellipse((740, 400, 1260, 920), fill="white", outline="black", width=50)
    draw.rectangle((840, 250, 1160, 440), fill=RED)


class FlatPictureTest(DigitizeTest):
    def test_inner_white_stays(self) -> None:
        artwork = self.convert(self.picture(snowman), width=32)
        self.assertTrue(artwork.background_removed)
        white = closest(artwork, "#ffffff")
        # the center of the snowman is at 0, 0
        self.assertTrue(covers(white, 0, 13))
        self.assertTrue(covers(white, 0, -12))
        self.assertFalse(any(covers(artwork.shapes, x, y) for x, y in ((-14, -20), (14, 27), (-15, -3), (0, 31))))

    def test_background_between_parts_is_fabric(self) -> None:
        """Between two stems there is background, although it can't be reached from outside.  The eye of the flower stays white."""
        def flower(draw: ImageDraw.ImageDraw) -> None:
            for x in (650, 1350):
                draw.line((x, 900, 1000, 1750), fill=GREEN, width=90)
            draw.ellipse((500, 250, 1500, 1000), fill=RED, outline="black", width=60)
            draw.ellipse((900, 450, 1100, 650), fill="white")

        path = self.picture(flower)
        for count in (6, 3):
            shapes = self.convert(path, width=40, color_count=count).shapes
            self.assertFalse(covers(shapes, 0, 3), count)
            self.assertTrue(covers(shapes, 0, -18), count)

    def test_nothing_vanishes_with_few_colors(self) -> None:
        def flag(draw: ImageDraw.ImageDraw) -> None:
            for x, color in ((300, BLUE), (760, "white"), (1220, YELLOW)):
                draw.rectangle((x, 700, x + 480, 1300), fill=color)
                draw.rectangle((x, 700, x + 480, 1300), outline="black", width=40)

        artwork = self.convert(self.picture(flag), color_count=3)
        self.assertLessEqual(len(colors(artwork)), 3)
        for x in (-18, 0, 18):
            self.assertTrue(covers(artwork.shapes, x, 0), x)

    def test_logo_without_outlines(self) -> None:
        """What is between its parts is fabric, also if the file was made as small as possible."""
        def logo(draw: ImageDraw.ImageDraw) -> None:
            for x, y, color in ((1000, 600, RED), (650, 1200, GREEN), (1350, 1200, BLUE)):
                draw.ellipse((x - 345, y - 345, x + 345, y + 345), fill=color)

        path = self.picture(logo, blur=1.5)
        for quality in (25, 50):
            artwork = self.convert(self.compressed(path, quality), width=55.6)
            self.assertEqual(len(colors(artwork)), 3, quality)
            self.assertFalse(covers(artwork.shapes, 0, 4), quality)

    def test_gap_in_the_outline(self) -> None:
        """The head stays white, because its outline is there except for a small gap."""
        def with_gap(draw: ImageDraw.ImageDraw) -> None:
            snowman(draw)
            draw.rectangle((1180, 760, 1300, 780), fill="white")

        artwork = self.convert(self.picture(with_gap), width=32)
        self.assertTrue(covers(closest(artwork, "#ffffff"), 0, -12))
        self.assertFalse(covers(artwork.shapes, 14, -20))

    def test_pale_snowman(self) -> None:
        """He has no outline, and his edge is only a little darker than the paper."""
        big = np.full((1200, 1200, 3), 255.0)
        y, x = np.mgrid[0:1200, 0:1200]
        for center, radius in (((600, 420), 200), ((600, 800), 290)):
            off = np.hypot(x - center[0], y - center[1]) / radius
            shade = np.clip((off - 0.8) / 0.2, 0, 1) * 24
            big[off <= 1] = (255 - np.stack([shade, shade, 0.5 * shade], axis=2))[off <= 1]
        image = Image.fromarray(big.astype(np.uint8))
        draw = ImageDraw.Draw(image)
        draw.rectangle((440, 560, 760, 640), fill=RED)
        draw.rectangle((480, 130, 720, 260), fill=BLUE)
        path = str(self.folder / "picture.jpg")
        image.resize((600, 600), Image.Resampling.LANCZOS).save(path, quality=85)
        # 0, 0 is the middle of the hat and the body: 610, 600 pixels are 0.1 mm each
        artwork = self.convert(path, width=58)
        for x_mm, y_mm in ((0, 20), (-20, 20), (20, 20), (-12, -19), (12, -19)):
            self.assertTrue(covers(artwork.shapes, x_mm, y_mm), (x_mm, y_mm))
        self.assertFalse(covers(artwork.shapes, 24, -20))

    def test_shadows_of_compressed_files(self) -> None:
        path = self.compressed(self.picture(lambda draw: draw.ellipse((500, 500, 1500, 1500), fill=BLUE), blur=1), 15)
        artwork = self.convert(path, width=60)
        self.assertEqual(len(colors(artwork)), 1)

    def test_page_with_a_hole(self) -> None:
        """Somebody has deleted the white inside of a drawing, but not the one around it."""
        path = self.picture(lambda draw: draw.ellipse((500, 500, 1500, 1500), outline="black", width=40))
        image = Image.open(path).convert("RGBA")
        ImageDraw.floodfill(image, (250, 250), (0, 0, 0, 0))
        image.save(path)
        artwork = self.convert(path, width=50)
        self.assertEqual((len(colors(artwork)), round(artwork.width), round(artwork.height)), (1, 50, 50))
        self.assertFalse(covers(artwork.shapes, 0, 0) or covers(artwork.shapes, 24, 24))

    def test_line_drawing_with_eyes(self) -> None:
        """Only the pen is stitched, like in a coloring book."""
        def face(draw: ImageDraw.ImageDraw) -> None:
            draw.ellipse((400, 400, 1600, 1600), outline="black", width=20)
            for x in (800, 1200):
                draw.ellipse((x - 70, 750, x + 70, 890), fill="black")
            draw.arc((700, 800, 1300, 1350), 20, 160, fill="black", width=20)

        artwork = self.convert(self.picture(face), width=48)
        self.assertEqual(len(colors(artwork)), 1)
        self.assertTrue(covers(artwork.shapes, -8, -7) and covers(artwork.shapes, 8, -7))
        self.assertFalse(covers(artwork.shapes, 0, 0))

    def test_background_can_be_kept(self) -> None:
        artwork = self.convert(self.picture(snowman, background="#ffeecc"), width=80, background="keep")
        self.assertFalse(artwork.background_removed)
        self.assertTrue(covers(artwork.shapes, -35, -35))
        self.assertFalse(covers(self.convert(self.picture(snowman, background="#ffeecc"), width=32).shapes, -14, -20))

    def test_white_inside_of_letters_is_fabric(self) -> None:
        artwork = self.convert(self.picture(lambda draw: draw.ellipse((500, 500, 1500, 1500), outline="black", width=100)), width=40)
        self.assertEqual(len(colors(artwork)), 1)
        self.assertFalse(covers(artwork.shapes, 0, 0))

    def test_number_of_colors(self) -> None:
        def stripes(draw: ImageDraw.ImageDraw) -> None:
            for index, color in enumerate((RED, BLUE, YELLOW, GREEN, "#7b3fb5", "#222222", "#ff8800", "#8a5a2b")):
                draw.rectangle((200 + 200 * index, 300, 400 + 200 * index, 1700), fill=color)

        path = self.picture(stripes)
        for count in (2, 4, 8):
            self.assertEqual(len(colors(self.convert(path, color_count=count))), count)
        # more threads than the picture has colors make no sense
        self.assertEqual(len(colors(self.convert(path, color_count=12))), 8)

    def test_small_parts_with_little_contrast(self) -> None:
        def lamps(draw: ImageDraw.ImageDraw) -> None:
            draw.rectangle((300, 300, 1700, 900), fill="#b1cc33")
            draw.rectangle((300, 1100, 1700, 1700), fill="black")
            # 8 mm²
            draw.rectangle((965, 565, 1035, 635), fill="#fcea2b")
            draw.rectangle((965, 1365, 1035, 1435), fill="#3f3f3f")

        artwork = self.convert(self.picture(lamps))
        self.assertTrue(covers(closest(artwork, "#fcea2b"), 0, -16))
        # nobody sees dark gray on black
        self.assertEqual(len(colors(artwork)), 3)

    def test_no_colors_between(self) -> None:
        def draw(draw: ImageDraw.ImageDraw) -> None:
            draw.rectangle((300, 300, 1000, 1700), fill=RED)
            draw.rectangle((1000, 300, 1700, 1700), fill=BLUE)

        artwork = self.convert(self.picture(draw, blur=2.0), color_count=8)
        self.assertEqual(len(colors(artwork)), 2)
        self.assertEqual(len(artwork.shapes), 2)

    def test_no_specks(self) -> None:
        def dirt(draw: ImageDraw.ImageDraw) -> None:
            draw.rectangle((300, 300, 1700, 1700), fill=BLUE)
            for x in range(400, 1650, 90):
                draw.ellipse((x, x, x + 14, x + 14), fill="black")

        artwork = self.convert(self.picture(dirt))
        self.assertEqual(len(artwork.shapes), 1)

    def test_fills_have_no_gaps(self) -> None:
        def draw(draw: ImageDraw.ImageDraw) -> None:
            draw.rectangle((300, 300, 1700, 1700), fill=YELLOW)
            draw.ellipse((600, 600, 1400, 1400), fill=GREEN)

        artwork = self.convert(self.picture(draw))
        both = unary_union([shape.geometry for shape in artwork.shapes])
        self.assertGreater(both.intersection(box(-27, -27, 27, 27)).area, 0.998 * 54 ** 2)
        first, second = artwork.shapes
        self.assertEqual(first.color, closest(artwork, YELLOW)[0].color)
        self.assertGreater(first.geometry.intersection(second.geometry).area, 0.4 * second.geometry.length)
        self.assertNotEqual(first.params["angle"], second.params["angle"])

    def test_at_most_two_layers(self) -> None:
        def draw(draw: ImageDraw.ImageDraw) -> None:
            draw.ellipse((200, 200, 1800, 1800), fill=YELLOW, outline="black", width=60)
            draw.ellipse((700, 700, 1300, 1300), fill=RED, outline="black", width=60)
            draw.line((200, 1000, 700, 1000), fill="black", width=60)

        path = self.picture(draw)
        artwork = self.convert(path, width=64)
        maker = Maker(read_picture(path, 80, None), get_fabric("cotton"))
        # The small stitches below satin are its underlay
        layers = np.sum([maker.covered([shape]).astype(int) for shape in artwork.shapes if shape.role != "run"], axis=0)
        self.assertLess((layers > 2).mean(), 0.03 * (layers > 0).mean())

    def test_circles_and_edges_are_perfect(self) -> None:
        def draw(draw: ImageDraw.ImageDraw) -> None:
            draw.ellipse((30, 30, 270, 270), fill=BLUE)
            draw.polygon([(330, 510), (450, 300), (570, 510)], fill=RED)

        artwork = self.convert(self.picture(draw, size=(150, 150), blur=0.7), width=75)
        circle, triangle = closest(artwork, BLUE)[0].geometry, closest(artwork, RED)[0].geometry
        assert isinstance(circle, Polygon)
        distances = [circle.centroid.distance(Point(point)) for point in circle.exterior.coords]
        self.assertLess(max(distances) - min(distances), 0.1)
        self.assertGreater(triangle.area, 0.97 * triangle.convex_hull.area)

    def test_words(self) -> None:
        def words(size: int) -> Draw:
            def draw(draw: ImageDraw.ImageDraw) -> None:
                for index, wide in enumerate((0.5, 0.8, 0.3, 0.7, 0.5)):
                    left = 200 + index * size
                    draw.rectangle((left, 900, left + wide * size, 900 + size), fill="black")
                    draw.rectangle((left + size * 0.15, 900 + size * 0.2, left + wide * size, 900 + size * 0.4), fill="white")
            return draw

        self.assertIn("Add a name", " ".join(self.convert(self.picture(words(80)), width=16).notes))
        self.assertEqual(self.convert(self.picture(words(300))).notes, [])

    def test_widths_for_words_fit_into_the_hoop(self) -> None:
        words = Words(3.0, 0, np.zeros((10, 10), dtype=bool))
        for width, said in ((60.0, True), (110.0, False)):
            result = Artwork(width, width, [])
            remarks.about_words(result, [words], np.zeros((10, 10), dtype=bool), False, get_fabric("cotton"), 1.0)
            self.assertEqual(("mm wide on" in result.notes[0], "Add a name" in result.notes[0]), (said, True))

    def test_grass_is_not_a_word(self) -> None:
        """Letters stand on a line."""
        random = np.random.default_rng(3)

        def grass(draw: ImageDraw.ImageDraw) -> None:
            for x in range(300, 1700, 50):
                top, high, lean = (int(random.integers(*limits)) for limits in ((900, 1000), (70, 110), (-15, 15)))
                draw.line((x, top, x + lean, top + high), fill="black", width=14)

        self.assertFalse(any("Add a name" in note for note in self.convert(self.picture(grass)).notes))

    def test_thin_parts_of_letters(self) -> None:
        """Without them an o would be two lines."""
        def letters(draw: ImageDraw.ImageDraw) -> None:
            for left in range(300, 1700, 240):
                draw.rectangle((left, 900, left + 160, 1150), outline="black", width=8)
                for x in (left, left + 115):
                    draw.rectangle((x, 900, x + 45, 1150), fill="black")

        shapes = self.convert(self.picture(letters)).shapes
        for x in np.linspace(-24.8, 24.8, 6):
            self.assertTrue(covers(shapes, x, -4.8) and covers(shapes, x, 4.8), x)
            self.assertFalse(covers(shapes, x, 0), x)


class LineTest(DigitizeTest):
    def line(self, width: int) -> str:
        return self.picture(lambda draw: draw.line((300, 1000, 1700, 1000), fill="black", width=width))

    def test_widths(self) -> None:
        for pixels, role in ((12, "run"), (50, "satin"), (100, "satin")):
            top = [shape for shape in self.convert(self.line(pixels)).shapes][-1]
            self.assertEqual(top.role, role, pixels)
        for fabric in ("cotton", "towel"):
            shape = self.convert(self.line(45), fabric=fabric).shapes[-1]
            left, top_edge, right, bottom = shape.geometry.bounds
            self.assertGreaterEqual(bottom - top_edge, get_fabric(fabric).min_satin_width - 0.05)
            self.assertAlmostEqual(right - left, 56, delta=1.5)

    def test_stripe_which_is_cut_off_at_an_angle(self) -> None:
        """Its last stitches turned into a corner, and there was a knob."""
        for slope in (0.4, 0.7):
            def stripe(draw: ImageDraw.ImageDraw) -> None:
                draw.polygon([(300, 900), (1700, 900), (1700 - 100 * slope, 1000), (300 + 100 * slope, 1000)], fill="black")

            picture = read_picture(self.picture(stripe), 80, None)
            [art] = find_line_art(picture.lab[..., 0] < 50, Maker(picture, get_fabric("cotton")))
            [strand] = art.strands
            self.assertLess(np.ptp(strand.points[:, 1]) / picture.pixels_per_mm, 0.6, slope)

    def test_no_line_is_wider_than_satin_can_be(self) -> None:
        artwork = self.convert(self.line(260))
        self.assertEqual([shape.role for shape in artwork.shapes], ["fill"])

    def test_hairlines_survive(self) -> None:
        path = str(self.folder / "hairline.png")
        image = Image.new("RGB", (800, 800), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((100, 100, 700, 700), outline="black")
        image.save(path)
        artwork = self.convert(path, width=60)
        lines = unary_union([shape.geometry for shape in artwork.shapes])
        self.assertGreater(lines.length, 0)
        ring = Point(0, 0).buffer(30, quad_segs=64).exterior
        self.assertGreater(ring.intersection(lines.buffer(0.5)).length, 0.9 * ring.length)

    def test_only_lines_with_solid_parts(self) -> None:
        """Eyes and thick letters stay solid, and there are no lines around them."""
        def face(draw: ImageDraw.ImageDraw) -> None:
            draw.ellipse((200, 200, 1800, 1800), fill=YELLOW, outline="black", width=30)
            draw.ellipse((600, 600, 740, 740), fill="black")
            # wider than a line, but not wide enough for two of them
            draw.polygon([(700, 1200), (1300, 1160), (1300, 1250), (1180, 1250), (1180, 1500), (1090, 1500), (1090, 1260), (700, 1290)], fill="black")

        artwork = self.convert(self.picture(face), width=80, style="outline")
        black = unary_union([shape.geometry for shape in artwork.shapes]).intersection(Point(0, 0).buffer(35))
        self.assertEqual(len(colors(artwork)), 1)
        self.assertAlmostEqual(black.area, (80 / 1630) ** 2 * (np.pi * 70 ** 2 + 74250), delta=0.03 * black.area)

    def test_outlines_can_be_seen(self) -> None:
        """One white bar on a blue sign is no reason for white outlines everywhere."""
        def sign(draw: ImageDraw.ImageDraw) -> None:
            draw.rounded_rectangle((200, 200, 1800, 1800), 200, fill=BLUE)
            draw.ellipse((600, 400, 1400, 1100), fill="white")
            draw.rectangle((500, 1400, 1500, 1460), fill="white")

        artwork = self.convert(self.picture(sign), width=80, style="outline")
        self.assertEqual(colors(artwork), {BLUE})

    def test_outline_touches_an_area(self) -> None:
        """The outline of the hair doesn't become a part of the jacket because of one wide corner."""
        def person(draw: ImageDraw.ImageDraw) -> None:
            draw.ellipse((300, 100, 1700, 1500), fill="#b8b8b8", outline="black", width=18)
            draw.rectangle((950, 1490, 1050, 1700), fill="black")
            draw.rectangle((400, 1630, 1600, 1900), fill="black")

        artwork = self.convert(self.picture(person), width=60)
        outline = unary_union([shape.geometry for shape in artwork.shapes if shape.color == "#000000"]).buffer(0.4)
        middle = -artwork.height / 2 + artwork.width / 2
        self.assertTrue(all(outline.contains(Point(x, middle + y)) for x, y in ((-29.6, 0), (29.6, 0), (0, -29.6), (-21, -21), (21, -21))))

    def test_outline_between_two_colors(self) -> None:
        """Black between gray and pink isn't a mixture of them."""
        def head(draw: ImageDraw.ImageDraw) -> None:
            draw.ellipse((300, 300, 1700, 1700), fill="#b8b8b8", outline="black", width=14)
            draw.ellipse((600, 600, 1400, 1400), fill="#e6b394", outline="black", width=14)

        path = self.compressed(self.picture(head, blur=0.7), 85)
        for width in (56, 80):
            lines = unary_union([shape.geometry for shape in closest(self.convert(path, width=width), "#000000")])
            for radius in (0.49, 0.28):
                ring = Point(0, 0).buffer(radius * width, quad_segs=64).exterior
                self.assertGreater(ring.intersection(lines.buffer(0.4)).length, 0.97 * ring.length, (width, radius))

    def test_hairlines_with_dots(self) -> None:
        """A dot at the end of a line doesn't change how thin the line is."""
        path = str(self.folder / "dots.jpg")
        image = Image.new("RGB", (700, 700), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((100, 100, 600, 600), outline="black", width=2)
        draw.line((350, 350, 350, 100), fill="black", width=2)
        for x in (100, 600):
            draw.line((350, 350, x, 350), fill="black", width=2)
            draw.ellipse((x - 14, 336, x + 14, 364), fill="black")
        image.save(path, quality=85)
        for width in (56, 80, 100):
            artwork = self.convert(path, width=width)
            lines = unary_union([shape.geometry for shape in artwork.shapes])
            ring = Point(0, 0).buffer(artwork.height / 2, quad_segs=64).exterior
            self.assertGreater(ring.intersection(lines.buffer(0.6)).length, 0.95 * ring.length, width)

    def test_thin_lines_have_no_color_between(self) -> None:
        """Where a thin line is blurry, it has a mixture of its color and the ones on both sides."""
        def present(draw: ImageDraw.ImageDraw) -> None:
            draw.rectangle((300, 500, 1700, 1500), fill=GREEN, outline="black", width=10)
            draw.rectangle((850, 500, 1150, 1500), fill=RED, outline="black", width=10)

        self.assertEqual(len(colors(self.convert(self.compressed(self.picture(present, blur=0.7), 90)))), 3)

    def test_one_stitched_line_without_jumps(self) -> None:
        def star(draw: ImageDraw.ImageDraw) -> None:
            for x, y in ((300, 300), (1700, 300), (1000, 1800)):
                draw.line((1000, 1000, x, y), fill="black", width=50)

        shapes = self.convert(self.picture(star)).shapes
        for first, second in zip(shapes, shapes[1:]):
            self.assertLess(first.geometry.distance(second.geometry), 0.5)


class StyleTest(DigitizeTest):
    @staticmethod
    def two_areas(draw: ImageDraw.ImageDraw) -> None:
        draw.rectangle((300, 300, 1000, 1700), fill=RED)
        draw.rectangle((1000, 300, 1700, 1700), fill=BLUE)

    def test_outline(self) -> None:
        artwork = self.convert(self.picture(self.two_areas), style="outline")
        self.assertEqual({shape.role for shape in artwork.shapes} - {"satin", "run"}, set())
        self.assertEqual(len(colors(artwork)), 1)
        self.assertFalse(covers(artwork.shapes, -14, 0) or covers(artwork.shapes, 14, 0))
        self.assertTrue(all(covers(artwork.shapes, x, 0) for x in (-28, 0, 28)))

    def check_border(self, artwork: Artwork) -> ArtShape:
        border = artwork.shapes[-1]
        self.assertEqual(border.role, "satin")
        # closed: everything else lies inside
        whole = unary_union([border.geometry])
        assert isinstance(whole, Polygon)
        self.assertEqual(len(whole.interiors), 1)
        self.assertGreaterEqual(artwork.width + 0.01, whole.bounds[2] - whole.bounds[0])
        self.assertGreaterEqual(artwork.height + 0.01, whole.bounds[3] - whole.bounds[1])
        return border

    def test_border(self) -> None:
        path = self.picture(lambda draw: draw.rectangle((0, 0, 2000, 2000), fill=RED), mode="RGBA", background=(0, 0, 0, 0))
        artwork = self.convert(path, width=80, border=True, background="keep")
        self.assertAlmostEqual(artwork.width, 80, delta=1)
        self.check_border(artwork)

    def test_border_around_single_parts(self) -> None:
        def parts(draw: ImageDraw.ImageDraw) -> None:
            for x in range(400, 1600, 250):
                draw.ellipse((x, 800, x + 160, 1100), fill=BLUE)

        artwork = self.convert(self.picture(parts), border=True)
        border = self.check_border(artwork)
        # it doesn't touch what is inside
        self.assertTrue(all(border.geometry.distance(shape.geometry) > 0.5 for shape in artwork.shapes[:-1]))

    def test_part_without_cuts(self) -> None:
        path = self.picture(lambda draw: draw.line((600, 1000, 1700, 1000), fill="black", width=20))
        picture = read_picture(path, 80, None)
        for plain in (np.array([100.0, 0.0, 0.0]), None):
            picture.plain = plain
            self.assertFalse(background.cuts_through(picture, (0.2, 0.3, 0.9, 0.7)))
            self.assertEqual(background.cuts_through(picture, (0.2, 0.3, 0.6, 0.7)), plain is not None)

    def test_crop(self) -> None:
        artwork = self.convert(self.picture(self.two_areas), width=80, crop=[0.2, 0.2, 0.48, 0.8], background="keep")
        self.assertEqual(len(colors(artwork)), 1)
        self.assertAlmostEqual(artwork.height / artwork.width, 0.6 / 0.28, delta=0.05)

    def test_size_and_place(self) -> None:
        """The width is the one of the stitches, and it is known where they are in the file."""
        def parts(draw: ImageDraw.ImageDraw) -> None:
            draw.rectangle((400, 600, 1000, 1000), fill=RED)
            draw.rectangle((1000, 600, 1600, 1400), fill=BLUE)

        transparent = self.picture(parts, name="clear.png", mode="RGBA", background=(0, 0, 0, 0))
        for path in (self.picture(parts), self.picture(parts, name="picture.jpg"), transparent,
                     self.svg('<rect x="20" y="30" width="30" height="20" fill="red"/><rect x="50" y="30" width="30" height="40" fill="blue"/>')):
            for width in (30, 90):
                for settings in ({}, {"crop": [0.1, 0.2, 1.0, 0.9]}, {"style": "outline"}, {"style": "sketch"}):
                    artwork = self.convert(path, width=width, **settings)
                    self.assertAlmostEqual(artwork.width, width, delta=0.1)
                    self.assertAlmostEqual(artwork.height, width * 2 / 3, delta=1.5)
                    # the lines of a sketch lie beside the edges
                    tolerance = (2.0 if settings == {"style": "sketch"} else 1.5) * 0.6 / width
                    np.testing.assert_allclose(artwork.part, [0.2, 0.3, 0.8, 0.7], atol=tolerance, err_msg=f"{path} {width} {settings}")
        artwork = self.convert(transparent, width=60, border=True)
        self.assertAlmostEqual(artwork.width, 60, delta=0.1)
        self.assertTrue(artwork.part[0] < 0.19 and artwork.part[2] > 0.81)

    def test_detail(self) -> None:
        def dots(draw: ImageDraw.ImageDraw) -> None:
            draw.rectangle((200, 200, 1800, 1800), fill=BLUE)
            for index in range(8):
                draw.ellipse((300 + 180 * index, 900, 300 + 180 * index + 32, 932), fill="white")

        path = self.picture(dots)
        self.assertEqual(len(self.convert(path, detail=0.0).shapes), 1)
        self.assertEqual(len(self.convert(path, detail=1.0).shapes), 9)


class SvgTest(DigitizeTest):
    def test_exact_colors(self) -> None:
        artwork = self.convert(self.svg('''<style>.leaf {fill: #2f9e44}</style>
            <g fill="#d92b3a" transform="translate(5 5)"><rect width="30" height="30"/></g>
            <rect class="leaf" x="50" y="5" width="30" height="30"/>
            <path d="M5 55 H35 V85 H5 Z" style="fill:rgb(43, 95, 217)"/>'''))
        self.assertEqual(colors(artwork), {RED, GREEN, BLUE})

    def test_similar_colors_stay(self) -> None:
        artwork = self.convert(self.svg('<rect width="50" height="90" fill="#ffac33"/><rect x="50" width="50" height="90" fill="#f4900c"/>'))
        self.assertEqual(colors(artwork), {"#ffac33", "#f4900c"})

    def area(self, content: str, width: float) -> float:
        shapes = self.convert(self.svg(content), width).shapes
        return float(unary_union([shape.geometry for shape in shapes]).area)

    def test_clip_path_use_and_strokes(self) -> None:
        clipped = self.area('<clipPath id="c"><rect x="20" y="20" width="40" height="40"/></clipPath>'
                            '<rect width="99" height="99" clip-path="url(#c)"/>', 40)
        self.assertAlmostEqual(clipped, 1600, delta=40)
        used = self.area('<defs><rect id="r" width="30" height="30"/></defs><use xlink:href="#r" x="5" y="5"/>'
                         '<use href="#r" transform="translate(50 50) scale(1.5)"/>', 90)
        self.assertAlmostEqual(used, 900 + 45 ** 2, delta=60)
        stroke = self.area('<path d="M10 50 H90" fill="none" stroke="black" stroke-width="12"/>', 80)
        self.assertAlmostEqual(stroke, 80 * 12, delta=40)
        self.assertEqual(self.area('<g display="none"><rect width="50" height="50"/></g>'
                                   '<rect x="60" width="30" height="30" visibility="hidden"/>', 50), 0)

    def test_gradient_becomes_threads(self) -> None:
        def gradient(end: str) -> Artwork:
            return self.convert(self.svg(f'''<defs><linearGradient id="g"><stop offset="0" stop-color="#ffe000"/>
                <stop offset="1" style="stop-color:{end}"/></linearGradient></defs><circle cx="50" cy="50" r="40" fill="url(#g)"/>'''))

        self.assertEqual(len(gradient("#fff080").shapes), 1)
        self.assertIn(len(colors(gradient("#d00000"))), (2, 3))

    def test_text_gives_a_note(self) -> None:
        artwork = self.convert(self.svg('<rect width="60" height="60" fill="#d92b3a"/><text x="5" y="90">Anna</text>'))
        self.assertIn("Add a name", " ".join(artwork.notes))
        self.assertEqual(len(artwork.shapes), 1)

    def test_strange_files(self) -> None:
        artwork = self.convert(self.svg('''<path d="M1 1 Lx 3 zz"/><circle cx="50" cy="50" r="30" fill="url(#missing)"/><use href="#a" id="a"/>
            <rect x="10" y="10" width="30" height="30" fill="hsl(120, 50%, 50%)" transform="foo(1)"/>'''))
        self.assertGreater(len(artwork.shapes), 0)
        for content in ("", "<g/>"):
            self.assertEqual(self.convert(self.svg(content, 'width="10" height="10"')).notes, [remarks.EMPTY])


class SoftPictureTest(DigitizeTest):
    """Clip art from a program for three dimensions: every color fades into the next one."""

    def ball(self, outline: int = 0, noise: float = 0) -> str:
        y, x = np.mgrid[0:500, 0:500].astype(np.float32)
        light = np.clip(1.15 - np.hypot(x - 190, y - 180) / 330, 0.2, 1)[..., None]
        ball = np.where((y > 280)[..., None], (40, 90, 230), (240, 70, 50)) * light
        distance = np.hypot(x - 250, y - 250)[..., None]
        image = np.where(distance < 190, ball, 255)
        if outline:
            image = np.where(np.abs(distance - 190) < outline, 15, image)
        image = image + np.random.default_rng(2).normal(0, noise, image.shape) * (distance < 190)
        path = str(self.folder / "ball.png")
        Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).resize((1000, 1000), Image.Resampling.BICUBIC).save(path)
        return path

    def test_it_is_no_photo(self) -> None:
        for outline in (0, 5):
            picture = picture_module.read_picture(self.ball(outline), 80, None)
            self.assertEqual("flat", picture.kind)
        self.assertEqual("photo", picture_module.read_picture(self.ball(noise=14), 80, None).kind)

    def test_borders_between_shades_are_calm(self) -> None:
        artwork = self.convert(self.ball(), width=76)
        self.assertEqual("good", artwork.grade)
        self.assertLess(len(artwork.shapes), 15)
        for part in artwork.shapes:
            # a border with teeth is much longer than the one of its hull
            self.assertLess(Polygon(part.geometry.exterior).length, 1.6 * part.geometry.convex_hull.length)  # type: ignore[attr-defined]


class StrangePictureTest(DigitizeTest):
    def saved(self, image: Image.Image, name: str = "picture.png", **options: object) -> str:
        path = str(self.folder / name)
        image.save(path, **options)  # type: ignore[arg-type]
        return path

    def test_nothing_to_stitch(self) -> None:
        for image in (Image.new("RGB", (1, 1), RED), Image.new("RGB", (300, 200), "white"), Image.new("RGBA", (300, 200), (0, 0, 0, 0)),
                      Image.new("RGB", (5, 3), BLUE)):
            artwork = self.convert(self.saved(image))
            self.assertEqual((artwork.shapes, artwork.notes), ([], [remarks.EMPTY]))
            self.assertEqual(artwork.grade, "poor")

    def test_one_color_can_be_kept(self) -> None:
        self.assertEqual(len(self.convert(self.saved(Image.new("RGB", (300, 200), RED)), background="keep").shapes), 1)

    def test_damaged_file(self) -> None:
        path = self.folder / "damaged.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n and then nothing")
        self.assertEqual(self.convert(str(path)).notes, [remarks.UNREADABLE])

    def square(self, image: Image.Image, color: object) -> Image.Image:
        ImageDraw.Draw(image).rectangle((80, 80, 219, 219), fill=color)  # type: ignore[arg-type]
        return image

    def check_square(self, path: str, color: Optional[str] = None) -> None:
        artwork = self.convert(path, width=28)
        self.assertEqual(len(artwork.shapes), 1, path)
        self.assertAlmostEqual(artwork.shapes[0].geometry.area, 28 ** 2, delta=40)
        if color:
            self.assertLess(np.abs(rgb(artwork.shapes[0].color) - rgb(color)).max(), 12)

    def test_kinds_of_files(self) -> None:
        self.check_square(self.saved(self.square(Image.new("CMYK", (300, 300), (0, 0, 0, 0)), (0, 255, 255, 0)), "cmyk.jpg", quality=95))
        self.check_square(self.saved(self.square(Image.new("1", (300, 300), 1), 0), "bits.png"), "#000000")
        palette = Image.new("P", (300, 300), 0)
        palette.putpalette([0, 0, 0, *rgb(BLUE).tolist()] + [0] * 762)
        self.check_square(self.saved(self.square(palette, 1), "palette.png", transparency=0), BLUE)
        self.check_square(self.saved(palette, "animated.gif", save_all=True, append_images=[Image.new("P", (300, 300), 0)], transparency=0), BLUE)
        gray = np.full((300, 300), 65535, dtype=np.uint16)
        gray[80:220, 80:220] = 9000
        self.check_square(self.saved(Image.fromarray(gray), "gray16.png"), "#232323")
        self.check_square(self.saved(self.square(Image.new("RGB", (300, 300), "black"), YELLOW), "night.png"), YELLOW)

    def test_extreme_shapes(self) -> None:
        for size in ((3000, 30), (30, 900), (2000, 3)):
            image = Image.new("RGB", size, "white")
            ImageDraw.Draw(image).rectangle((0, 0, size[0] // 2, size[1] // 2), fill=GREEN)
            for settings in ({}, {"style": "outline"}, {"border": True}):
                artwork = self.convert(self.saved(image), width=100 if size[0] > size[1] else 10, **settings)
                self.assertTrue(artwork.shapes or artwork.notes)

    def test_nothing_gets_as_high_as_a_door(self) -> None:
        """A narrow picture of 100 mm would be meters high, and its stitches would never be ready."""
        image = Image.new("RGB", (60, 3000), "white")
        ImageDraw.Draw(image).ellipse((10, 100, 50, 2900), fill=RED)
        artwork = self.convert(self.saved(image), width=100)
        self.assertTrue(artwork.shapes)
        self.assertLess(artwork.height, picture_module.HIGHEST + 1)
        self.assertGreater(artwork.height, 2 * max(HOOP_MM))
        # a size which fits is exactly what somebody asked for
        artwork = self.convert(self.saved(image), width=6)
        self.assertAlmostEqual(artwork.width, 6, delta=0.05)
        self.assertAlmostEqual(artwork.height, 6 * 2801 / 41, delta=6)

    def test_big_picture(self) -> None:
        image = self.square(Image.new("RGB", (300, 300), "white"), RED).resize((4000, 3000), Image.Resampling.NEAREST)
        artwork = self.convert(self.saved(image, "big.jpg"), width=100)
        # 1867 x 1400 pixels are red
        self.assertEqual((len(artwork.shapes), round(artwork.height)), (1, 75))


class DrawingTest(DigitizeTest):
    def test_pen_on_paper(self) -> None:
        """Several strokes over each other become one line, and shadows on the paper are not stitched."""
        random = np.random.default_rng(1)
        image = Image.new("RGB", (900, 900), "#d8cfc0")
        draw = ImageDraw.Draw(image)
        for shift in (-5, 0, 5):
            draw.line((150, 300 + shift, 750, 300 - shift), fill="#2a2a60", width=5)
        draw.ellipse((350, 450, 550, 650), outline="#2a2a60", width=7)
        draw.line((400, 750, 500, 800), fill="#c03028", width=16)
        pixels = np.array(image, dtype=float) * np.linspace(1.0, 0.72, 900)[:, None, None] + random.normal(0, 2.5, (900, 900, 1))
        path = str(self.folder / "drawing.jpg")
        Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(path, quality=92)
        self.assertEqual(read_picture(path, 90, None).kind, "drawing")
        artwork = self.convert(path, width=60)
        self.assertAlmostEqual(artwork.width, 60, delta=0.1)
        np.testing.assert_allclose(artwork.part, [1 / 6, 1 / 3, 5 / 6, 8 / 9], atol=0.02)
        self.assertEqual(len(colors(artwork)), 2)
        # the middle of what is drawn is at 45, 55 mm
        across = LineString([(-10, -35), (-10, -12)])
        crossed = unary_union([shape.geometry for shape in artwork.shapes]).intersection(across)
        self.assertEqual(crossed.geom_type, "LineString")
        self.assertLess(crossed.length, 2.2)
        self.assertFalse(covers(artwork.shapes, 0, 0) or covers(artwork.shapes, -25, 20))

    def test_one_pen_is_one_thread(self) -> None:
        """A child presses hard here and lightly there, but nobody changes the thread for that.  Another pen is another thread."""
        noise = np.random.default_rng(3).normal(0, 2.5, (900, 900, 1))
        image = Image.new("RGB", (900, 900), "#e8e6e0")
        draw = ImageDraw.Draw(image)
        # where there is less ink it is paler and a bit more gray
        for part, color in enumerate(("#c1334f", "#bb7080") * 4):
            draw.arc((150, 150, 750, 750), 45 * part, 45 * part + 45, fill=color, width=9)
        for second, count in ((None, 1), ("#2a4aa0", 2)):
            if second:
                draw.line((350, 450, 550, 450), fill=second, width=12)
            path = str(self.folder / "pen.jpg")
            pixels = np.array(image, dtype=float) * np.linspace(1.0, 0.72, 900)[:, None, None] + noise
            Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(path, quality=92)
            found, labels = drawing.find_colors(read_picture(path, 90, None), 6)
            self.assertEqual((len(found), len(np.unique(labels[labels >= 0]))), (count, count), second)

    def test_two_pens_are_two_threads(self) -> None:
        """Orange and red have nearly the same hue as an angle, but nobody wants a red sun."""
        for one, two in (("#ff7538", "#ee204d"), ("#1f3f9a", "#7a4ba8")):
            image = Image.new("RGB", (900, 900), "#f0ece2")
            draw = ImageDraw.Draw(image)
            draw.ellipse((120, 120, 380, 380), outline=one, width=16)
            draw.ellipse((500, 480, 800, 780), outline=two, width=16)
            draw.line((250, 500, 250, 800), fill="#26262a", width=14)
            path = str(self.folder / "pens.jpg")
            pixels = np.array(image, dtype=float) * np.linspace(1.0, 0.75, 900)[:, None, None]
            Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(path, quality=92)
            self.assertEqual(len(drawing.find_colors(read_picture(path, 90, None), 6)[0]), 3, one)

    def test_line_at_the_edge(self) -> None:
        """The arm of a child's drawing often ends where the paper ends.  A dark table doesn't belong to it."""
        image = Image.new("RGB", (900, 900), "#d0c8c0")
        draw = ImageDraw.Draw(image)
        draw.ellipse((300, 200, 600, 500), outline="#2a2a60", width=12)
        draw.line((450, 500, 450, 750), fill="#2a2a60", width=12)
        draw.line((0, 560, 899, 600), fill="#2a2a60", width=12)
        paper = np.linspace(1.0, 0.75, 900)[:, None, None]
        for table in (False, True):
            pixels = np.array(image, dtype=float) * paper
            if table:
                pixels[860:] = 40
            path = str(self.folder / "arm.jpg")
            Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(path, quality=92)
            artwork = self.convert(path, width=90)
            self.assertAlmostEqual(artwork.height / artwork.width, 550 / 900, delta=0.06, msg=str(table))

    def test_pencils_and_crayons(self) -> None:
        random = np.random.default_rng(2)
        grain = random.normal(0, 1, (400, 400, 3)).repeat(2, axis=0).repeat(2, axis=1)
        strokes = random.normal(0, 9, (200, 200, 1)).repeat(4, axis=0).repeat(4, axis=1)
        for filled, kind in ((False, "drawing"), (True, "flat")):
            image = Image.new("RGB", (800, 800), "#ebe7e2")
            draw = ImageDraw.Draw(image)
            draw.ellipse((150, 120, 650, 680), outline="#6f8fc4", width=5, fill="#e0a030" if filled else None)
            draw.line((250, 400, 550, 400), fill="#6f8fc4", width=5)
            pixels = np.array(image, dtype=float) + grain
            if filled:
                crayon = np.abs(np.array(image, dtype=float) - rgb("#e0a030")).max(axis=2, keepdims=True) < 5
                pixels = (pixels + strokes * crayon) * np.linspace(0.75, 0.7, 800)[:, None, None]
            path = str(self.folder / "scan.png")
            Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(path)
            picture = read_picture(path, 90, None)
            self.assertEqual((picture.kind, picture.crayons), (kind, filled))
        # thin lines, and not a bold one around every stroke of the crayon
        self.assertEqual({shape.role for shape in self.convert(path, width=90, style="outline").shapes}, {"run"})

    def test_crayons_on_paper_in_the_shade(self) -> None:
        """The paper between the strokes was stitched in gray, and the yellow became olive."""
        random = np.random.default_rng(4)
        crayons = (("#f4d02a", 120, -26), ("#f08a2c", 440, 26))
        image = Image.new("RGB", (800, 800), "#f2f0ea")
        draw = ImageDraw.Draw(image)
        for color, left, _x in crayons:
            draw.rectangle((left, 205, left + 240, 605), fill=color)
            for y in range(230, 600, 32):
                draw.line((left + 20, y + 12, left + 220, y - 12), fill="#f2f0ea", width=6)
            draw.rectangle((left, 205, left + 240, 605), outline="#55565a", width=7)
        drawn = np.array(image, dtype=float)
        wax = random.normal(0, 9, (200, 200, 1)).repeat(4, axis=0).repeat(4, axis=1) * (np.ptp(drawn, axis=2, keepdims=True) > 60)
        shade = np.linspace(0.78, 0.7, 800)[:, None, None] * (1.0, 0.98, 0.93)
        path = str(self.folder / "crayon.jpg")
        Image.fromarray(((drawn + wax + random.normal(0, 2, (800, 800, 1))) * shade).clip(0, 255).astype(np.uint8)).save(path, quality=90)
        artwork = self.convert(path, width=90)
        self.assertEqual(len(colors(artwork)), 3)
        for color, _left, x in crayons:
            [found] = [shape for shape in artwork.shapes if shape.role == "fill" and covers([shape], x, 0)]
            self.assertLess(float(difference(to_lab(rgb(color)[None])[0], to_lab(rgb(found.color)[None])[0])), 10, found.color)
            # without a gap for each stripe of white paper
            self.assertGreater(found.geometry.area, 0.97 * found.geometry.convex_hull.area)

    def test_clip_art_with_outlines_as_jpeg(self) -> None:
        """Its faces were made pretty like the ones in a photo."""
        image = Image.new("RGB", (900, 700), "white")
        draw = ImageDraw.Draw(image)
        for x, skin, shirt in ((230, "#f0c090", "#d02030"), (620, "#8a5a3a", "#f0b020")):
            draw.ellipse((x - 170, 330, x + 170, 900), fill=shirt, outline="#201010", width=9)
            draw.ellipse((x - 130, 70, x + 130, 390), fill=skin, outline="#201010", width=9)
            draw.ellipse((x - 70, 190, x - 40, 230), fill="#201010")
            draw.ellipse((x + 40, 190, x + 70, 230), fill="#201010")
            draw.chord((x - 50, 260, x + 50, 340), 0, 180, fill="#a02030", outline="#201010", width=6)
        for quality in (60, 90):
            path = self.folder / f"choir{quality}.jpg"
            image.save(path, quality=quality)
            self.assertEqual(read_picture(str(path), 90, None).kind, "flat")

    def test_sky_is_not_paper(self) -> None:
        random = np.random.default_rng(2)
        sky = np.linspace((120, 170, 230), (190, 210, 235), 600)[:, None] + random.normal(0, 3, (600, 800, 1))
        image = Image.fromarray(sky.clip(0, 255).astype(np.uint8))
        ImageDraw.Draw(image).line((100, 500, 700, 300), fill="#404850", width=14)
        path = str(self.folder / "sky.jpg")
        image.save(path, quality=92)
        self.assertNotEqual(read_picture(path, 90, None).kind, "drawing")


class MaskTest(TestCase):
    def test_components(self) -> None:
        mask = np.zeros((9, 9), dtype=bool)
        mask[1:3, 1:3] = mask[5:8, 5:8] = True
        self.assertEqual(components(mask)[0], 3)

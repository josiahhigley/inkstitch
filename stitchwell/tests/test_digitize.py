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
from stitchwell.digitize import picture as picture_module
from stitchwell.digitize import remarks
from stitchwell.digitize.masks import components
from stitchwell.digitize.picture import read_picture
from stitchwell.digitize.shapes import Maker
from stitchwell.fabrics import get_fabric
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

    def test_crop(self) -> None:
        artwork = self.convert(self.picture(self.two_areas), width=80, crop=[0.2, 0.2, 0.48, 0.8], background="keep")
        self.assertEqual(len(colors(artwork)), 1)
        self.assertAlmostEqual(artwork.height / artwork.width, 0.6 / 0.28, delta=0.05)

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
        self.assertEqual(len(colors(artwork)), 2)
        # the middle of what is drawn is at 45, 55 mm
        across = LineString([(-10, -35), (-10, -12)])
        crossed = unary_union([shape.geometry for shape in artwork.shapes]).intersection(across)
        self.assertEqual(crossed.geom_type, "LineString")
        self.assertLess(crossed.length, 2.2)
        self.assertFalse(covers(artwork.shapes, 0, 0) or covers(artwork.shapes, -25, 20))


class MaskTest(TestCase):
    def test_components(self) -> None:
        mask = np.zeros((9, 9), dtype=bool)
        mask[1:3, 1:3] = mask[5:8, 5:8] = True
        self.assertEqual(components(mask)[0], 3)

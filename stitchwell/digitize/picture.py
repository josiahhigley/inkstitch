# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Read a picture and find out what kind of picture it is."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..machine import HOOP_MM
from . import faces
from .color import norm, to_lab
from .masks import convex_hull, distance_inside, fill_from_neighbours, grow, opened
from .memory import Memory
from .svg import draw_svg

if TYPE_CHECKING:
    from .features import PetFace

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# Everything is measured on a picture of this size.  0.1 mm is more than thread can show.
WORKING_SIZE = 1000
# Enlarging a small picture more than this only makes its edges blurry
LARGEST_ENLARGEMENT = 2.3
# Only a computer uses six colors for that much of a picture
MANY_EXACT_COLORS = 0.6
MIN_PIXELS_PER_MM, MAX_PIXELS_PER_MM = 6.0, 16.0
# Whatever fits into the hoop has less pixels than this.  Of everything else only the size matters.
LARGEST_AREA = WORKING_SIZE ** 2
# Something narrow would become as high as a door, and stitching it would never end.  Nothing gets higher than this (mm).
HIGHEST = 4.0 * max(HOOP_MM)
# longer side of the copy which shows what is in the picture
GLANCE = 480
# What makes clip art with soft gradients different from a photo without a background: this much of the picture is empty, how colorful
# the rest is, how much the pixels differ from their neighbours (half and three quarters of them), and the share of its border with an outline
PLAIN_GROUND, COLORFUL, SMOOTH, OUTLINED = 0.2, 30, (0.65, 1.4), 0.28
# The same for clip art with even colors and too many lines to be smooth: the share of what is even and colorful, how much of that has one of
# 8 colors, how much of everything even has one of 10 colors, and the share of the border with an outline
EVEN, FEW_BRIGHT, FEW, SOME_OUTLINES = 0.1, 0.58, 0.48, 0.14


@dataclass
class Picture:
    # height x width x 3, 0...255.  The color below transparent parts is the one of the closest visible part.
    rgb: np.ndarray
    lab: np.ndarray
    # what can be seen.  None: everything
    opaque: Optional[np.ndarray]
    pixels_per_mm: float
    width_mm: float
    height_mm: float
    # "flat": clip art and logos, "drawing": lines on paper, "photo"
    kind: str = "flat"
    # areas are filled with crayons, so their edges are rough
    crayons: bool = False
    # colors fade into each other
    soft: bool = False
    # the size of the file in pixels, 0: the same as here
    original_size: int = 0
    notes: List[str] = field(default_factory=list)
    vector: bool = False
    # every color is the one which was meant, unlike in JPEG files and photos
    exact: bool = False
    # so much (Lab) JPEG files change a color next to an edge, 2: not at all
    noise: float = 3.5
    # the color (Lab) of a background which is not stitched
    plain: Optional[np.ndarray] = None
    # A small copy for questions which don't depend on the size of the design, so nobody has to ask twice.  None: take rgb
    glance: Optional[np.ndarray] = None
    # The same with more pixels, faces are found in it: nobody's eyes are somewhere else in a larger design.  Ask for close_look
    look: Optional[np.ndarray] = None
    # The faces of people and animals, and the animals whose eyes were drawn, all in pixels of rgb.  None: nobody has looked for them
    heads: Optional[List[faces.Face]] = None
    pets: Optional[List["PetFace"]] = None
    # left, top, right and bottom of what this shows of the file (0...1), outside of it if there is an empty margin around
    region: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    # The light on the paper below crayons: a small copy (RGB) with the same region as the picture which was looked at first
    paper: Optional[Tuple[np.ndarray, List[float]]] = None

    @property
    def size(self) -> Tuple[int, int]:
        height, width = self.lab.shape[:2]
        return height, width

    def pixels(self, millimeters: float) -> float:
        return millimeters * self.pixels_per_mm

    @property
    def close_look(self) -> np.ndarray:
        return self.look if self.look is not None else _at_most(self.rgb, faces.LOOK_AT)

    @property
    def close_scale(self) -> float:
        """Pixels of close_look for each one of rgb."""
        return max(self.close_look.shape) / max(self.size)

    @property
    def grain(self) -> float:
        """The size of a pixel of the file in mm.  Nothing in the picture is known more exactly."""
        return max(self.width_mm, self.height_mm) / (self.original_size or max(self.size))

    @property
    def shadow_width(self) -> float:
        """Half of the width (mm) of the pale shadows around everything in a JPEG file.  A block has 8 pixels, and noise is 2...6.5."""
        return (self.noise - 2) * self.grain


_drawings: Memory[Tuple[np.ndarray, float, List[str]]] = Memory(3)


def read_picture(path: str, width: float, crop: Optional[List[float]], whole: Optional[Picture] = None) -> Picture:
    """whole: the same file, if this is only another size or a part of it.  What it is and its background are known then."""
    notes: List[str] = []
    noise = None
    if path.lower().endswith((".svg", ".svgz")):
        used = min((abs(crop[2] - crop[0]), abs(crop[3] - crop[1])), default=1.0) if crop and len(crop) == 4 else 1.0
        size = int(np.clip(1600 / max(used, 0.1), 1600, 4000))
        drawn, scale, notes = _drawings.ask_about_file(path, size, lambda: draw_svg(path, size))
        rgba, notes = drawn.copy(), list(notes)
        natural_width = rgba.shape[1] / scale
    else:
        with Image.open(path) as image:
            quantization = getattr(image, "quantization", None)
            if quantization:
                noise = float(np.clip(0.1 * np.mean(quantization[0]), 2.0, 6.5))
            image.draft("RGB", (2400, 2400))
            # more pixels than this don't help, they only need memory
            image.thumbnail((2400, 2400), reducing_gap=2.0) if max(image.size) > 3200 and image.mode in ("RGB", "RGBA", "L") else None
            rgba = _to_rgba(ImageOps.exif_transpose(image))
        natural_width = 100.0
    rgba, region = _crop(rgba, crop)
    width = width or min(natural_width, 100.0)
    height = width * rgba.shape[0] / rgba.shape[1]
    original_size = max(rgba.shape[:2])
    best_size = min(WORKING_SIZE, LARGEST_ENLARGEMENT * original_size)
    pixels_per_mm = float(np.clip(best_size / max(width, height), MIN_PIXELS_PER_MM, MAX_PIXELS_PER_MM))
    pixels_per_mm = min(pixels_per_mm, float(np.sqrt(LARGEST_AREA / (width * height))))
    opaque = _transparency(rgba)
    rgb = _resize(rgba[..., :3], (max(8, round(width * pixels_per_mm)), max(8, round(height * pixels_per_mm))))
    # the same pixels for every width
    usual = [max(8, round(side * best_size / original_size)) for side in (rgba.shape[1], rgba.shape[0])]
    same = rgb if max(rgb.shape[:2]) == max(usual) else _resize(rgba[..., :3], (usual[0], usual[1]))
    if opaque is not None:
        opaque = cv2.resize(opaque, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA if rgb.shape[0] < opaque.shape[0]
                            else cv2.INTER_CUBIC) > 0.5
    counts = _count_colors(rgba)
    picture = Picture(rgb, to_lab(rgb), opaque, rgb.shape[1] / width, width, height, original_size=original_size, notes=notes,
                      region=region, glance=smaller_copy(same, GLANCE), look=_at_most(same, faces.LOOK_AT))
    picture.vector = path.lower().endswith((".svg", ".svgz"))
    picture.exact = picture.vector or counts.exact > MANY_EXACT_COLORS
    # some PNG files have been JPEG files before
    picture.noise = noise or (2.0 if picture.exact else Picture.noise)
    if whole is not None:
        picture.kind, picture.crayons, picture.soft, picture.plain = whole.kind, whole.crayons, whole.soft, whole.plain
        picture.paper = whole.paper
    else:
        picture.kind = "flat" if picture.vector else find_kind(picture, counts, rgba)
    if picture.paper is not None:
        _make_paper_white(picture, *picture.paper)
    return picture


def _to_rgba(image: Image.Image) -> np.ndarray:
    if image.mode.startswith(("I", "F")):
        # 16 bit, Pillow would cut off everything which is brighter than 255
        values = np.array(image, dtype=np.float32)
        gray = (values * 255 / max(65535.0 if image.mode.startswith("I") else 1.0, float(values.max()))).round().astype(np.uint8)
        image = Image.fromarray(gray)
    return np.array(image.convert("RGBA"))


def _crop(rgba: np.ndarray, crop: Optional[List[float]]) -> Tuple[np.ndarray, List[float]]:
    """The part and where it really is, because it has whole pixels."""
    everything = [0.0, 0.0, 1.0, 1.0]
    if not crop or len(crop) != 4:
        return rgba, everything
    height, width = rgba.shape[:2]
    left, right = sorted(min(max(float(value), 0.0), 1.0) for value in (crop[0], crop[2]))
    top, bottom = sorted(min(max(float(value), 0.0), 1.0) for value in (crop[1], crop[3]))
    x1, x2, y1, y2 = round(left * width), round(right * width), round(top * height), round(bottom * height)
    if min(x2 - x1, y2 - y1) < 8:
        return rgba, everything
    return rgba[y1:y2, x1:x2], [x1 / width, y1 / height, x2 / width, y2 / height]


def _transparency(rgba: np.ndarray) -> Optional[np.ndarray]:
    """What is visible, 0...1.  Changes the color of the invisible pixels, so that they don't shine through at the edges."""
    alpha = rgba[..., 3]
    if 25 < alpha.max() < 200:
        # everything is a bit transparent, like a watermark
        alpha = (alpha * (255.0 / alpha.max())).astype(np.uint8)
    if (alpha < 128).mean() < 0.002:
        return None
    edge = np.concatenate([rgba[0], rgba[-1], rgba[:, 0], rgba[:, -1]])
    page = np.median(edge, axis=0)
    if (np.abs(edge.astype(float) - page).max(axis=1) < 8).mean() > 0.9 and page[3] > 200:
        # an empty page around the picture, and somebody has only deleted what is inside
        weight = alpha[..., None] / np.float32(255)
        rgba[..., :3] = (rgba[..., :3] * weight + page[:3].astype(np.float32) * (1 - weight)).round().astype(np.uint8)
        return None
    solid = alpha > 200
    if not solid.any():
        return np.zeros(alpha.shape, dtype=np.float32)
    _distance, nearest = cv2.distanceTransformWithLabels((~solid).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.zeros((nearest.max() + 1, 3), dtype=np.uint8)
    colors[nearest[solid]] = rgba[..., :3][solid]
    rgba[..., :3][~solid] = colors[nearest[~solid]]
    return alpha.astype(np.float32) / 255


def smaller_copy(rgb: np.ndarray, size: int) -> np.ndarray:
    """size: of the longer side"""
    scale = size / max(rgb.shape[:2])
    return cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _at_most(rgb: np.ndarray, size: int) -> np.ndarray:
    return smaller_copy(rgb, size) if max(rgb.shape[:2]) > size else rgb


def _resize(rgb: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    factor = size[0] / rgb.shape[1]
    if factor <= 1:
        return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    # The blocks and halos of JPEG files get bigger too, so they have to go away before
    return cv2.resize(cv2.bilateralFilter(rgb, 5, 22, 1.6), size, interpolation=cv2.INTER_CUBIC)


@dataclass
class ColorCounts:
    """How often the most common colors are found, 0...1.

    Computers draw with exactly the same color everywhere.  A camera never does, not even for white paper.
    """
    # of all pixels
    first: float
    # The next six colors, as a part of what doesn't have the first one: there are also photos on plain white
    exact: float
    # The same, but colors which are nearly equal count as one
    similar: float

    @property
    def plain(self) -> bool:
        """Most likely the background was filled by a computer."""
        return self.first > 0.12


def _count_colors(rgba: np.ndarray) -> ColorCounts:
    step = max(1, max(rgba.shape[:2]) // 700)
    sample = rgba[::step, ::step].reshape(-1, 4)
    pixels: np.ndarray = sample[sample[:, 3] > 200, :3]
    if not len(pixels):
        return ColorCounts(1.0, 1.0, 1.0)
    # a dark photo has few colors because there are not many numbers for them
    brightest = max(float(np.percentile(pixels, 98)), 1.0)
    bright = np.minimum(pixels * (255 / brightest), 255).astype(np.uint8)
    first, exact = _most_common(pixels, 0)
    return ColorCounts(first * min(1.0, brightest / 200), exact * min(1.0, brightest / 200), _most_common(bright, 3)[1])


def _most_common(pixels: np.ndarray, bits: int) -> Tuple[float, float]:
    """The share of the most common color, and the one of the next six in the rest.  bits: how many of the last ones are ignored."""
    red, green, blue = pixels.astype(np.int32).T >> bits
    counts = np.sort(np.unique((red << 16) + (green << 8) + blue, return_counts=True)[1])[::-1]
    rest = int(counts[1:].sum())
    return float(counts[0] / len(pixels)), float(counts[1:7].sum() / rest) if rest else 1.0


def find_kind(picture: Picture, counts: ColorCounts, rgba: np.ndarray) -> str:
    """rgba: the pixels of the file.  Clip art has areas without any structure.  A photo has some everywhere, even in the sky."""
    small = cv2.resize(picture.lab, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    window = np.ones((5, 5), dtype=np.uint8)
    contrast = norm(cv2.dilate(small, window) - cv2.erode(small, window))
    lightness: np.ndarray = small[..., 0]
    if picture.opaque is not None:
        visible = cv2.resize(picture.opaque.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        contrast, lightness = contrast[visible], lightness[visible]
    if picture.exact or not contrast.size:
        return "flat"
    # in a dark photo everything has less contrast
    contrast = contrast * min(max(90 / max(float(np.percentile(lightness, 98)), 1.0), 1.0), 4.0)
    flat, strong = (contrast < 2.5).mean(), (contrast > 25).mean()
    is_flat = flat > 0.6 or (flat > 0.35 and (contrast < 5).mean() > 0.75)
    if is_flat or strong < 0.2:
        on_paper = _kind_on_paper(picture, counts, is_flat)
        picture.crayons = on_paper == "flat"
        if picture.crayons and not counts.plain:
            picture.paper = _paper_of(picture), picture.region
        if on_paper:
            return on_paper
    # a photo of something white on a dark table has few colors too, but nearly never exactly the same ones
    few_colors = counts.similar > 0.6 and (counts.plain or counts.exact > 0.4)
    if is_flat or few_colors or (counts.plain and counts.similar > 0.22):
        # in front of a smooth wall
        return "photo" if counts.similar < 0.35 and strong < 0.2 and faces.find(picture.close_look) else "flat"
    if _is_painted_in(rgba):
        return "flat"
    picture.soft = _is_rendered(rgba) and not any(face.person for face in faces.find(picture.close_look))
    return "flat" if picture.soft else "photo"


def _in_front_of_nothing(rgba: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """A small copy (RGB) and what isn't its plain background.  None if there is no such background."""
    if max(rgba.shape[:2]) > 500:
        rgba = smaller_copy(rgba, 500)
    rgb = rgba[..., :3].copy()
    ground = rgba[..., 3] < 200
    if ground.mean() < PLAIN_GROUND:
        colors, counts = np.unique(rgb.reshape(-1, 3), axis=0, return_counts=True)
        ground |= np.abs(rgb.astype(np.int16) - colors[counts.argmax()]).max(axis=2) <= 6
        if counts.max() < PLAIN_GROUND * ground.size:
            return None
    rgb[rgba[..., 3] < 200] = 255
    return rgb, ~ground


def _is_painted_in(rgba: np.ndarray) -> bool:
    """Clip art with dark outlines and even, bright colors between them.  In a photo every color has many shades."""
    found = _in_front_of_nothing(rgba)
    if found is None:
        return False
    # JPEG files have dirt around every line
    rgb, subject = cv2.medianBlur(found[0], 3), found[1]
    lab = to_lab(rgb)
    window = np.ones((3, 3), dtype=np.uint8)
    even = subject & (norm(cv2.dilate(lab, window) - cv2.erode(lab, window)) < 6)
    colorful = even & (np.hypot(lab[..., 1], lab[..., 2]) > COLORFUL)
    if colorful.sum() < EVEN * subject.sum():
        return False
    colors = (rgb.astype(np.int32) + 6) // 12 @ np.array([1 << 16, 1 << 8, 1])

    def share(where: np.ndarray, count: int) -> float:
        _colors, counts = np.unique(colors[where], return_counts=True)
        return float(np.sort(counts)[-count:].sum() / where.sum())

    if share(colorful, 8) < FEW_BRIGHT or share(even, 10) < FEW:
        return False
    subject = opened(subject, 1.0)
    return _outlined(to_lab(found[0])[..., 0], subject, distance_inside(subject)) > SOME_OUTLINES


def _is_rendered(rgba: np.ndarray) -> bool:
    """Clip art with soft gradients: colorful and in front of nothing.  It is smoother than any photo, or has black outlines."""
    found = _in_front_of_nothing(rgba)
    if found is None:
        return False
    lab = to_lab(found[0])
    subject = opened(found[1], 1.0)
    depth = distance_inside(subject)
    inner = depth > 3
    if inner.mean() < 0.03 or np.percentile(np.hypot(lab[..., 1], lab[..., 2])[inner], 80) < COLORFUL:
        return False
    grain = np.percentile(norm(lab - cv2.GaussianBlur(lab, (0, 0), 1.2))[inner], (50, 75))
    if grain[0] < SMOOTH[0] and grain[1] < SMOOTH[1]:
        return True
    return _outlined(lab[..., 0], subject, depth) > OUTLINED


def _outlined(lightness: np.ndarray, subject: np.ndarray, depth: np.ndarray) -> float:
    """How much of the border has the same dark line between the ground and brighter colors.  depth: distance to the ground"""
    width = 2 * max(2, round(0.012 * max(depth.shape))) + 1
    line = cv2.erode(np.where(subject, lightness, 100).astype(np.float32), np.ones((width, width), dtype=np.uint8))
    beyond = cv2.erode(np.where(depth > width / 2, lightness, 200).astype(np.float32), np.ones((2 * width + 1,) * 2, dtype=np.uint8))
    border = subject & (depth < 1.5)
    return float(((line < 35) & (beyond > line + 20) & (beyond < 150))[border].mean()) if border.any() else 0.0


@dataclass
class _Sheet:
    """What may be a photo of paper, a small copy.  All colors are Lab."""
    lab: np.ndarray
    # the most common color, and how light the paper is at every place
    middle: np.ndarray
    paper: np.ndarray
    pale: np.ndarray
    # what was drawn on it
    ink: np.ndarray


def _sheet(picture: Picture) -> _Sheet:
    lab = cv2.resize(picture.lab, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    size = max(lab.shape[:2])
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size // 25 * 2 + 1,) * 2)
    lightness = lab[..., 0]
    paper = np.asarray(cv2.morphologyEx(cv2.medianBlur(lightness, 5), cv2.MORPH_CLOSE, window), dtype=np.float32)
    middle = np.median(np.asarray(lab, dtype=float).reshape(-1, 3), axis=0)
    pale = np.hypot(*(lab[..., 1:] - middle[1:]).transpose(2, 0, 1)) < 12
    return _Sheet(lab, middle, paper, pale, (paper - lightness > 4) | ~pale)


def _paper_of(picture: Picture) -> np.ndarray:
    """The paper as if nothing was drawn on it (RGB), without its grain."""
    sheet = _sheet(picture)
    empty = _empty_paper(sheet.lab, sheet.ink)
    return cv2.cvtColor(cv2.GaussianBlur(empty, (0, 0), 0.04 * max(empty.shape)), cv2.COLOR_Lab2RGB) * 255


def _make_paper_white(picture: Picture, paper: np.ndarray, region: List[float]) -> None:
    """Everybody knows that paper is white, but in a photo it is gray or yellow, and so is everything which was painted on it.

    paper: what the paper looks like in this region of the file"""
    height, width = picture.size
    left, top, right, bottom = picture.region
    across, down = (region[2] - region[0]) / paper.shape[1], (region[3] - region[1]) / paper.shape[0]
    x = (left + (np.arange(width) + 0.5) / width * (right - left) - region[0]) / across - 0.5
    y = (top + (np.arange(height) + 0.5) / height * (bottom - top) - region[1]) / down - 0.5
    columns, rows = np.meshgrid(x.astype(np.float32), y.astype(np.float32))
    light = cv2.remap(paper.astype(np.float32), columns, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    picture.rgb = np.clip(picture.rgb * (255 / np.maximum(light, 1)), 0, 255).round().astype(np.uint8)
    picture.lab = to_lab(picture.rgb)


def _kind_on_paper(picture: Picture, counts: ColorCounts, is_flat: bool) -> Optional[str]:
    """Most of the picture has the same pale color, except for shadows.  What is on it is thin, or somebody filled it with crayons.

    None if this isn't a photo or a scan of paper.
    """
    found = _sheet(picture)
    lab, middle, paper, pale, ink = found.lab, found.middle, found.paper, found.pale, found.ink
    lightness = lab[..., 0]
    empty = _empty_paper(lab, ink)
    uneven = np.percentile(norm(empty - np.median(empty.reshape(-1, 3), axis=0)), 90)
    # more blue than this is the sky
    if np.hypot(*middle[1:]) > 25 or middle[0] < 45 or middle[2] < -10:
        return None
    # clip art has neither shadows nor the grain of paper
    grain = np.median(norm(lab - middle)[~grow(ink, 6)]) if not grow(ink, 6).all() else 0.0
    if is_flat and uneven < 2.5 and (counts.plain or grain < 0.3):
        return None
    # a sheet on a dark table is still a sheet
    bright = paper > 0.6 * middle[0]
    sheet = convex_hull(bright)
    if bright[sheet].mean() < 0.9:
        return None
    # shadows have a soft edge, pale areas of clip art have a hard one
    steps = norm(cv2.dilate(empty, np.ones((3, 3), dtype=np.uint8)) - cv2.erode(empty, np.ones((3, 3), dtype=np.uint8)))
    if counts.plain and (steps > 5).mean() > 0.004:
        return None
    share = (pale & (paper - lightness < 8))[sheet].mean()
    if share > 0.72:
        return None if _is_soft(lab, empty) and faces.find(picture.close_look) else "drawing"
    # The wall behind a person is never that even
    return "flat" if share > 0.5 and uneven < 6 and not faces.find(picture.close_look) else None


def _is_soft(lab: np.ndarray, empty: np.ndarray) -> bool:
    """Pens and pencils are much darker than the paper.  White fur in front of a gray wall isn't."""
    depth = norm(lab - empty).astype(np.float32)
    ridge = (depth > 10) & (depth >= cv2.dilate(depth, np.ones((5, 5), dtype=np.uint8)))
    return bool(ridge.any() and np.median(depth[ridge]) < 25)


def _empty_paper(lab: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """The picture without what was drawn on it."""
    places = np.arange(ink.size, dtype=np.int32).reshape(ink.shape)
    colors = lab.reshape(-1, 3)[fill_from_neighbours(places, grow(ink, 3))].astype(np.float32)
    return cv2.blur(cv2.merge([cv2.medianBlur(channel, 5) for channel in cv2.split(colors)]), (3, 3))

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Read a picture and find out what kind of picture it is."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import faces
from .color import to_lab
from .masks import convex_hull, fill_from_neighbours, grow
from .svg import draw_svg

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
    # left, top, right and bottom of what this shows of the file (0...1), outside of it if there is an empty margin around
    region: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])

    @property
    def size(self) -> Tuple[int, int]:
        height, width = self.lab.shape[:2]
        return height, width

    def pixels(self, millimeters: float) -> float:
        return millimeters * self.pixels_per_mm

    @property
    def grain(self) -> float:
        """The size of a pixel of the file in mm.  Nothing in the picture is known more exactly."""
        return max(self.width_mm, self.height_mm) / (self.original_size or max(self.size))

    @property
    def shadow_width(self) -> float:
        """Half of the width (mm) of the pale shadows around everything in a JPEG file.  A block has 8 pixels, and noise is 2...6.5."""
        return (self.noise - 2) * self.grain


def read_picture(path: str, width: float, crop: Optional[List[float]]) -> Picture:
    notes: List[str] = []
    noise = None
    if path.lower().endswith((".svg", ".svgz")):
        used = min((abs(crop[2] - crop[0]), abs(crop[3] - crop[1])), default=1.0) if crop and len(crop) == 4 else 1.0
        rgba, scale, notes = draw_svg(path, int(np.clip(1600 / max(used, 0.1), 1600, 4000)))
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
    pixels_per_mm = float(np.clip(min(WORKING_SIZE, LARGEST_ENLARGEMENT * original_size) / max(width, height), MIN_PIXELS_PER_MM, MAX_PIXELS_PER_MM))
    opaque = _transparency(rgba)
    rgb = _resize(rgba[..., :3], (max(8, round(width * pixels_per_mm)), max(8, round(height * pixels_per_mm))))
    if opaque is not None:
        opaque = cv2.resize(opaque, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA if rgb.shape[0] < opaque.shape[0]
                            else cv2.INTER_CUBIC) > 0.5
    counts = _count_colors(rgba)
    picture = Picture(rgb, to_lab(rgb), opaque, rgb.shape[1] / width, width, height, original_size=original_size, notes=notes,
                      region=region)
    picture.vector = path.lower().endswith((".svg", ".svgz"))
    picture.exact = picture.vector or counts.exact > MANY_EXACT_COLORS
    # some PNG files have been JPEG files before
    picture.noise = noise or (2.0 if picture.exact else Picture.noise)
    picture.kind = "flat" if picture.vector else find_kind(picture, counts)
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
    counts = np.sort(np.bincount((red << 16) + (green << 8) + blue))[::-1]
    rest = int(counts[1:].sum())
    return float(counts[0] / len(pixels)), float(counts[1:7].sum() / rest) if rest else 1.0


def find_kind(picture: Picture, counts: ColorCounts) -> str:
    """Clip art has areas without any structure.  A photo has some everywhere, even in the sky."""
    small = cv2.resize(picture.lab, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    window = np.ones((5, 5), dtype=np.uint8)
    contrast = np.linalg.norm(cv2.dilate(small, window) - cv2.erode(small, window), axis=2)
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
        if on_paper:
            return on_paper
    if is_flat or counts.similar > 0.6 or (counts.plain and counts.similar > 0.22):
        # in front of a smooth wall
        return "photo" if counts.similar < 0.35 and strong < 0.2 and faces.find(picture.rgb) else "flat"
    return "photo"


def _kind_on_paper(picture: Picture, counts: ColorCounts, is_flat: bool) -> Optional[str]:
    """Most of the picture has the same pale color, except for shadows.  What is on it is thin, or somebody filled it with crayons.

    None if this isn't a photo or a scan of paper.
    """
    lab = cv2.resize(picture.lab, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    size = max(lab.shape[:2])
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size // 25 * 2 + 1,) * 2)
    lightness = lab[..., 0]
    paper = np.asarray(cv2.morphologyEx(cv2.medianBlur(lightness, 5), cv2.MORPH_CLOSE, window), dtype=np.float32)
    middle = np.median(np.asarray(lab, dtype=float).reshape(-1, 3), axis=0)
    pale = np.hypot(*(lab[..., 1:] - middle[1:]).transpose(2, 0, 1)) < 12
    ink = (paper - lightness > 4) | ~pale
    empty = _empty_paper(lab, ink)
    uneven = np.percentile(np.linalg.norm(empty - np.median(empty.reshape(-1, 3), axis=0), axis=2), 90)
    # more blue than this is the sky
    if np.hypot(*middle[1:]) > 25 or middle[0] < 45 or middle[2] < -10:
        return None
    # clip art has neither shadows nor the grain of paper
    grain = np.median(np.linalg.norm(lab - middle, axis=2)[~grow(ink, 6)]) if not grow(ink, 6).all() else 0.0
    if is_flat and uneven < 2.5 and (counts.plain or grain < 0.3):
        return None
    # a sheet on a dark table is still a sheet
    bright = paper > 0.6 * middle[0]
    sheet = convex_hull(bright)
    if bright[sheet].mean() < 0.9:
        return None
    # shadows have a soft edge, pale areas of clip art have a hard one
    steps = np.linalg.norm(cv2.dilate(empty, np.ones((3, 3), dtype=np.uint8)) - cv2.erode(empty, np.ones((3, 3), dtype=np.uint8)), axis=2)
    if counts.plain and (steps > 5).mean() > 0.004:
        return None
    share = (pale & (paper - lightness < 8))[sheet].mean()
    if share > 0.72:
        return None if _is_soft(lab, empty) and faces.find(picture.rgb) else "drawing"
    # The wall behind a person is never that even
    return "flat" if share > 0.5 and uneven < 6 and not faces.find(picture.rgb) else None


def _is_soft(lab: np.ndarray, empty: np.ndarray) -> bool:
    """Pens and pencils are much darker than the paper.  White fur in front of a gray wall isn't."""
    depth = np.linalg.norm(lab - empty, axis=2).astype(np.float32)
    ridge = (depth > 10) & (depth >= cv2.dilate(depth, np.ones((5, 5), dtype=np.uint8)))
    return bool(ridge.any() and np.median(depth[ridge]) < 25)


def _empty_paper(lab: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """The picture without what was drawn on it."""
    places = np.arange(ink.size, dtype=np.int32).reshape(ink.shape)
    colors = lab.reshape(-1, 3)[fill_from_neighbours(places, grow(ink, 3))].astype(np.float32)
    return cv2.blur(cv2.merge([cv2.medianBlur(channel, 5) for channel in cv2.split(colors)]), (3, 3))

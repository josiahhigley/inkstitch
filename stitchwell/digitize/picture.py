# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Read a picture and find out what kind of picture it is."""

from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from .color import to_lab
from .svg import draw_svg

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# Everything is measured on a picture of this size.  0.1 mm is more than thread can show.
WORKING_SIZE = 1000
# this share of the pixels has one of six colors
FEW_COLORS = 0.6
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
    # the size of the file in pixels
    original_size: int = 0
    notes: List[str] = field(default_factory=list)
    vector: bool = False

    @property
    def size(self) -> tuple[int, int]:
        height, width = self.lab.shape[:2]
        return height, width

    def pixels(self, millimeters: float) -> float:
        return millimeters * self.pixels_per_mm

    @property
    def grain(self) -> float:
        """The size of a pixel of the file in mm.  Nothing in the picture is known more exactly."""
        return max(self.width_mm, self.height_mm) / max(self.original_size, 1)


def read_picture(path: str, width: float, crop: Optional[List[float]]) -> Picture:
    notes: List[str] = []
    if path.lower().endswith((".svg", ".svgz")):
        used = min((abs(crop[2] - crop[0]), abs(crop[3] - crop[1])), default=1.0) if crop and len(crop) == 4 else 1.0
        rgba, scale, notes = draw_svg(path, int(np.clip(1600 / max(used, 0.1), 1600, 4000)))
        natural_width = rgba.shape[1] / scale
    else:
        with Image.open(path) as image:
            image.draft("RGB", (2400, 2400))
            # more pixels than this don't help, they only need memory
            image.thumbnail((2400, 2400), reducing_gap=2.0) if max(image.size) > 3200 and image.mode in ("RGB", "RGBA", "L") else None
            rgba = _to_rgba(ImageOps.exif_transpose(image))
        natural_width = 100.0
    rgba = _crop(rgba, crop)
    width = width or min(natural_width, 100.0)
    height = width * rgba.shape[0] / rgba.shape[1]
    pixels_per_mm = float(np.clip(WORKING_SIZE / max(width, height), MIN_PIXELS_PER_MM, MAX_PIXELS_PER_MM))
    original_size = max(rgba.shape[:2])
    opaque = _transparency(rgba)
    rgb = _resize(rgba[..., :3], (max(8, round(width * pixels_per_mm)), max(8, round(height * pixels_per_mm))))
    if opaque is not None:
        opaque = cv2.resize(opaque, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA if rgb.shape[0] < opaque.shape[0]
                            else cv2.INTER_CUBIC) > 0.5
    simple = _has_few_colors(rgba)
    picture = Picture(rgb, to_lab(rgb), opaque, rgb.shape[1] / width, width, height, original_size=original_size, notes=notes)
    picture.vector = path.lower().endswith((".svg", ".svgz"))
    picture.kind = "flat" if picture.vector else find_kind(picture)
    if simple and picture.kind == "photo":
        picture.kind = "flat"
    return picture


def _to_rgba(image: Image.Image) -> np.ndarray:
    if image.mode.startswith(("I", "F")):
        # 16 bit, Pillow would cut off everything which is brighter than 255
        values = np.array(image, dtype=np.float32)
        gray = (values * 255 / max(65535.0 if image.mode.startswith("I") else 1.0, float(values.max()))).round().astype(np.uint8)
        image = Image.fromarray(gray)
    return np.array(image.convert("RGBA"))


def _crop(rgba: np.ndarray, crop: Optional[List[float]]) -> np.ndarray:
    if not crop or len(crop) != 4:
        return rgba
    height, width = rgba.shape[:2]
    left, right = sorted(min(max(float(value), 0.0), 1.0) for value in (crop[0], crop[2]))
    top, bottom = sorted(min(max(float(value), 0.0), 1.0) for value in (crop[1], crop[3]))
    part = rgba[round(top * height):round(bottom * height), round(left * width):round(right * width)]
    return part if min(part.shape[:2]) >= 8 else rgba


def _transparency(rgba: np.ndarray) -> Optional[np.ndarray]:
    """What is visible, 0...1.  Changes the color of the invisible pixels, so that they don't shine through at the edges."""
    alpha = rgba[..., 3]
    if 25 < alpha.max() < 200:
        # everything is a bit transparent, like a watermark
        alpha = (alpha * (255.0 / alpha.max())).astype(np.uint8)
    if (alpha < 128).mean() < 0.002:
        return None
    solid = alpha > 200
    if not solid.any():
        return np.zeros(alpha.shape, dtype=np.float32)
    _distance, nearest = cv2.distanceTransformWithLabels((~solid).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.zeros((nearest.max() + 1, 3), dtype=np.uint8)
    colors[nearest[solid]] = rgba[..., :3][solid]
    rgba[..., :3][~solid] = colors[nearest[~solid]]
    return alpha.astype(np.float32) / 255


def _resize(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    factor = size[0] / rgb.shape[1]
    if factor <= 1:
        return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    # The blocks and halos of JPEG files get bigger too, so they have to go away before
    return cv2.resize(cv2.bilateralFilter(rgb, 5, 22, 1.6), size, interpolation=cv2.INTER_CUBIC)


def _has_few_colors(rgba: np.ndarray) -> bool:
    """Logos and screenshots.  The most common color doesn't count, there are also photos on plain white."""
    step = max(1, max(rgba.shape[:2]) // 700)
    pixels = rgba[::step, ::step].reshape(-1, 4)
    red, green, blue = pixels[pixels[:, 3] > 200, :3].astype(np.int32).T >> 3
    if not len(red):
        return True
    counts = np.sort(np.bincount((red << 10) + (green << 5) + blue))[::-1]
    rest = counts[1:].sum()
    return bool(rest == 0 or counts[1:7].sum() > FEW_COLORS * rest)


def find_kind(picture: Picture) -> str:
    """Clip art has areas without any structure.  A photo has some everywhere, even in the sky."""
    small = cv2.resize(picture.lab, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    window = np.ones((5, 5), dtype=np.uint8)
    contrast = np.linalg.norm(cv2.dilate(small, window) - cv2.erode(small, window), axis=2)
    if picture.opaque is not None:
        contrast = contrast[cv2.resize(picture.opaque.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0]
    if not contrast.size:
        return "flat"
    flat, strong = (contrast < 2.5).mean(), (contrast > 25).mean()
    if flat > 0.6 or (flat > 0.35 and (contrast < 5).mean() > 0.75):
        return "drawing" if _is_paper(picture, uneven=True) else "flat"
    if strong < 0.16 and _is_paper(picture):
        return "drawing"
    return "photo"


def _is_paper(picture: Picture, uneven: bool = False) -> bool:
    """Most of the picture has the same pale color, except for shadows, and what is on it is thin.

    uneven: only if there are shadows, which a scan or clip art doesn't have.
    """
    lab = cv2.resize(picture.lab, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    size = max(lab.shape[:2])
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size // 25 * 2 + 1,) * 2)
    lightness = lab[..., 0]
    paper = np.asarray(cv2.morphologyEx(cv2.medianBlur(lightness, 5), cv2.MORPH_CLOSE, window), dtype=np.float32)
    ink = paper - lightness
    middle = np.median(np.asarray(lab, dtype=float).reshape(-1, 3), axis=0)
    if uneven:
        dark = paper < 0.6 * middle[0]
        if dark.mean() > 0.01 or np.ptp(np.percentile(paper, [10, 90])) < 6:
            return False
    pale = np.hypot(*(lab[..., 1:] - middle[1:]).transpose(2, 0, 1)) < 12
    return bool(np.hypot(*middle[1:]) < 25 and middle[0] > 45 and (pale & (ink < 8)).mean() > 0.8)

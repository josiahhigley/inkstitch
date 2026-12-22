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

    @property
    def size(self) -> tuple[int, int]:
        height, width = self.lab.shape[:2]
        return height, width

    def pixels(self, millimeters: float) -> float:
        return millimeters * self.pixels_per_mm


def read_picture(path: str, width: float, crop: Optional[List[float]]) -> Picture:
    notes: List[str] = []
    if path.lower().endswith((".svg", ".svgz")):
        rgba, scale, notes = draw_svg(path, 1600)
        natural_width = rgba.shape[1] / scale
    else:
        with Image.open(path) as image:
            image.draft("RGB", (2400, 2400))
            upright = ImageOps.exif_transpose(image)
            rgba = np.array(upright.convert("RGBA"))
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
    picture = Picture(rgb, to_lab(rgb), opaque, rgb.shape[1] / width, width, height, original_size=original_size, notes=notes)
    picture.kind = "flat" if path.lower().endswith((".svg", ".svgz")) else find_kind(picture)
    return picture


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
    if (alpha < 128).mean() < 0.002:
        return None
    solid = alpha > 200
    if not solid.any():
        solid = alpha > alpha.max() * 0.7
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


def find_kind(picture: Picture) -> str:
    """Clip art has areas without any structure.  A photo has some everywhere, even in the sky."""
    small = cv2.resize(picture.lab, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    window = np.ones((5, 5), dtype=np.uint8)
    contrast = np.linalg.norm(cv2.dilate(small, window) - cv2.erode(small, window), axis=2)
    if picture.opaque is not None:
        contrast = contrast[cv2.resize(picture.opaque.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0]
    flat, strong = (contrast < 2.5).mean(), (contrast > 25).mean()
    if flat > 0.6 or (flat > 0.35 and (contrast < 5).mean() > 0.75):
        return "flat"
    if strong < 0.16 and _is_paper(picture):
        return "drawing"
    return "photo"


def _is_paper(picture: Picture) -> bool:
    """Most of the picture has the same pale color, except for shadows, and what is on it is thin."""
    lab = cv2.resize(picture.lab, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    size = max(lab.shape[:2])
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size // 25 * 2 + 1,) * 2)
    lightness = lab[..., 0]
    paper = cv2.morphologyEx(cv2.medianBlur(lightness, 5), cv2.MORPH_CLOSE, window)
    ink = paper - lightness
    middle = np.median(lab.reshape(-1, 3), axis=0)
    pale = np.hypot(*(lab[..., 1:] - middle[1:]).transpose(2, 0, 1)) < 12
    return bool(np.hypot(*middle[1:]) < 25 and middle[0] > 45 and (pale & (ink < 8)).mean() > 0.8)

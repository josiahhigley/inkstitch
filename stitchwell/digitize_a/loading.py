# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Open every kind of picture: upright, with transparency, in a size which is good to work with."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from .vector import read_svg

# The longer side of the picture in pixels while it is analyzed
MIN_WORK_SIZE = 700
MAX_WORK_SIZE = 1100
WORK_PIXELS_PER_MM = 9.0


@dataclass
class Picture:
    # (height, width, 3), 0 to 255
    rgb: np.ndarray
    # (height, width), 0 to 1
    alpha: np.ndarray
    # mm
    width: float
    height: float
    # clean edges and colors, because it was drawn from vectors
    vector: bool = False
    # pixels of the file for each pixel here, more than 1 for large pictures
    reduction: float = 1.0

    @property
    def scale(self) -> float:
        """Pixels per mm."""
        return self.rgb.shape[1] / self.width

    @property
    def shape(self) -> Tuple[int, int]:
        return self.rgb.shape[0], self.rgb.shape[1]

    @property
    def transparent(self) -> bool:
        return bool((self.alpha < 0.5).mean() > 0.002)


def load_picture(path: str, width: float, crop: Optional[List[float]] = None) -> Picture:
    is_svg = Path(path).suffix.lower() in (".svg", ".svgz")
    image = read_svg(path, 1600) if is_svg else _open(path)
    box = crop_box(image.size, crop)
    if box:
        image = image.crop(box)
    if image.width < 2 or image.height < 2:
        raise ValueError("This picture is too small.")
    # 0: the natural size.  Pictures don't have one, so it is a size which fits into every hoop.
    width = width or 100.0 * min(1.0, image.width / image.height)
    height = width * image.height / image.width

    size = float(np.clip(max(width, height) * WORK_PIXELS_PER_MM, MIN_WORK_SIZE, MAX_WORK_SIZE))
    factor = size / max(image.size)
    pixels = np.array(image.convert("RGBA"))
    pixels = _resize(pixels, factor, smooth=not is_svg)
    return Picture(pixels[..., :3], pixels[..., 3].astype(np.float32) / 255, width, height, is_svg, 1 / factor)


def _open(path: str) -> Image.Image:
    if Path(path).suffix.lower() in (".heic", ".heif", ".avif"):
        import pillow_heif
        pillow_heif.register_heif_opener()
    image: Image.Image
    with Image.open(path) as opened:
        # much faster for the pictures of a phone, ignored for other formats
        opened.draft("RGB", (2 * MAX_WORK_SIZE, 2 * MAX_WORK_SIZE))
        image = ImageOps.exif_transpose(opened)
        image = image.convert("RGBA" if image.has_transparency_data else "RGB")
    return image


def crop_box(size: Tuple[int, int], crop: Optional[List[float]]) -> Optional[Tuple[int, int, int, int]]:
    if not crop or len(crop) != 4:
        return None
    left, right = sorted((min(max(crop[0], 0.0), 1.0), min(max(crop[2], 0.0), 1.0)))
    top, bottom = sorted((min(max(crop[1], 0.0), 1.0), min(max(crop[3], 0.0), 1.0)))
    if right - left < 0.01 or bottom - top < 0.01:
        return None
    return round(left * size[0]), round(top * size[1]), round(right * size[0]), round(bottom * size[1])


def _resize(pixels: np.ndarray, factor: float, smooth: bool) -> np.ndarray:
    """Transparent pixels often have a random color, it must not get mixed into the edges."""
    size = (max(2, round(pixels.shape[1] * factor)), max(2, round(pixels.shape[0] * factor)))
    if not smooth:
        return cv2.resize(pixels, size, interpolation=cv2.INTER_NEAREST)
    interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC
    if (pixels[..., 3] == 255).all():
        return cv2.resize(pixels, size, interpolation=interpolation)
    values = pixels.astype(np.float32)
    values[..., :3] *= values[..., 3:] / 255
    values = np.clip(cv2.resize(values, size, interpolation=interpolation), 0, 255)
    alpha = values[..., 3:]
    values[..., :3] = np.where(alpha > 4, values[..., :3] * 255 / np.maximum(alpha, 1), 255)
    return np.clip(np.round(values), 0, 255).astype(np.uint8)

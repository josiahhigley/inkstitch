# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Open pictures: upright, cropped, in a sensible size, and find out what kind of picture it is."""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

from .colors import choose_threads, color_bins, difference, nearest, to_lab

# Phone pictures are much larger than what thread can show
MAX_SIZE = 2400
ANALYSIS_SIZE = 500

CLIPART = "clipart"
PHOTO = "photo"
# a drawing on paper: lines, shadows and wrinkles, but no areas of color
DRAWING = "drawing"


@dataclass
class Picture:
    # 8 bit RGB
    rgb: np.ndarray
    # what is there at all: False where the picture is transparent.  None if it isn't transparent anywhere
    opaque: Optional[np.ndarray] = None
    kind: str = CLIPART

    @property
    def size(self) -> Tuple[int, int]:
        """height, width"""
        return self.rgb.shape[0], self.rgb.shape[1]

    def cut(self, box: Tuple[int, int, int, int]) -> 'Picture':
        left, top, right, bottom = box
        return Picture(self.rgb[top:bottom, left:right], None if self.opaque is None else self.opaque[top:bottom, left:right], self.kind)

    def resized(self, size: Tuple[int, int]) -> 'Picture':
        """size: height, width"""
        if size == self.size:
            return self
        shrink = size[0] < self.size[0]
        rgb = cv2.resize(self.rgb, (size[1], size[0]), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
        opaque = None
        if self.opaque is not None:
            opaque = cv2.resize(self.opaque.astype(np.float32), (size[1], size[0]), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR) >= 0.5
        return Picture(rgb, opaque, self.kind)

    def limited(self, long_side: int, enlarge: bool = False) -> 'Picture':
        factor = long_side / max(self.size)
        if factor >= 1 and not enlarge:
            return self
        return self.resized((max(1, round(self.size[0] * factor)), max(1, round(self.size[1] * factor))))


def is_svg(path: str) -> bool:
    return Path(path).suffix.lower() in (".svg", ".svgz")


def load(path: str) -> Picture:
    if Path(path).suffix.lower() in (".heic", ".heif", ".avif"):
        import pillow_heif
        pillow_heif.register_heif_opener()
    with Image.open(path) as file:
        # makes opening large JPEG files a lot faster
        file.draft(None, (MAX_SIZE, MAX_SIZE))
        image: Image.Image = ImageOps.exif_transpose(file)
        image = _in_srgb(image)
        image.thumbnail((MAX_SIZE, MAX_SIZE), Image.Resampling.LANCZOS)
        pixels = np.array(image)
    rgb, alpha = pixels[:, :, :3].copy(), pixels[:, :, 3]
    if alpha.min() >= 250:
        return Picture(rgb)
    opaque = alpha >= 128
    # The hidden colors of transparent pixels are often black, they must not bleed in when the size changes
    rgb = _spread_colors(rgb, alpha >= 200 if (alpha >= 200).any() else opaque)
    return Picture(rgb, opaque)


def _in_srgb(image: Image.Image) -> Image.Image:
    profile = image.info.get("icc_profile")
    if image.mode.startswith("I;16") or image.mode in ("I", "F"):
        values = np.array(image, dtype=np.float32)
        image = Image.fromarray(np.clip(values / max(float(values.max()), 1) * 255, 0, 255).astype(np.uint8))
    result = image.convert("RGBA")
    if profile and image.mode in ("RGB", "RGBA"):
        try:
            converted = ImageCms.profileToProfile(result.convert("RGB"), ImageCms.ImageCmsProfile(io.BytesIO(profile)), ImageCms.createProfile("sRGB"))
        except (ImageCms.PyCMSError, OSError):
            return result
        if converted is not None:
            converted.putalpha(result.getchannel("A"))
            return converted
    return result


def _spread_colors(rgb: np.ndarray, known: np.ndarray) -> np.ndarray:
    if known.all() or not known.any():
        return rgb
    _distance, labels = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.zeros((labels.max() + 1, 3), dtype=np.uint8)
    colors[labels[known]] = rgb[known]
    return np.where(known[..., None], rgb, colors[labels])


def crop_box(size: Tuple[int, int], crop: Optional[List[float]]) -> Tuple[int, int, int, int]:
    height, width = size
    if not crop or len(crop) != 4:
        return 0, 0, width, height
    left, right = sorted((float(np.clip(crop[0], 0, 1)), float(np.clip(crop[2], 0, 1))))
    top, bottom = sorted((float(np.clip(crop[1], 0, 1)), float(np.clip(crop[3], 0, 1))))
    box = round(left * width), round(top * height), round(right * width), round(bottom * height)
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        return 0, 0, width, height
    return box


def find_kind(picture: Picture) -> str:
    small = picture.limited(ANALYSIS_SIZE)
    lab = cv2.medianBlur(to_lab(small.rgb), 3)
    opaque = np.ones(small.size, dtype=bool) if small.opaque is None else small.opaque
    if not opaque.any():
        return CLIPART
    kernel = np.ones((5, 5), np.uint8)
    flat = ((cv2.dilate(lab, kernel) - cv2.erode(lab, kernel)).max(axis=2) < 5) & opaque
    flat_share = flat.sum() / opaque.sum()
    if flat_share < 0.6:
        return PHOTO
    _means, weights = color_bins(lab[opaque], np.ones(int(opaque.sum())), 6)
    common = np.sort(weights)[::-1][:12].sum() / weights.sum()
    palette = choose_threads(lab[flat], np.ones(int(flat.sum())), 8)
    known = (difference(lab, palette[nearest(lab, palette)])[opaque] < 5).mean()
    if picture.opaque is None and known < 0.92 and common < 0.95 and _is_paper(lab):
        return DRAWING
    return CLIPART if known > 0.8 or flat_share > 0.8 else PHOTO


def _is_paper(lab: np.ndarray) -> bool:
    """Bright, nearly without color and with little on it."""
    ink = ink_strength(lab)
    blank = ink < 8
    paper = np.median(lab[blank], axis=0) if blank.any() else np.zeros(3)
    return bool(blank.mean() > 0.8 and paper[0] > 45 and np.hypot(paper[1], paper[2]) < 25)


def ink_strength(lab: np.ndarray, size: float = 0.06) -> np.ndarray:
    """How different each pixel is from the paper around it.  Shadows on the paper don't matter."""
    return np.sqrt(((lab - paper_color(lab, size)) ** 2 * (1, 1, 1)).sum(axis=2))


def paper_color(lab: np.ndarray, size: float = 0.06) -> np.ndarray:
    radius = max(3, round(max(lab.shape[:2]) * size / 2))
    small = cv2.resize(lab, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) if min(lab.shape[:2]) > 100 else lab
    radius = max(2, round(radius * small.shape[0] / lab.shape[0]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    closed = cv2.morphologyEx(small[:, :, 0], cv2.MORPH_CLOSE, kernel)
    # the color of the paper is taken where the paper can be seen
    seen = (small[:, :, 0] > closed - 6).astype(np.float32)
    blur = 2 * radius + 1
    weight = cv2.GaussianBlur(seen, (0, 0), blur / 2) + 1e-3
    result = np.stack([cv2.GaussianBlur(small[:, :, channel] * seen, (0, 0), blur / 2) / weight for channel in range(3)], axis=2)
    result[:, :, 0] = np.where(seen > 0, small[:, :, 0], closed)
    result[:, :, 0] = cv2.GaussianBlur(result[:, :, 0], (0, 0), max(1.0, radius / 4))
    return cv2.resize(result.astype(np.float32), (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_LINEAR)

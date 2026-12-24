# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""A small picture of the shapes which were found in a picture, to choose a style before there are any stitches."""

from typing import Dict, List, Optional

import cv2
import numpy as np

from .artwork import Artwork
from .machine import rgb

# pixels
SIZE = 240
# Thinner lines can't be seen
THINNEST_LINE = 1.6
# it is drawn larger, so that its edges get smooth
SMOOTH = 3
# digits after the point in the coordinates of OpenCV
SHIFT = 4


def miniature(artwork: Artwork, colors: Dict[str, Optional[str]], fabric_color: str) -> np.ndarray:
    """BGR.  colors: the threads which were chosen, see model.Item"""
    shapes = [(shape, colors.get(shape.color, shape.color)) for shape in artwork.shapes if not shape.geometry.is_empty]
    if not shapes:
        return _canvas(SIZE, SIZE, fabric_color)
    bounds = np.array([shape.geometry.bounds for shape, _color in shapes])
    (left, top), (right, bottom) = bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)
    scale = SMOOTH * SIZE / max(right - left, bottom - top, 1.0)
    width, height = (max(1, round(length * scale)) for length in (right - left, bottom - top))
    image = _canvas(width, height, fabric_color)
    for shape, color in shapes:
        if color is None:
            continue
        geometry = shape.geometry
        if shape.role == "run":
            geometry = geometry.buffer(max(0.0, (THINNEST_LINE * SMOOTH / scale - 0.4) / 2))
        for part in getattr(geometry, "geoms", [geometry]):
            if part.geom_type == "Polygon":
                rings: List[np.ndarray] = [((np.array(ring.coords)[:, :2] - (left, top)) * scale * 2 ** SHIFT).round().astype(np.int32)
                                           for ring in (part.exterior, *part.interiors)]
                cv2.fillPoly(image, rings, _bgr(color), cv2.LINE_8, SHIFT)
    return np.asarray(cv2.resize(image, (max(1, width // SMOOTH), max(1, height // SMOOTH)), interpolation=cv2.INTER_AREA))


def _canvas(width: int, height: int, color: str) -> np.ndarray:
    return np.full((height, width, 3), _bgr(color), dtype=np.uint8)


def _bgr(color: str) -> List[int]:
    return [int(value) for value in rgb(color)][::-1]

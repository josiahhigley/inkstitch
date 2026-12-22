# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Only lines, like a page of a coloring book."""

from typing import Dict

import cv2
import numpy as np

from .masks import NOTHING, closed, distance_to, grow, parts_of


def add_edges(labels: np.ndarray, colors: np.ndarray, line_masks: Dict[int, np.ndarray], width_mm: float, ppm: float) -> int:
    """Draw a line where areas without an outline end.  Returns the color of the lines (index)."""
    main = _main_color(colors, line_masks)
    lines = np.zeros(labels.shape, dtype=bool)
    for mask in line_masks.values():
        lines |= mask
    if lines.any():
        # the thicker the outlines of the picture are, the bolder are the new ones
        width_mm = max(width_mm, min(1.5, 2 * float(np.median(_ridge(lines))) / ppm))
    padded = np.pad(labels, 1, constant_values=NOTHING)
    edge = np.zeros(padded.shape, dtype=bool)
    for shift, axis in ((1, 0), (1, 1)):
        other = np.roll(padded, shift, axis)
        edge |= padded != other
    edge = edge[1:-1, 1:-1]
    # Edges next to a line are the edges of the line
    edge &= distance_to(lines) > 0.9 * ppm
    result = np.zeros(labels.shape, dtype=bool)
    for box, part, _area in parts_of(edge, margin=round(2 * ppm)):
        rows, columns = np.nonzero(part)
        if np.hypot(np.ptp(rows), np.ptp(columns)) > 3 * ppm:
            result[box] |= grow(part, width_mm * ppm / 2)
    # they have to touch the lines which are there already
    gaps = closed(result | lines, 0.8 * ppm) & ~lines & grow(result, 1.2 * ppm)
    line_masks[main] = line_masks.get(main, np.zeros(labels.shape, dtype=bool)) | result | gaps
    return main


def _main_color(colors: np.ndarray, line_masks: Dict[int, np.ndarray]) -> int:
    if line_masks:
        areas = {index: mask.sum() * (1.5 - colors[index][0] / 100) for index, mask in line_masks.items()}
        return max(areas, key=lambda index: areas[index])
    return int(np.argmin(colors[:, 0]))


def _ridge(mask: np.ndarray) -> np.ndarray:
    """Half the width of lines along their centers, in pixels."""
    distance = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)[1:-1, 1:-1]
    top = distance >= cv2.dilate(distance, np.ones((3, 3), dtype=np.uint8)) - 1e-3
    return distance[top & (distance > 1)] if (top & (distance > 1)).any() else np.array([1.0])

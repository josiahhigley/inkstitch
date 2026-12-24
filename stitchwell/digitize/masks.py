# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Small helpers for masks (bool pictures) and label maps (the number of the color of every pixel, -1: nothing)."""

from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

NOTHING = -1
Slices = Tuple[slice, slice]


def distance_inside(mask: np.ndarray) -> np.ndarray:
    """How far it is to the edge, in pixels.  What is outside of the picture doesn't belong to the mask."""
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_5)[1:-1, 1:-1]


def distance_to(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.full(mask.shape, 1e6, dtype=np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)


def grow(mask: np.ndarray, radius: float) -> np.ndarray:
    return distance_to(mask) <= radius if radius > 0 else mask


def shrink(mask: np.ndarray, radius: float) -> np.ndarray:
    return distance_inside(mask) > radius if radius > 0 else mask


def opened(mask: np.ndarray, radius: float) -> np.ndarray:
    """Without everything which is narrower than twice the radius."""
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return mask.copy()
    # one of many colors is only somewhere in the picture
    box = slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)
    part, result = mask[box], np.zeros(mask.shape, dtype=bool)
    result[box] = grow(shrink(part, radius), radius) & part
    return result


def closed(mask: np.ndarray, radius: float) -> np.ndarray:
    """With everything filled which is narrower than twice the radius."""
    size = int(radius) + 2
    padded = np.pad(mask, size)
    return (shrink(grow(padded, radius), radius) | padded)[size:-size, size:-size]


def convex_hull(mask: np.ndarray) -> np.ndarray:
    points = np.argwhere(mask)[:, ::-1].astype(np.int32)
    return cv2.fillConvexPoly(np.zeros(mask.shape, dtype=np.uint8), cv2.convexHull(points), 1) > 0 if len(points) else mask


def components(mask: np.ndarray, diagonal: bool = True) -> Tuple[int, np.ndarray, np.ndarray]:
    """Number of parts (the first one is number 1), the number of the part for each pixel, statistics of OpenCV."""
    count, parts, stats, _centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8 if diagonal else 4)
    return count, parts, stats


def box_of(stats: np.ndarray, index: int, size: Tuple[int, ...], margin: int = 0) -> Slices:
    left, top, width, height = (int(value) for value in stats[index, :4])
    return (slice(max(0, top - margin), min(size[0], top + height + margin)),
            slice(max(0, left - margin), min(size[1], left + width + margin)))


def parts_of(mask: np.ndarray, margin: int = 0, diagonal: bool = True) -> Iterator[Tuple[Slices, np.ndarray, int]]:
    """Every connected part: where it is, its mask inside of this box, and its area in pixels."""
    if not mask.any():
        return
    count, parts, stats = components(mask, diagonal)
    for index in range(1, count):
        box = box_of(stats, index, mask.shape, margin)
        yield box, parts[box] == index, int(stats[index, cv2.CC_STAT_AREA])


def fill_from_neighbours(labels: np.ndarray, unknown: np.ndarray, allowed: Optional[np.ndarray] = None) -> np.ndarray:
    """Every unknown pixel gets the label of the closest pixel which is known."""
    known = ~unknown if allowed is None else ~unknown & allowed
    if not known.any() or not unknown.any():
        return labels
    _distance, nearest = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
    of_seed = np.zeros(nearest.max() + 1, dtype=labels.dtype)
    of_seed[nearest[known]] = labels[known]
    result = labels.copy()
    result[unknown] = of_seed[nearest[unknown]]
    return result

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Smooth lines and outlines: curves become round, corners stay sharp, and only few points are left."""

from typing import List, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

# an outline may differ this much from the smooth curve (mm)
TOLERANCE = 0.06


def lengths(points: np.ndarray) -> np.ndarray:
    """The distance from the start for every point of a line."""
    steps = np.diff(points, axis=0)
    return np.concatenate([[0.0], np.cumsum(np.hypot(steps[:, 0], steps[:, 1]))])


def resample(points: np.ndarray, step: float, values: Tuple[np.ndarray, ...] = ()) -> Tuple[np.ndarray, ...]:
    """The same line with equal steps.  values: numbers for every point, which are interpolated."""
    along = lengths(points)
    count = max(2, round(along[-1] / step) + 1)
    at = np.linspace(0, along[-1], count)
    line = np.stack([np.interp(at, along, points[:, 0]), np.interp(at, along, points[:, 1])], axis=1)
    return (line, *(np.interp(at, along, value) for value in values))


def _kernel(sigma: float) -> np.ndarray:
    size = max(1, int(np.ceil(3 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-size, size + 1) / sigma) ** 2)
    return kernel / kernel.sum()


def smooth_values(values: np.ndarray, sigma: float, closed: bool = False) -> np.ndarray:
    """sigma is measured in points.  The ends of an open line stay where they are."""
    if sigma < 0.3 or len(values) < 3:
        return values
    kernel = _kernel(min(sigma, len(values) / 3))
    size = len(kernel) // 2
    values = np.asarray(values, dtype=float)
    if closed:
        padded = np.take(values, np.arange(-size, len(values) + size), axis=0, mode='wrap')
    else:
        before, after = np.arange(size, 0, -1), np.arange(1, size + 1)
        last = len(values) - 1
        padded = np.concatenate([2 * values[:1] - values[np.minimum(before, last)], values, 2 * values[-1:] - values[np.maximum(last - after, 0)]])
    if padded.ndim == 1:
        return np.convolve(padded, kernel, mode='valid')
    return np.stack([np.convolve(padded[:, axis], kernel, mode='valid') for axis in range(padded.shape[1])], axis=1)


def _smooth_line(points: np.ndarray, sigma: float, closed: bool) -> np.ndarray:
    # The second round gives back what the first one has cut off from round shapes
    once = smooth_values(points, sigma, closed)
    return 2 * once - smooth_values(once, sigma, closed)


def find_corners(points: np.ndarray, reach: int, closed: bool, min_angle: float = 48.0) -> np.ndarray:
    """Indices of points where the direction changes suddenly.  points have equal steps, reach is the size of a corner in steps."""
    count = len(points)
    if count < 2 * reach + 3:
        return np.zeros(0, dtype=int)

    def turn(distance: int) -> np.ndarray:
        index = np.arange(count)
        if closed:
            before, after = points[(index - distance) % count], points[(index + distance) % count]
        else:
            before, after = points[np.maximum(index - distance, 0)], points[np.minimum(index + distance, count - 1)]
        first, second = points - before, after - points
        cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        return np.abs(np.degrees(np.arctan2(cross, (first * second).sum(axis=1))))

    wide, narrow = turn(reach), turn(max(1, reach // 2))
    if not closed:
        wide[:reach // 2] = wide[count - reach // 2:] = 0
    # a round curve turns half as much on half of the way, a corner doesn't
    score = np.where(narrow > 0.68 * wide, wide, 0)
    corners: List[int] = []
    for index in np.argsort(-score):
        if score[index] < min_angle:
            break
        gaps = [abs(int(index) - corner) for corner in corners]
        if closed:
            gaps = [min(gap, count - gap) for gap in gaps]
        if all(gap > reach for gap in gaps):
            corners.append(int(index))
    return np.array(sorted(corners), dtype=int)


def smooth_ring(ring: np.ndarray, pixels_per_mm: float, sigma_mm: float) -> np.ndarray:
    """A closed outline in pixels, without the repeated point at the end."""
    step = 0.15 * pixels_per_mm
    points = resample(np.vstack([ring, ring[:1]]).astype(float), step)[0][:-1]
    if len(points) < 8:
        return points
    rough = _smooth_line(points, 0.12 * pixels_per_mm / step + 0.4 * sigma_mm * pixels_per_mm / step, True)
    corners = find_corners(rough, max(3, round((0.55 + sigma_mm) * pixels_per_mm / step)), True)
    sigma = sigma_mm * pixels_per_mm / step
    if not len(corners):
        return _smooth_line(points, sigma, True)
    pieces = []
    for start, end in zip(corners, np.append(corners[1:], corners[0] + len(points))):
        piece = rough[np.arange(start, end + 1) % len(points)]
        pieces.append(_smooth_line(piece, sigma, False)[:-1])
    return np.concatenate(pieces)


def smooth_open_line(points: np.ndarray, sigma: float) -> np.ndarray:
    return _smooth_line(points, sigma, False)


def polygons_of(mask: np.ndarray, pixels_per_mm: float, sigma_mm: float = 0.3, min_area: float = 0.0) -> List[Polygon]:
    """The areas of a mask as smooth polygons in pixels."""
    # Pixels are squares, the outline runs around them and not through their centers
    contours, hierarchy = cv2.findContours(cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                                           cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer: List[BaseGeometry] = []
    holes: List[BaseGeometry] = []
    for index, contour in enumerate(contours):
        if len(contour) < 4:
            continue
        ring = smooth_ring(contour[:, 0].astype(float) - 1, pixels_per_mm, sigma_mm)
        if len(ring) < 4:
            continue
        polygon = Polygon(ring).buffer(0)
        is_hole = hierarchy[0][index][3] >= 0
        (holes if is_hole else outer).append(polygon.buffer(0 if is_hole else 0.5, join_style="mitre"))
    if not outer:
        return []
    area = unary_union(outer)
    if holes:
        area = area.difference(unary_union(holes))
    return [part for part in polygons_in(area.simplify(TOLERANCE * pixels_per_mm)) if part.area >= max(min_area, 1.0)]


def polygons_in(geometry: BaseGeometry) -> List[Polygon]:
    if isinstance(geometry, Polygon):
        return [] if geometry.is_empty else [geometry]
    if isinstance(geometry, MultiPolygon) or hasattr(geometry, 'geoms'):
        return [polygon for part in geometry.geoms for polygon in polygons_in(part)]
    return []


def simplify_line(points: np.ndarray, tolerance: float) -> np.ndarray:
    return np.array(LineString(points).simplify(tolerance).coords) if len(points) > 2 else points

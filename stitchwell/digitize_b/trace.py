# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""From pixels to smooth outlines with crisp corners and few points."""

from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

# How far the outline may be away from the traced one (mm)
TOLERANCE = 0.05


def polygons_of(geometry: BaseGeometry, min_area: float = 0.0) -> List[Polygon]:
    parts = getattr(geometry, "geoms", [geometry])
    result: List[Polygon] = []
    for part in parts:
        if isinstance(part, Polygon):
            if part.area > min_area:
                result.append(part)
        elif hasattr(part, "geoms"):
            result += polygons_of(part, min_area)
    return result


def trace(mask: np.ndarray, pixels_per_mm: float, smooth: float = 0.25, corner_angle: float = 50, min_hole: float = 0.5) -> List[Polygon]:
    """The areas of a mask as polygons in mm, with the origin at the top left of the picture.

    smooth: how much curves are evened out (mm), min_hole: smaller holes are closed (mm²)
    """
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    rings = [_ring(contour[:, 0].astype(np.float64), pixels_per_mm, smooth, corner_angle) for contour in contours]
    result: List[Polygon] = []
    for index, ring in enumerate(rings):
        if hierarchy[0][index][3] >= 0 or ring is None:
            continue
        holes = []
        child = hierarchy[0][index][2]
        while child >= 0:
            hole = rings[child]
            if hole is not None and abs(_area(hole)) > min_hole:
                holes.append(hole)
            child = hierarchy[0][child][0]
        # contours go through the middle of the outermost pixels
        polygon = make_valid(Polygon(ring)).buffer(0.5 / pixels_per_mm, join_style="mitre", mitre_limit=2)
        for hole in holes:
            polygon = polygon.difference(make_valid(Polygon(hole)).buffer(-0.5 / pixels_per_mm, join_style="mitre", mitre_limit=2))
        result += polygons_of(polygon, 1e-3)
    return result


def _area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


def _ring(points: np.ndarray, pixels_per_mm: float, smooth: float, corner_angle: float) -> 'np.ndarray | None':
    if len(points) < 4:
        return None
    points = (points - 0.5) / pixels_per_mm
    return smooth_ring(points, smooth, corner_angle)


def resample(points: np.ndarray, spacing: float, closed: bool) -> np.ndarray:
    """Points in equal distances along a line."""
    if closed:
        points = np.concatenate([points, points[:1]])
    lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    if lengths[-1] <= 0:
        return points[:1]
    count = max(int(np.ceil(lengths[-1] / spacing)), 3 if closed else 1)
    positions = np.linspace(0, lengths[-1], count + 1)
    if closed:
        positions = positions[:-1]
    return np.stack([np.interp(positions, lengths, points[:, axis]) for axis in range(2)], axis=1)


def gaussian(points: np.ndarray, sigma: float, closed: bool) -> np.ndarray:
    """Even out a line.  sigma is a number of points.  The ends of open lines stay where they are."""
    if sigma < 0.3 or len(points) < 3:
        return points
    radius = max(1, int(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    if closed:
        repeat = int(np.ceil(radius / len(points)))
        padded = np.concatenate([points] * (2 * repeat + 1))
        start = repeat * len(points)
        padded = padded[start - radius:start + len(points) + radius]
    else:
        # mirrored at the ends, so the line neither shrinks nor bends there
        index = np.arange(1, radius + 1)
        before = 2 * points[0] - points[np.minimum(index, len(points) - 1)][::-1]
        after = 2 * points[-1] - points[np.maximum(len(points) - 1 - index, 0)]
        padded = np.concatenate([before, points, after])
    return np.stack([np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(points.shape[1])], axis=1)


def turning(points: np.ndarray, near: int, far: int, closed: bool) -> np.ndarray:
    """How much the direction changes at each point (degrees), measured between the parts near...far points before and after."""
    count = len(points)
    index = np.arange(count)

    def at(offset: int) -> np.ndarray:
        position = index + offset
        return points[position % count] if closed else points[np.clip(position, 0, count - 1)]
    before, after = at(-near) - at(-far), at(far) - at(near)
    angle = np.degrees(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(axis=1)))
    if not closed:
        angle[:far] = angle[count - far:] = 0
    return np.abs(angle)


def corners(points: np.ndarray, spacing: float, reach: float, min_angle: float, closed: bool, near: float = 0.0) -> List[int]:
    """Indices of sharp corners.  Points have the given spacing, directions are measured over the length reach."""
    far = max(2, round(reach / spacing))
    if len(points) < 2 * far + 2:
        return []
    sharpness = turning(points, round(near / spacing), far, closed)
    result: List[int] = []
    order = np.argsort(-sharpness)
    for index in order:
        if sharpness[index] < min_angle:
            break
        distances = [min(abs(index - other), len(points) - abs(index - other)) if closed else abs(index - other) for other in result]
        if all(distance > far for distance in distances):
            result.append(int(index))
    return sorted(result)


def smooth_ring(points: np.ndarray, smooth: float, corner_angle: float) -> 'np.ndarray | None':
    spacing = 0.1
    points = resample(points, spacing, True)
    if len(points) < 6:
        return None
    # the staircase of the pixels hides the corners
    even = gaussian(points, 0.12 / spacing, True)
    found = corners(even, spacing, 0.8, corner_angle, True)
    if not found:
        return simplify(gaussian(points, smooth / spacing, True), True)
    pieces = []
    for start, end in zip(found, found[1:] + [found[0] + len(points)]):
        piece = points[np.arange(start, end + 1) % len(points)].copy()
        piece[0], piece[-1] = _sharpen(even, start), _sharpen(even, end)
        pieces.append(simplify(gaussian(piece, smooth / spacing, False), False)[:-1])
    ring = np.concatenate(pieces)
    return ring if len(ring) >= 3 else None


def _sharpen(points: np.ndarray, index: int) -> np.ndarray:
    """Where the corner was before it was blurred: the lines from both sides meet there."""
    count = len(points)
    p1, p2, p3, p4 = (points[(index + offset) % count] for offset in (-8, -3, 3, 8))
    direction1, direction2 = p2 - p1, p4 - p3
    cross = direction1[0] * direction2[1] - direction1[1] * direction2[0]
    corner = points[index % count]
    if abs(cross) < 1e-6:
        return corner
    position = ((p3[0] - p1[0]) * direction2[1] - (p3[1] - p1[1]) * direction2[0]) / cross
    meeting = p1 + position * direction1
    offset = meeting - corner
    distance = float(np.hypot(*offset))
    return corner + offset * min(1.0, 0.3 / max(distance, 1e-9))


def simplify(points: np.ndarray, closed: bool, tolerance: float = TOLERANCE) -> np.ndarray:
    if len(points) < 4:
        return points
    line = (points * 1000).astype(np.int32).reshape(-1, 1, 2)
    return cv2.approxPolyDP(line, tolerance * 1000, closed)[:, 0].astype(np.float64) / 1000


def path_data(lines: Iterable[Tuple[Sequence, bool]]) -> str:
    """SVG path data for lines: [(points, closed)]"""
    result = []
    for points, closed in lines:
        coordinates = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
        result.append(f"M {coordinates}" + (" Z" if closed else ""))
    return " ".join(result)


def polygon_path(polygon: BaseGeometry) -> str:
    lines: List[Tuple[Sequence, bool]] = []
    for part in polygons_of(polygon):
        lines.append((list(part.exterior.coords)[:-1], True))
        lines += [(list(hole.coords)[:-1], True) for hole in part.interiors]
    return path_data(lines)


def rasterize(geometry: BaseGeometry, shape: Tuple[int, int], pixels_per_mm: float) -> np.ndarray:
    """The pixels which are covered by a geometry (mm)."""
    mask = np.zeros(shape, dtype=np.uint8)
    shift = 4
    for polygon in polygons_of(geometry):
        rings = [np.array(ring.coords) for ring in [polygon.exterior, *polygon.interiors]]
        fixed = [np.round((ring * pixels_per_mm - 0.5) * 2 ** shift).astype(np.int32) for ring in rings]
        part = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(part, fixed, 1, cv2.LINE_8, shift)
        mask |= part
    return mask > 0


def as_polygons(polygons: List[Polygon]) -> BaseGeometry:
    return MultiPolygon(polygons) if len(polygons) != 1 else polygons[0]

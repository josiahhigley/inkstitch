# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""From colored pixels to areas with smooth outlines.

Two neighbors share one and the same border line, so there are no gaps between them and no overlaps.
"""

from collections import defaultdict
from typing import Dict, List, Tuple

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from .strokes import fit_ellipse, fit_line, positions, smooth

Corner = Tuple[int, int]


def areas(labels: np.ndarray, scale: float, size: Tuple[float, float], smoothing: float = 0.35, tolerance: float = 0.03,
          sharp: float = 50.0, snap: float = 0.08) -> List[Tuple[int, Polygon]]:
    """All connected areas (label, polygon in mm relative to the center of the picture), without label 0.

    scale: pixels per mm, smoothing: size of details in mm which are removed from outlines, sharp: larger angles stay corners,
    snap: what is closer to a straight line or an ellipse becomes one
    """
    lines = []
    for chain in _border_chains(labels):
        points = chain / scale - np.array(size) / 2
        points = _smooth_line(points, smoothing, sharp, snap)
        line = LineString(points).simplify(tolerance)
        if line.length > 0:
            lines.append(line)
    if not lines:
        return []
    faces = shapely.polygonize(list(shapely.get_parts(shapely.unary_union(lines))))
    result: List[Tuple[int, Polygon]] = []
    height, width = labels.shape
    for face in faces.geoms:
        if face.area < 0.02:
            continue
        point = face.representative_point()
        column = int(np.clip((point.x + size[0] / 2) * scale, 0, width - 1))
        row = int(np.clip((point.y + size[1] / 2) * scale, 0, height - 1))
        label = int(labels[row, column])
        if label:
            result.append((label, face))
    return result


def merged(faces: List[Tuple[int, Polygon]]) -> Dict[int, BaseGeometry]:
    """One geometry for each label."""
    groups: Dict[int, List[Polygon]] = defaultdict(list)
    for label, polygon in faces:
        groups[label].append(polygon)
    return {label: shapely.unary_union(polygons) for label, polygons in groups.items()}


def _border_chains(labels: np.ndarray) -> List[np.ndarray]:
    """The lines between pixels of different labels, from one place where three areas meet to the next one."""
    padded = np.zeros((labels.shape[0] + 2, labels.shape[1] + 2), dtype=np.int32)
    padded[1:-1, 1:-1] = labels
    ways: Dict[Corner, List[Corner]] = defaultdict(list)
    # corner (x, y) is above and left of pixel (x, y) of the picture
    rows, columns = np.nonzero(padded[:, :-1] != padded[:, 1:])
    for y, x in zip((rows - 1).tolist(), columns.tolist()):
        ways[x, y].append((x, y + 1))
        ways[x, y + 1].append((x, y))
    rows, columns = np.nonzero(padded[:-1] != padded[1:])
    for y, x in zip(rows.tolist(), (columns - 1).tolist()):
        ways[x, y].append((x + 1, y))
        ways[x + 1, y].append((x, y))

    # a corner is a node if more than two different areas meet there
    chains = []
    nodes = [corner for corner, found in ways.items() if len(found) > 2]
    is_node = set(nodes)
    used = set()

    def follow(start: Corner, second: Corner) -> List[Corner]:
        path = [start, second]
        used.add((start, second))
        used.add((second, start))
        while path[-1] not in is_node and path[-1] != start:
            first, other = ways[path[-1]]
            following = other if first == path[-2] else first
            used.add((path[-1], following))
            used.add((following, path[-1]))
            path.append(following)
        return path

    for node in nodes:
        for other in ways[node]:
            if (node, other) not in used:
                chains.append(follow(node, other))
    for corner, found in ways.items():
        if corner not in is_node and (corner, found[0]) not in used:
            chains.append(follow(corner, found[0]))
    return [np.array(chain, dtype=float) for chain in chains]


def _smooth_line(points: np.ndarray, smoothing: float, sharp: float, snap: float) -> np.ndarray:
    """Remove the stairs of pixels but keep real corners."""
    if len(points) < 4:
        return points
    closed = bool((points[0] == points[-1]).all())
    # the middle of each pixel edge lies closer to the real line
    middle = (points[:-1] + points[1:]) / 2
    points = np.concatenate([middle, middle[:1]]) if closed else np.concatenate([points[:1], middle, points[-1:]])
    at = positions(points)
    step = max(smoothing / 3, at[-1] / 4000)
    count = max(4, int(round(at[-1] / step)) + 1)
    even = np.linspace(0, at[-1], count)
    points = np.stack([np.interp(even, at, points[:, 0]), np.interp(even, at, points[:, 1])], axis=-1)
    step = at[-1] / (count - 1)
    corners = _corners(points, step, smoothing, sharp, closed)
    if closed and not corners:
        ellipse = fit_ellipse(points, snap)
        if ellipse is not None:
            return ellipse
    if closed and corners:
        points = np.concatenate([points[corners[0]:], points[1:corners[0] + 1]])
        corners = [corner - corners[0] for corner in corners[1:]]
        closed = False
    parts = []
    for start, end in zip([0, *corners], [*corners, len(points) - 1]):
        part = points[start:end + 1]
        # the ends are shared with other lines and have to stay
        inner = part[len(part) // 12:len(part) - len(part) // 12]
        if not closed and len(part) > 6 and fit_line(inner, snap) is not None \
                and LineString(part[[0, -1]]).hausdorff_distance(LineString(part)) < 2 * snap:
            parts.append(part[[0, -1]])
        else:
            parts.append(smooth(part, min(smoothing / step, len(part) / 4), closed))
    result = np.concatenate([parts[0]] + [part[1:] for part in parts[1:]])
    return result


def _corners(points: np.ndarray, step: float, smoothing: float, sharp: float, closed: bool) -> List[int]:
    reach = max(2, int(round(3.0 * smoothing / step)))
    count = len(points) - 1 if closed else len(points)
    if count < 2 * reach + 2:
        return []
    # slightly smooth, or each stair would be a corner
    soft = smooth(points, 0.5 * smoothing / step, closed)
    index = np.arange(count)
    if closed:
        before, after = soft[(index - reach) % count], soft[(index + reach) % count]
        valid = np.ones(count, dtype=bool)
    else:
        before, after = soft[np.maximum(index - reach, 0)], soft[np.minimum(index + reach, count - 1)]
        valid = (index >= reach // 2) & (index < count - reach // 2)
    incoming, outgoing = soft[:count] - before, after - soft[:count]
    length = np.hypot(*incoming.T) * np.hypot(*outgoing.T)
    angles = np.degrees(np.arccos(np.clip(np.sum(incoming * outgoing, axis=1) / np.maximum(length, 1e-9), -1, 1)))
    angles[~valid | (length < 1e-9)] = 0
    found = []
    while angles.max() > sharp:
        corner = int(angles.argmax())
        found.append(corner)
        around = np.arange(corner - reach, corner + reach + 1)
        angles[around % count if closed else around[(around >= 0) & (around < count)]] = 0
    return sorted(found)


def pixels_of(geometry: BaseGeometry, shape: Tuple[int, int], scale: float, size: Tuple[float, float]) -> np.ndarray:
    """Draw a geometry (mm) into a mask."""
    mask = np.zeros(shape, dtype=np.uint8)
    for polygon in getattr(geometry, "geoms", [geometry]):
        if isinstance(polygon, Polygon) and not polygon.is_empty:
            rings = [(np.array(ring.coords)[:, :2] + np.array(size) / 2) * scale - 0.5 for ring in (polygon.exterior, *polygon.interiors)]
            cv2.fillPoly(mask, [np.round(ring * 16).astype(np.int32) for ring in rings], 1, cv2.LINE_8, 4)
    return mask > 0

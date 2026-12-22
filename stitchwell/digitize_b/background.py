# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Find out what is background and what belongs to the subject."""

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .labels import NOTHING, disk
from .medial import medial_axis, prune
from .trace import trace


def border_label(labels: np.ndarray) -> Tuple[int, float]:
    """The most common label at the edge of the picture and its share."""
    edge = np.concatenate([labels[:2].ravel(), labels[-2:].ravel(), labels[:, :2].ravel(), labels[:, -2:].ravel()])
    values, counts = np.unique(edge, return_counts=True)
    best = int(np.argmax(counts))
    return int(values[best]), float(counts[best] / len(edge))


def remove_plain_background(labels: np.ndarray, mode: str) -> Tuple[np.ndarray, bool]:
    """Everything with the color of the background which is connected to the edge goes away.

    The same color inside of the subject stays: eyes, teeth, a white belly.  It also stays if the outline around it has a few
    gaps.  In letters and drawings with a single color what is inside is background too.
    """
    background, share = border_label(labels)
    if mode == "keep" or background == NOTHING or share < (0.35 if mode == "remove" else 0.6):
        return labels, False
    result = labels.copy()
    own = labels == background
    _count, parts, _stats, _centers = cv2.connectedComponentsWithStats(own.astype(np.uint8), connectivity=4)
    outside = np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))
    outside = outside[outside > 0]
    is_outside = np.isin(parts, outside)
    figure = ~own
    if not figure.any():
        return labels, False
    colorful = _colorful_groups(labels, figure)
    if colorful.any():
        inside = _behind_gaps(figure, is_outside)
        is_outside &= ~inside
    result[is_outside] = NOTHING

    # islands of the background color
    kernel = np.ones((3, 3), np.uint8)
    for part in range(1, parts.max() + 1):
        if part in outside:
            continue
        left, top, width, height = _stats[part, :4]
        window = slice(max(top - 1, 0), top + height + 1), slice(max(left - 1, 0), left + width + 1)
        island = parts[window] == part
        ring = (cv2.dilate(island.astype(np.uint8), kernel) > 0) & ~island
        if not colorful[window][ring].any():
            result[window][island] = NOTHING
    return result, True


def _colorful_groups(labels: np.ndarray, figure: np.ndarray) -> np.ndarray:
    """Connected things which have more than one color."""
    count, groups, stats, _centers = cv2.connectedComponentsWithStats(figure.astype(np.uint8), connectivity=8)
    colors = np.zeros(count, dtype=int)
    for label in np.unique(labels[figure]):
        sizes = np.bincount(groups[(labels == label) & figure], minlength=count)
        colors += sizes > 0.02 * np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    colors[0] = 0
    return (colors > 1)[groups]


def _behind_gaps(figure: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """Parts of the background which someone who draws would call inside: outlines with loose ends nearly close around them."""
    height, width = figure.shape
    rows, columns = np.flatnonzero(figure.any(axis=1)), np.flatnonzero(figure.any(axis=0))
    size = max(rows[-1] - rows[0], columns[-1] - columns[0]) + 1
    # lengths are measured in percent of the size of the subject
    scale = min(1.0, 400 / size)
    percent = size * scale / 100
    small = cv2.resize(figure.astype(np.uint8), (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    small = _without_dots(cv2.copyMakeBorder(small, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0), 12 * percent)
    walls = small.copy()
    accepted = np.zeros_like(small)
    for start, end in _possible_links(small, _loose_ends(small, percent), percent):
        cv2.line(walls, (round(start[0]), round(start[1])), (round(end[0]), round(end[1])), 1, 2)
        found = _enclosed(walls, small | accepted, percent)
        accepted |= found
        walls |= found
    if not accepted.any():
        return np.zeros_like(figure)
    # also what is hidden by the line which closed the gap
    accepted = cv2.morphologyEx(accepted, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))[2:-2, 2:-2]
    full = cv2.resize(accepted.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR) > 0.5
    # up to the outline, without a thin gap from the smaller size
    close = cv2.dilate(full.astype(np.uint8), disk(1.5 / scale + 1)) > 0
    near_figure = cv2.dilate(figure.astype(np.uint8), disk(2 / scale + 1)) > 0
    return (full | (close & near_figure)) & outside


def _without_dots(figure: np.ndarray, size: float) -> np.ndarray:
    count, parts, stats, _centers = cv2.connectedComponentsWithStats(figure, connectivity=8)
    large = stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(axis=1) > size
    large[0] = False
    return large[parts].astype(np.uint8)


def _loose_ends(figure: np.ndarray, percent: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The ends of lines and the directions in which they would go on."""
    ends = []
    for polygon in trace(figure, 1.0, 1.0, min_hole=4):
        if polygon.area < percent ** 2:
            continue
        axis = medial_axis(polygon, max(0.8, 0.25 * percent))
        prune(axis)
        for vertex, others in axis.neighbours.items():
            if len(others) != 1:
                continue
            path = [vertex]
            length = 0.0
            while length < 6 * percent and len(axis.neighbours[path[-1]]) <= 2:
                onward = [other for other in axis.neighbours[path[-1]] if other not in path[-2:]]
                if not onward:
                    break
                length += float(np.hypot(*(axis.points[onward[0]] - axis.points[path[-1]])))
                path.append(onward[0])
            radius = axis.radius[path]
            # a line and not the tip of an area
            if length > 3 * percent and radius.max() < 2.8 * percent and radius.max() < 1.7 * np.median(radius):
                direction = axis.points[path[0]] - axis.points[path[-1]]
                ends.append((axis.points[vertex], direction / max(float(np.hypot(*direction)), 1e-9)))
    return ends


def _possible_links(figure: np.ndarray, ends: List[Tuple[np.ndarray, np.ndarray]], percent: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    links: List[Tuple[float, np.ndarray, np.ndarray]] = []
    parts = cv2.connectedComponents(figure, connectivity=8)[1]
    points = [np.argwhere(parts == part)[::3, ::-1].astype(float) for part in range(1, parts.max() + 1)]
    for index, (end, direction) in enumerate(ends):
        own = parts[round(end[1]), round(end[0])]
        for other, _direction in ends[:index]:
            length = float(np.hypot(*(other - end)))
            if length < 38 * percent:
                links.append((length, end, other))
        for part, candidates in enumerate(points, 1):
            if part != own and len(candidates):
                distances = np.hypot(*(candidates - end).T)
                closest = int(np.argmin(distances))
                if distances[closest] < 36 * percent:
                    links.append((float(distances[closest]), end, candidates[closest]))
        ahead = _look_ahead(figure, end, direction, 25 * percent)
        if ahead is not None:
            links.append((float(np.hypot(*(ahead - end))), end, ahead))
    links.sort(key=lambda link: link[0])
    return [(start, end) for _length, start, end in links[:60]]


def _look_ahead(figure: np.ndarray, start: np.ndarray, direction: np.ndarray, reach: float) -> Optional[np.ndarray]:
    """The closest thing in the direction in which the line would go on."""
    best = None
    for degrees in range(-75, 76, 5):
        turn = np.radians(degrees)
        heading = np.array([direction[0] * np.cos(turn) - direction[1] * np.sin(turn), direction[0] * np.sin(turn) + direction[1] * np.cos(turn)])
        steps = np.arange(0, best[0] if best is not None else reach, 0.7)
        places = np.round(start + heading * steps[:, None]).astype(int)
        inside = ((places >= 0) & (places < np.array(figure.shape)[::-1])).all(axis=1)
        places = places[inside]
        values = figure[places[:, 1], places[:, 0]] > 0
        free = np.flatnonzero(~values)
        if len(free):
            hits = np.flatnonzero(values[free[0]:])
            if len(hits):
                position = free[0] + hits[0]
                best = float(steps[position]), places[position].astype(float)
    return None if best is None else best[1]


def _enclosed(walls: np.ndarray, figure: np.ndarray, percent: float) -> np.ndarray:
    """Parts which are closed now, mostly by the drawing and only for a small share by the links."""
    count, parts, stats, _centers = cv2.connectedComponentsWithStats((walls == 0).astype(np.uint8), connectivity=4)
    before = cv2.connectedComponents((figure == 0).astype(np.uint8), connectivity=4)[1]
    found = np.zeros_like(figure)
    for part in range(1, count):
        if part == parts[0, 0] or stats[part, cv2.CC_STAT_AREA] < 25 * percent ** 2:
            continue
        own = (parts == part).astype(np.uint8)
        if before[own > 0][0] != before[0, 0]:
            continue
        thickness = 2 * cv2.distanceTransform(own, cv2.DIST_L2, 3).max()
        if thickness < 6 * percent:
            continue
        ring = (cv2.dilate(own, np.ones((5, 5), np.uint8)) > 0) & (own == 0)
        if (ring & (figure == 0)).sum() < 0.24 * ring.sum():
            found |= own
    return found

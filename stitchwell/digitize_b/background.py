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
        inside = _behind_gaps(figure, is_outside, colorful)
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


def _behind_gaps(figure: np.ndarray, outside: np.ndarray, colorful: np.ndarray) -> np.ndarray:
    """Parts of the background which someone who draws would call inside: outlines with loose ends nearly close around them."""
    height, width = figure.shape
    rows, columns = np.flatnonzero(figure.any(axis=1)), np.flatnonzero(figure.any(axis=0))
    size = max(rows[-1] - rows[0], columns[-1] - columns[0]) + 1
    # lengths are measured in percent of the size of the subject
    scale = min(1.0, 400 / size)
    small = cv2.resize(figure.astype(np.uint8), (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA) > 0
    small = cv2.copyMakeBorder(small.astype(np.uint8), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    percent = size * scale / 100
    ends = _loose_ends(small, percent)
    walls = small.copy()
    links: List[Tuple[np.ndarray, np.ndarray]] = []
    accepted = np.zeros_like(small)
    for start, end in _possible_links(small, ends, percent):
        cv2.line(walls, tuple(int(v) for v in start), tuple(int(v) for v in end), 1, 2)
        links.append((start, end))
        found = _enclosed(walls, small, links, percent)
        if found is not None:
            accepted |= found
            walls |= found
    if not accepted.any():
        return np.zeros_like(figure)
    # also what is hidden by the line which closed the gap
    accepted = cv2.morphologyEx(accepted, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))[2:-2, 2:-2]
    full = cv2.resize(accepted.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR) > 0.5
    # up to the outline, without a thin gap from the smaller size
    close = cv2.dilate(full.astype(np.uint8), disk(1.5 / scale + 1)) > 0
    near_figure = cv2.dilate(figure.astype(np.uint8), disk(2 / scale + 1)) > 0
    return (full | (close & near_figure)) & outside


def _loose_ends(figure: np.ndarray, percent: float) -> List[np.ndarray]:
    ends = []
    for polygon in trace(figure, 1.0, 1.0, min_hole=4):
        if polygon.area < percent ** 2:
            continue
        axis = medial_axis(polygon, max(0.8, 0.25 * percent))
        prune(axis)
        for vertex, others in axis.neighbours.items():
            if len(others) == 1 and axis.radius[vertex] < 4 * percent:
                ends.append(axis.points[vertex])
    return ends


def _possible_links(figure: np.ndarray, ends: List[np.ndarray], percent: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    links = []
    _count, parts = cv2.connectedComponents(figure, connectivity=8)
    points = [np.argwhere(parts == part)[::3, ::-1] for part in range(1, parts.max() + 1)]
    for index, end in enumerate(ends):
        own = parts[int(np.clip(end[1], 0, parts.shape[0] - 1)), int(np.clip(end[0], 0, parts.shape[1] - 1))]
        for other in ends[:index]:
            length = float(np.hypot(*(other - end)))
            if length < 38 * percent:
                links.append((length, tuple(end), tuple(other)))
        for part, candidates in enumerate(points, 1):
            if part != own and len(candidates):
                distances = np.hypot(*(candidates - end).T)
                closest = int(np.argmin(distances))
                if distances[closest] < 22 * percent:
                    links.append((float(distances[closest]), tuple(end), tuple(candidates[closest].astype(float))))
    links.sort(key=lambda link: link[0])
    return [(np.array(start), np.array(end)) for _length, start, end in links[:60]]


def _enclosed(walls: np.ndarray, figure: np.ndarray, links: List[Tuple[np.ndarray, np.ndarray]], percent: float) -> Optional[np.ndarray]:
    """A part which is closed now, mostly by the drawing and only for a small share by the links."""
    count, parts, stats, _centers = cv2.connectedComponentsWithStats((walls == 0).astype(np.uint8), connectivity=4)
    drawing = np.ones_like(figure)
    count_before, before = cv2.connectedComponents((figure == 0).astype(np.uint8), connectivity=4)
    outside_before = before[0, 0]
    result = None
    for part in range(1, count):
        area = stats[part, cv2.CC_STAT_AREA]
        if part == parts[0, 0] or area < 25 * percent ** 2:
            continue
        own = (parts == part).astype(np.uint8)
        if before[own > 0][0] != outside_before:
            continue
        thickness = 2 * cv2.distanceTransform(own, cv2.DIST_L2, 3).max()
        if thickness < 7 * percent:
            continue
        ring = (cv2.dilate(own, np.ones((5, 5), np.uint8)) > 0) & (own == 0)
        gap = float((ring & (figure == 0)).sum() / max(ring.sum(), 1))
        if gap < 0.24:
            result = own if result is None else result | own
    del drawing, count_before
    return result

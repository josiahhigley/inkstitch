# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Lines which are not in the picture: only outlines like in a coloring book, and the satin border of a patch."""

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from ..artwork import ArtShape
from ..fabrics import Fabric
from .color import difference, to_lab
from .curves import resample, smooth_closed_line
from .masks import NOTHING, closed, components, distance_inside, distance_to, grow, parts_of
from .shapes import Maker

# How far a border reaches over the edge of the picture, on both sides of the edge (mm)
BORDER_OUTSIDE, BORDER_INSIDE = 2.2, 1.0
# How far a border around lines and letters is away from them (mm)
BESIDE = 2.4
# Parts which are further away from each other than this get their own border (mm)
FAR_APART = 12.0
# Lines which are lighter than this (Lab) are hard to see on most fabrics
PALE = 65.0


def add_edges(labels: np.ndarray, colors: np.ndarray, line_masks: Dict[int, np.ndarray], width_mm: float,
              ppm: float) -> Tuple[int, np.ndarray]:
    """Draw a line where areas without an outline end.  Returns the color of the lines (index) and its parts which stay solid, like eyes."""
    padded = np.pad(labels, 1, constant_values=NOTHING)
    edge = np.zeros(padded.shape, dtype=bool)
    for shift, axis in ((1, 0), (1, 1)):
        other = np.roll(padded, shift, axis)
        edge |= padded != other
    edge = edge[1:-1, 1:-1]
    main = _main_color(labels, colors, line_masks, edge, ppm)
    lines = _all_lines(line_masks, labels)
    if lines.any():
        # the thicker the outlines of the picture are, the bolder are the new ones
        width_mm = max(width_mm, min(1.5, 2 * float(np.median(_ridge(lines))) / ppm))
    solid = np.zeros(labels.shape, dtype=bool)
    for box, part, _area in parts_of((labels == main) & ~lines, margin=1):
        inside = distance_inside(part)
        # what is as narrow as the stroke of a letter has no room for two lines
        if inside.max() < 2.3 * ppm or (inside > width_mm * ppm / 2).sum() < 60 * ppm ** 2:
            solid[box] |= part
    # Edges next to a line are the edges of the line
    edge &= distance_to(lines | solid) > 0.9 * ppm
    result = np.zeros(labels.shape, dtype=bool)
    for box, part, _area in parts_of(edge, margin=round(2 * ppm)):
        rows, columns = np.nonzero(part)
        if np.hypot(np.ptp(rows), np.ptp(columns)) > 3 * ppm:
            result[box] |= grow(part, width_mm * ppm / 2)
    # they have to touch the lines which are there already
    gaps = closed(result | lines, 0.8 * ppm) & ~lines & grow(result, 1.2 * ppm)
    line_masks[main] = line_masks.get(main, np.zeros(labels.shape, dtype=bool)) | (result | gaps) & ~solid
    return main, solid


def _all_lines(line_masks: Dict[int, np.ndarray], labels: np.ndarray) -> np.ndarray:
    return np.logical_or.reduce([np.zeros(labels.shape, dtype=bool), *line_masks.values()])


def _main_color(labels: np.ndarray, colors: np.ndarray, line_masks: Dict[int, np.ndarray], edge: np.ndarray, ppm: float) -> int:
    """The color of the lines.  A few pale ones, like the shine on a cup, become areas if there is a color which can be seen better."""
    visible = 1.5 - colors[:, 0] / 100
    of_lines = np.array([line_masks[index].sum() if index in line_masks else 0 for index in range(len(colors))]) * visible
    main = int(np.argmax(of_lines)) if of_lines.any() else int(np.argmin(colors[:, 0]))
    areas = np.array([(labels == index).sum() for index in range(len(colors))], dtype=float)
    darker = (colors[:, 0] < min(PALE, colors[main][0] - 15)) & (areas > 0.05 * areas.sum())
    if colors[main][0] < PALE or not darker.any() or (distance_to(_all_lines(line_masks, labels))[edge] < 0.9 * ppm).mean() > 0.5:
        return main
    for index in [index for index in line_masks if colors[index][0] > PALE]:
        del line_masks[index]
    return int(np.argmax(areas * visible * darker))


def _ridge(mask: np.ndarray) -> np.ndarray:
    """Half the width of lines along their centers, in pixels."""
    distance = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)[1:-1, 1:-1]
    top = distance >= cv2.dilate(distance, np.ones((3, 3), dtype=np.uint8)) - 1e-3
    return distance[top & (distance > 1)] if (top & (distance > 1)).any() else np.array([1.0])


def border_of(shapes: Sequence[ArtShape], maker: Maker, fabric: Fabric) -> List[ArtShape]:
    """A satin border around everything, like the one of a patch."""
    ppm = maker.picture.pixels_per_mm
    margin = round((FAR_APART / 2 + BORDER_OUTSIDE + BESIDE + 2) * ppm)
    mask = np.pad(maker.covered(shapes), margin)
    if not mask.any():
        return []
    width = min(BORDER_OUTSIDE + BORDER_INSIDE, fabric.max_satin_width - 0.5)
    color = _border_color(shapes)
    # Small gaps are no reason for a curve
    whole = closed(mask, 1.25 * ppm)
    middle = BORDER_OUTSIDE - width / 2
    outlines = np.pad(maker.covered([shape for shape in shapes if shape.role != "fill" and _looks_like(shape.color, color)]), margin)
    if components(whole)[0] > 2 or _share_at_edge(outlines, whole, ppm) > 0.3:
        # Letters, other single parts and outlines: one border for all of them if they are close enough, and it doesn't touch them
        whole = closed(mask, FAR_APART / 2 * ppm)
        middle = BESIDE + width / 2
    away = cv2.GaussianBlur(np.where(whole, -distance_inside(whole), distance_to(whole)).astype(np.float32), (0, 0), 0.8 * ppm)
    contours, _hierarchy = cv2.findContours((away < middle * ppm).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    borders = []
    for contour in contours:
        ring = contour[:, 0].astype(float) - margin
        if len(ring) < 15 * ppm:
            continue
        step = 0.25 * ppm
        ring = smooth_closed_line(resample(np.vstack([ring, ring[:1]]), step)[0][:-1], 0.8 / 0.25)
        # the end covers the start
        overlap = int(1.5 / 0.25)
        line = np.vstack([ring, ring[:overlap]])
        borders.append(maker.satin(color, line, np.full(len(line), width * ppm)))
    return [border for border in borders if border is not None]


def _share_at_edge(outlines: np.ndarray, whole: np.ndarray, ppm: float) -> float:
    """How much of the edge is made of outlines.  A border on top of them would swallow them."""
    outside = cv2.floodFill(np.pad(whole, 1).astype(np.uint8), None, (0, 0), 2)[1][1:-1, 1:-1] == 2
    edge = whole & (distance_to(outside) <= 0.6 * ppm)
    return float(outlines[edge].mean()) if edge.any() else 0.0


def _looks_like(color: str, other: str) -> bool:
    return float(difference(_lab(color), _lab(other))) < 25


def _lab(color: str) -> np.ndarray:
    return to_lab(np.array([[int(color[start:start + 2], 16) for start in (1, 3, 5)]]))[0]


def _border_color(shapes: Sequence[ArtShape]) -> str:
    """The color of the outlines, or the darkest one."""
    areas: Dict[str, float] = {}
    for shape in shapes:
        areas[shape.color] = areas.get(shape.color, 0.0) + shape.geometry.area
    colors = [color for color, area in areas.items() if area > 0.02 * sum(areas.values())]
    return min(colors, key=lambda color: float(_lab(color)[0]))

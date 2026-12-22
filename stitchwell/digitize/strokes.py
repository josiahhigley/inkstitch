# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Lines like the ones of a pen: they follow the edges of a photo, get wider and narrower, and end in a point."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from .areas import slice_into_rails
from .chains import Line
from .curves import lengths, polygons_of, resample, smooth_open_line, smooth_values
from .masks import distance_inside, parts_of
from .shapes import Maker, make_rails

STEP_MM = 0.15
# satin gets narrower than usual where a line ends (mm)
TIP_WIDTH = 0.5


@dataclass
class Stroke:
    # x, y in pixels of the picture
    points: np.ndarray
    widths: np.ndarray


@dataclass
class _Tracer:
    """Walks through dark stripes, along the flow and in their middle."""
    # half of the width at every pixel
    depth: np.ndarray
    # direction of the edges on a smaller copy of the picture, and its scale
    flow: np.ndarray
    scale: float
    step: float
    done: np.ndarray

    def direction(self, x: float, y: float) -> np.ndarray:
        height, width = self.flow.shape[:2]
        return self.flow[min(int(y * self.scale), height - 1), min(int(x * self.scale), width - 1)]

    def depth_at(self, x: float, y: float) -> float:
        height, width = self.depth.shape
        column, row = int(x + 0.5), int(y + 0.5)
        return float(self.depth[row, column]) if 0 <= row < height and 0 <= column < width else 0.0

    def centered(self, x: float, y: float, dx: float, dy: float) -> Tuple[float, float]:
        """A little closer to the middle of the stripe."""
        reach = max(1.0, 0.6 * self.depth_at(x, y))
        best, best_depth = 0.0, self.depth_at(x, y)
        for offset in (-reach, -reach / 2, reach / 2, reach):
            depth = self.depth_at(x - dy * offset, y + dx * offset) - 0.05 * abs(offset)
            if depth > best_depth:
                best, best_depth = offset, depth
        return x - 0.4 * dy * best, y + 0.4 * dx * best

    def walk(self, x: float, y: float, side: float, trail: Dict[Tuple[int, int], int]) -> List[Tuple[float, float]]:
        """trail: where this line has been already, and after how many steps."""
        points: List[Tuple[float, float]] = []
        dx, dy = self.direction(x, y) * side
        extra = 0
        while len(points) < 1500:
            x, y = self.centered(x + dx * self.step, y + dy * self.step, dx, dy)
            if self.depth_at(x, y) < 0.7:
                break
            if self.done[int(y + 0.5), int(x + 0.5)]:
                # it ends below the line which it meets
                extra += 1
                if extra > 4:
                    break
            cell = int(x / 2), int(y / 2)
            if len(points) - trail.setdefault(cell, len(points)) > 25:
                # it has gone in a circle
                break
            points.append((x, y))
            next_dx, next_dy = self.direction(x, y)
            cosine = next_dx * dx + next_dy * dy
            if cosine < 0:
                next_dx, next_dy, cosine = -next_dx, -next_dy, -cosine
            if cosine < 0.35:
                break
            # lines have some momentum
            dx, dy = 0.5 * dx + 0.5 * next_dx, 0.5 * dy + 0.5 * next_dy
            size = float(np.hypot(dx, dy))
            dx, dy = dx / size, dy / size
        return points


def trace(mask: np.ndarray, flow: np.ndarray, ppm: float, shortest: float = 1.2) -> List[Stroke]:
    """The lines of a mask.  flow: direction of the edges, may be smaller than the mask.  shortest: mm"""
    depth = distance_inside(mask)
    ridge = (depth >= cv2.dilate(depth, np.ones((3, 3), dtype=np.uint8)) - 1e-3) & (depth > 1)
    tracer = _Tracer(depth, flow, flow.shape[1] / mask.shape[1], STEP_MM * ppm, np.zeros(mask.shape, dtype=np.uint8))
    rows, columns = np.nonzero(ridge)
    order = np.argsort(-depth[rows, columns], kind="stable")
    result = []
    for row, column in zip(rows[order], columns[order]):
        if tracer.done[row, column]:
            continue
        start = (float(column), float(row))
        trail: Dict[Tuple[int, int], int] = {}
        before = tracer.walk(*start, -1, trail)[::-1]
        line = np.array(before + [start] + tracer.walk(*start, 1, trail))
        widths = 2 * np.array([tracer.depth_at(x, y) for x, y in line])
        for (x, y), width in zip(line[::2], widths[::2]):
            cv2.circle(tracer.done, (int(x + 0.5), int(y + 0.5)), int(0.55 * width + 1.5), 1, -1)
        if len(line) > 3 and lengths(line)[-1] > max(shortest * ppm, 0.9 * float(widths.max())):
            sigma = 0.35 / STEP_MM
            result.append(Stroke(smooth_open_line(line, sigma), smooth_values(widths, 2 * sigma)))
    return result


def to_line(stroke: Stroke, maker: Maker, bold: float) -> Optional[Line]:
    """Stitches from side to side for bold lines, a triple or single line of stitches for thin ones.

    bold: from which width on, in smallest widths of satin
    """
    ppm = maker.picture.pixels_per_mm
    narrowest = maker.fabric.min_satin_width
    points, widths = resample(stroke.points, STEP_MM * ppm, (stroke.widths / ppm,))
    middle = float(np.percentile(widths, 60))
    center = maker.to_mm(points)
    if middle < bold * narrowest or len(points) < 6:
        return Line(center, bold=middle > 0.42)
    along = np.arange(len(points)) * STEP_MM
    # the ends are pointed, but not longer than a third of the line
    tip = min(1.6, along[-1] / 3)
    share = np.clip(np.minimum(along, along[-1] - along) / max(tip, 1e-6), 0, 1)
    # the pull of the fabric makes stripes narrower
    full = np.clip(widths, 0.75 * narrowest, maker.fabric.max_satin_width - 0.5) + maker.fabric.pull_compensation
    rails = make_rails(center, TIP_WIDTH + (full - TIP_WIDTH) * share ** 0.7, np.zeros(len(points)))
    return Line(center, rails=rails) if rails else None


def dots(mask: np.ndarray, maker: Maker) -> List[Line]:
    """Eyes and other small spots, with stitches from side to side."""
    ppm = maker.picture.pixels_per_mm
    result = []
    for box, part, _area in parts_of(mask, margin=round(ppm)):
        for polygon in polygons_of(part, ppm, 0.25, 0.3 * ppm ** 2):
            result.append(spot(np.array(polygon.exterior.coords) + (box[1].start, box[0].start), maker))
    return [line for line in result if line is not None]


def spot(outline: np.ndarray, maker: Maker) -> Optional[Line]:
    """One filled spot.  outline: pixels of the picture"""
    ppm = maker.picture.pixels_per_mm
    polygon = Polygon(outline).buffer(0)
    rails = slice_into_rails(polygon, maker.fabric.max_satin_width * ppm, 0.2 * ppm) or _rows(polygon, 0.2 * ppm)
    if rails is None:
        return None
    left, right = (maker.to_mm(rail) for rail in rails)
    across = (right - left) / np.maximum(np.hypot(*(right - left).T), 1e-6)[:, None] * maker.fabric.pull_compensation / 2
    return Line((left + right) / 2, rails=(left - across, right + across))


def _rows(polygon: BaseGeometry, step: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The left and the right end of horizontal rows."""
    left, top, right, bottom = polygon.bounds
    ends = []
    for y in np.linspace(top, bottom, max(4, round((bottom - top) / step)) + 1)[:-1] + 0.5 * step:
        row = polygon.intersection(LineString([(left - 1, y), (right + 1, y)]))
        pieces = [piece for piece in getattr(row, "geoms", [row]) if piece.length > 0]
        if pieces:
            widest = max(pieces, key=lambda piece: piece.length).bounds
            ends.append(((widest[0], y), (widest[2], y)))
    return (np.array([start for start, _end in ends]), np.array([end for _start, end in ends])) if len(ends) > 2 else None

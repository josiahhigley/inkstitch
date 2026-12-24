# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""From pixels to the shapes which the stitch engine understands."""

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely import make_valid
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..artwork import ArtShape, Artwork
from ..fabrics import Fabric
from .curves import lengths, resample, simplify_line, smooth_values
from .picture import Picture

THREAD_MM = 0.4
# a satin column needs this many rungs, or a single one, so that it is clear what is a rail and what is a rung
MIN_RUNGS = 3
# Shapes may become this much smaller or bigger without lines which are clearly too thin or too wide
NEARLY_RIGHT = 0.9, 1.12
NUMBERS = re.compile(r"(-?[\d.]+),(-?[\d.]+)")


@dataclass
class Maker:
    """Creates shapes in mm from pixels of a picture."""
    picture: Picture
    fabric: Fabric

    def to_mm(self, points: np.ndarray) -> np.ndarray:
        size = np.array([self.picture.width_mm, self.picture.height_mm])
        return (np.asarray(points, dtype=float) + 0.5) / self.picture.pixels_per_mm - size / 2

    def covered(self, shapes: Sequence[ArtShape]) -> np.ndarray:
        """The pixels which these shapes cover."""
        height, width = self.picture.size
        mask = np.zeros((height, width), dtype=np.uint8)
        middle = np.array([self.picture.width_mm, self.picture.height_mm]) / 2
        for shape in shapes:
            for part in getattr(shape.geometry, "geoms", [shape.geometry]):
                if part.geom_type == "Polygon" and not part.is_empty:
                    rings = [(np.array(ring.coords) + middle) * self.picture.pixels_per_mm - 0.5 for ring in (part.exterior, *part.interiors)]
                    piece = np.zeros(mask.shape, dtype=np.uint8)
                    cv2.fillPoly(piece, [ring.round().astype(np.int32) for ring in rings], 1)
                    mask |= piece
        return mask > 0

    def fill(self, color: str, polygon: Polygon, angle: float) -> Optional[ArtShape]:
        rings = [self.to_mm(np.array(ring.coords)) for ring in (polygon.exterior, *polygon.interiors)]
        area = Polygon(rings[0], rings[1:])
        if not area.is_valid or area.is_empty:
            return None
        return ArtShape(color, " ".join(path_data(ring[:-1], closed=True) for ring in rings), "fill", area, params={"angle": f"{angle % 180:.0f}"})

    def run(self, color: str, points: np.ndarray, repeats: int = 0, stitch_length: float = 2.2) -> Optional[ArtShape]:
        """repeats: how often every stitch goes back and forth to make the line bolder."""
        line = simplify_line(self.to_mm(points), 0.05)
        if len(line) < 2 or lengths(line)[-1] < 0.3:
            return None
        params = {"running_stitch_length_mm": f"{stitch_length:g}", "running_stitch_tolerance_mm": "0.08"}
        if repeats:
            params["bean_stitch_repeats"] = str(repeats)
        return ArtShape(color, path_data(line), "run", LineString(line).buffer(THREAD_MM / 2, quad_segs=2), THREAD_MM, params)

    def satin(self, color: str, points: np.ndarray, widths: np.ndarray, shifts: Optional[np.ndarray] = None,
              own_underlay: bool = True) -> Optional[ArtShape]:
        """A stripe along a line.

        shifts: how far the middle of the stripe is on the right of the line.  own_underlay: False if there is a line of stitches below already.
        """
        ppm = self.picture.pixels_per_mm
        shifts = np.zeros(len(points)) if shifts is None else shifts
        rails = make_rails(self.to_mm(points), np.asarray(widths, dtype=float) / ppm, np.asarray(shifts, dtype=float) / ppm)
        return self.satin_from_rails(color, *rails, own_underlay=own_underlay) if rails else None

    def satin_from_rails(self, color: str, left: np.ndarray, right: np.ndarray, own_underlay: bool = True) -> Optional[ArtShape]:
        """The rails (mm) have the same number of points, stitches go from one point to the other one with the same index."""
        rungs = _rungs(left, right)
        area = _area_between(left, right)
        if not rungs or area.is_empty:
            return None
        params = {"satin_column": "true"}
        if not own_underlay:
            params["center_walk_underlay"] = "false"
        data = " ".join(path_data(simplify_line(rail, 0.03)) for rail in (left, right))
        data += " " + " ".join(path_data(rung) for rung in rungs)
        return ArtShape(color, data, "satin", area, 0.3, params)


def path_data(points: np.ndarray, closed: bool = False) -> str:
    return "M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in points) + (" Z" if closed else "")


def make_rails(center: np.ndarray, widths: np.ndarray, shifts: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Both sides of a stripe (mm).  On the inner side of tight curves they stop instead of going back."""
    if lengths(center)[-1] < 0.4:
        return None
    step = 0.25
    center, widths, shifts = resample(center, step, (widths, shifts))
    count = len(center)
    half = widths / 2
    directions = np.gradient(center, axis=0)
    directions = smooth_values(directions, 0.35 * float(np.median(half)) / step)
    directions /= np.maximum(np.hypot(directions[:, 0], directions[:, 1]), 1e-9)[:, None]
    normals = np.stack([directions[:, 1], -directions[:, 0]], axis=1)
    angles = np.unwrap(np.arctan2(directions[:, 1], directions[:, 0]))
    bend = smooth_values(np.gradient(angles) / step, 2.0) if count > 4 else np.zeros(count)
    rails = []
    for side in (1, -1):
        # where the curve is tighter than the stripe is wide there is no room for the whole width
        room = np.where(bend * side < 0, 0.9 / np.maximum(np.abs(bend), 1e-6), np.inf)
        rails.append(_forward_only(center + side * normals * np.minimum(half + side * shifts, room)[:, None], directions))
    return rails[0], rails[1]


def _forward_only(rail: np.ndarray, directions: np.ndarray) -> np.ndarray:
    result = rail.copy()
    for index in range(1, len(rail)):
        if (result[index] - result[index - 1]) @ directions[index] < 0.01:
            result[index] = result[index - 1] + directions[index] * 0.01
    return result


def _rungs(left: np.ndarray, right: np.ndarray) -> List[np.ndarray]:
    count = len(left)
    if count < 3:
        return []
    middle = (left + right) / 2
    length = lengths(middle)[-1]
    wanted = max(1, round(length / 2.0))
    if wanted < 5:
        wanted = 1 if wanted < 3 else MIN_RUNGS + 2
    rails = LineString(left), LineString(right)
    rungs: List[np.ndarray] = []
    for index in np.unique(np.linspace(0, count - 1, wanted + 2).round().astype(int))[1:-1]:
        across = right[index] - left[index]
        width = float(np.hypot(*across))
        if width < 0.15:
            continue
        extra = across / width * max(0.06, 0.05 * width)
        rung = np.array([left[index] - extra, right[index] + extra])
        line = LineString(rung)
        if all(rail.intersection(line).geom_type == "Point" for rail in rails) and not any(line.intersects(LineString(other)) for other in rungs):
            rungs.append(rung)
    if len(rungs) == 2 or (1 < len(rungs) < MIN_RUNGS):
        rungs = rungs[:1]
    return rungs


def _area_between(left: np.ndarray, right: np.ndarray) -> BaseGeometry:
    area = Polygon(np.vstack([left, right[::-1]]))
    if area.is_valid:
        return area
    # a stripe which crosses itself, like a loop
    pieces = []
    for start in range(0, len(left) - 1, 6):
        end = min(start + 7, len(left))
        pieces.append(make_valid(Polygon(np.vstack([left[start:end], right[start:end][::-1]]))))
    return unary_union([piece.buffer(0.01) for piece in pieces])


def box_around(shapes: Sequence[ArtShape]) -> Tuple[float, float, float, float]:
    """Left, top, right and bottom in mm."""
    bounds = np.array([shape.geometry.bounds for shape in shapes])
    left, top = bounds[:, :2].min(axis=0).tolist()
    right, bottom = bounds[:, 2:].max(axis=0).tolist()
    return left, top, right, bottom


def place(result: Artwork, picture: Picture, width: float, nearly: Tuple[float, float] = NEARLY_RIGHT) -> None:
    """Moves the shapes to the middle and gives them exactly this width, if it is nearly right already.  Sets the real size."""
    if not result.shapes:
        return
    left, top, right, bottom = box_around(result.shapes)
    x1, y1, x2, y2 = picture.region
    result.part = [float(low + (value / size + 0.5) * (high - low)) for value, size, low, high in (
        (left, picture.width_mm, x1, x2), (top, picture.height_mm, y1, y2), (right, picture.width_mm, x1, x2), (bottom, picture.height_mm, y1, y2))]
    factor = width / max(right - left, 1e-6)
    factor = factor if nearly[0] < factor < nearly[1] else 1.0
    x, y = (left + right) / 2, (top + bottom) / 2
    for shape in result.shapes:
        shape.d = NUMBERS.sub(lambda pair: f"{(float(pair[1]) - x) * factor:.3f},{(float(pair[2]) - y) * factor:.3f}", shape.d)
        shape.geometry = affine_transform(shape.geometry, [factor, 0, 0, factor, -x * factor, -y * factor])
    result.width, result.height = (right - left) * factor, (bottom - top) * factor

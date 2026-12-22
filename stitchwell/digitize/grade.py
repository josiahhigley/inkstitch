# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""How much of a picture is still there once it is thread, and what to do if it isn't enough."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from ..artwork import ArtShape, Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import photo, subject
from .color import to_lab
from .masks import closed, parts_of
from .picture import Picture

# what an eye can see from an arm's length away
PIXELS_PER_MM = 4.0

NOTHING_LEFT = "There is nothing to stitch in this picture. Another picture with clear shapes will work better."
SMALL_PARTS = "Some small parts get lost in thread. Make the picture bigger, or crop it to the part you like best."
MORE_COLORS = "Some colors look quite different in thread. Allow more colors, or pick a thread for each color yourself."
TINY_PIECES = "This picture has very many tiny pieces. Fewer colors or a bigger size will look much cleaner."
STIFF = "This gets a lot of stitches and may feel stiff. Make it smaller, or try the style \"Outline\"."
STIFF_PHOTO = "Covering the whole photo takes a lot of stitches and gets stiff. The style \"Sketch\" is much lighter and often looks better."
USE_SKETCH = "A photo loses a lot when it is filled with thread. Try the style \"Sketch\", or use a simple drawing instead."
BUSY = "There is a lot going on in this photo for its size. Crop closer to what matters most, or make it bigger."
UNCLEAR = "This photo is too dark to show much. A brighter photo, taken in daylight, will look much better."
SMALL_FACE = "The face is only {:.0f} mm high, too small for eyes and a smile. Crop closer to the face, or make the picture bigger."
OUTLINE_IS_LITTLE = "Only a few clear lines were found in this photo. The style \"Sketch\" shows more of it."


@dataclass
class Measures:
    # 0...1: how well the lines and small features, and the light and dark areas are the ones of the picture
    details: float
    tones: float
    # difference of the colors, 10 is another shade
    colors: float
    # small areas and lines on 100 cm²
    pieces: float
    # everything which starts somewhere else, large or small, on 100 cm²
    starts: float
    # an estimate
    stitches: float
    # height of the biggest face in mm, 0: none
    face: float
    # 0...1: how much of the photo is full of small things
    busy: float
    # 0...100: the brightest places of the picture
    light: float


def measure(picture: Picture, result: Artwork, fabric: Fabric) -> Measures:
    seen, drawn, thread = _views(picture, result, fabric)
    # single lines stand for the area between them
    where = closed(thread, 3 * PIXELS_PER_MM)
    details, tones = (_alike(_band(seen[..., 0], where, *sizes), _band(drawn[..., 0], where, *sizes), where) for sizes in ((0.5, 2.0), (1.5, 9.0)))
    soft = [cv2.GaussianBlur(image, (0, 0), 1.0 * PIXELS_PER_MM) for image in (seen, drawn)]
    colors = float(np.linalg.norm((soft[0] - soft[1])[thread], axis=1).mean()) if thread.any() else 100.0
    per_area = 1e4 / (result.width * result.height)
    pieces = sum(_pieces_of(shape) for shape in result.shapes) * per_area
    starts = sum(max(1, _pieces_of(shape)) for shape in result.shapes) * per_area
    stitches = sum(_stitches_of(shape, fabric) for shape in result.shapes)
    texture = np.sqrt(cv2.GaussianBlur(_band(seen[..., 0], where, 0.3, 1.5) ** 2, (0, 0), 2 * PIXELS_PER_MM))
    # an outline leaves most of a face empty
    face = _height_of_face(seen, _hull(thread)) if picture.kind == "photo" else 0.0
    busy = float((texture[where] > 4).mean()) if where.any() else 0.0
    return Measures(details, tones, colors, pieces, starts, stitches, face, busy, float(np.percentile(seen[..., 0], 98)))


def _hull(mask: np.ndarray) -> np.ndarray:
    points = np.argwhere(mask)[:, ::-1].astype(np.int32)
    return cv2.fillConvexPoly(np.zeros(mask.shape, dtype=np.uint8), cv2.convexHull(points), 1) > 0 if len(points) else mask


def _stitches_of(shape: ArtShape, fabric: Fabric) -> float:
    if shape.params.get("stroke_method") == "manual_stitch":
        return shape.d.count("L")
    area = shape.geometry.area
    if shape.role == "fill":
        # rows are cut into stitches of 2.5 mm on average
        return area * (1 / fabric.fill_spacing + 1 / fabric.underlay_spacing) / 2.5
    if shape.role == "satin":
        return area * 1.1 / fabric.satin_spacing
    return area / 0.4 / 1.6


def _pieces_of(shape: ArtShape) -> int:
    """Small things, and lines which start somewhere else, so that the thread has to be cut."""
    if shape.params.get("stroke_method") == "manual_stitch":
        return shape.d.count("M")
    return int(shape.role != "run" and shape.geometry.area < 6)


def _views(picture: Picture, result: Artwork, fabric: Fabric) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lab colors of the picture and of the thread on the fabric, and where there is thread."""
    size = (round(picture.width_mm * PIXELS_PER_MM), round(picture.height_mm * PIXELS_PER_MM))
    seen = cv2.resize(picture.lab, size, interpolation=cv2.INTER_AREA)
    ground = [int(fabric.color[start:start + 2], 16) for start in (1, 3, 5)]
    drawn = np.full((size[1], size[0], 3), ground, dtype=np.uint8)
    thread = np.zeros((size[1], size[0]), dtype=np.uint8)
    middle = np.array(size) / 2 - 0.5
    for shape in result.shapes:
        color = [int(shape.color[start:start + 2], 16) for start in (1, 3, 5)]
        for part in getattr(shape.geometry, "geoms", [shape.geometry]):
            if part.geom_type == "Polygon" and not part.is_empty:
                rings = [((np.array(ring.coords) * PIXELS_PER_MM + middle) * 16).round().astype(np.int32)
                         for ring in (part.exterior, *part.interiors)]
                cv2.fillPoly(drawn, rings, color, cv2.LINE_AA, 4)
                cv2.fillPoly(thread, rings, 1, cv2.LINE_8, 4)
    return seen, to_lab(drawn), thread > 0


def _band(light: np.ndarray, where: np.ndarray, fine: float, coarse: float) -> np.ndarray:
    """What is darker or brighter than its surroundings.  The background which isn't stitched doesn't count."""
    weight = where.astype(np.float32)
    small, wide = (cv2.GaussianBlur(light * weight, (0, 0), size * PIXELS_PER_MM) / (cv2.GaussianBlur(weight, (0, 0), size * PIXELS_PER_MM) + 1e-3)
                   for size in (fine, coarse))
    return small - wide


def _alike(first: np.ndarray, second: np.ndarray, where: np.ndarray) -> float:
    """Correlation, 0...1."""
    if where.sum() < 50:
        return 0.0
    first, second = first[where] - first[where].mean(), second[where] - second[where].mean()
    return float(max(0.0, (first * second).mean() / max(first.std() * second.std(), 1e-6)))


def _height_of_face(lab: np.ndarray, where: np.ndarray) -> float:
    ppm = 0.75 * PIXELS_PER_MM
    small = cv2.resize(lab, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    # faces in photos which were taken indoors are often dark
    bright = float(np.percentile(np.asarray(small[..., 0], dtype=float), 98))
    small *= min(max(88 / max(bright, 1.0), 1.0), 2.2)
    stitched = cv2.resize(where.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    # eyes can divide a face, but without a gap it can be connected with a wall of the same color
    found = subject.faces(small, stitched, 0.004) + subject.faces(small, stitched, 0.004, 2 * ppm)
    if not any(_has_eyes(small[top:top + part.shape[0], left:left + part.shape[1], 0], part) for top, left, part in found):
        return 0.0
    return max(part.shape[0] / ppm for _top, _left, part in found)


def _has_eyes(light: np.ndarray, skin: np.ndarray) -> bool:
    """A hand and an ear have the color of skin too, but not two dark spots next to each other."""
    height, width = light.shape
    inside = _hull(skin)
    spots = cv2.GaussianBlur(light, (0, 0), 0.03 * height) - cv2.GaussianBlur(light, (0, 0), 0.12 * height) < -5
    middles = [((box[1].start + box[1].stop) / 2, (box[0].start + box[0].stop) / 2) for box, part, area in parts_of(spots)
               if area > 0.002 * light.size and inside[box][part].mean() > 0.6]
    return any(0.2 * width < abs(first[0] - second[0]) < 0.75 * width and abs(first[1] - second[1]) < 0.15 * height
               and 0.12 * height < first[1] < 0.7 * height for first in middles for second in middles)


# --------------------------------------------------------------------------------------------------------------- judge

# how bad something is: 1 makes a picture "fair", 2 makes it "poor"
Problem = Tuple[int, str]


# Inkscape's library lets numpy raise errors for things which are harmless here
@np.errstate(invalid="ignore", divide="ignore")
def judge(picture: Picture, result: Artwork, settings: PictureSettings, fabric: Fabric) -> None:
    """Sets the grade and the advice: the worst problem, and what to do about it."""
    if not result.shapes:
        result.grade, result.advice = "poor", result.notes[-1] if result.notes else NOTHING_LEFT
        return
    found = measure(picture, result, fabric)
    if picture.kind != "photo":
        if picture.kind == "drawing":
            # paper isn't white and pencils are pale, the thread is what was meant
            found.colors = 0.0
        problems = _of_flat(found, settings, fabric)
    elif settings.style == "filled":
        problems = _of_photo(found, fabric)
    else:
        problems = _of_sketch(found, settings)
    if picture.kind == "photo" and found.light < 50:
        problems.append((1, UNCLEAR))
    # an outline has thread only where things are busy, so this says nothing about it
    if photo.ROUND_FRAME in result.notes and settings.style != "outline" and found.busy > 0.8:
        problems.append((1, BUSY))
    worst, advice = max(problems, key=lambda problem: problem[0], default=(0, ""))
    result.grade, result.advice = ("good", "fair", "poor")[worst], advice


def _level(value: float, fair: float, poor: float) -> int:
    """0, 1 or 2.  Higher values are worse, use negative ones for what should be high."""
    return int(value > fair) + int(value > poor)


def _of_flat(found: Measures, settings: PictureSettings, fabric: Fabric) -> List[Problem]:
    if settings.style != "filled":
        problems = [(_level(-found.details, -0.45, -0.3), SMALL_PARTS)]
    else:
        problems = [(_level(-found.details, -0.78, -0.55), SMALL_PARTS), (_level(found.colors, 14, 28), MORE_COLORS)]
    problems += [(_level(found.pieces, 45, 110), TINY_PIECES), (_level(found.stitches, 2.5 * fabric.many_stitches, 6 * fabric.many_stitches), STIFF)]
    return [problem for problem in problems if problem[0]]


def _of_photo(found: Measures, fabric: Fabric) -> List[Problem]:
    problems = [(_level(-found.details, -0.71, -0.5), USE_SKETCH), (_level(-found.tones, -0.8, -0.6), USE_SKETCH),
                (2 if 12 < found.face < 24 else int(24 <= found.face < 30), SMALL_FACE.format(found.face)),
                (_level(found.pieces, 58, 82), BUSY), (_level(found.stitches, 1.6 * fabric.many_stitches, 5 * fabric.many_stitches), STIFF_PHOTO)]
    return [problem for problem in problems if problem[0]]


def _of_sketch(found: Measures, settings: PictureSettings) -> List[Problem]:
    if settings.style == "outline":
        # there are no tones, and not everything has an edge
        problems = [(_level(-found.details, -0.3, -0.15), OUTLINE_IS_LITTLE), (_level(found.starts, 75, 110), BUSY)]
    else:
        unlike = BUSY if found.busy > 0.6 else UNCLEAR
        problems = [(_level(-found.details, -0.42, -0.25), unlike), (_level(-found.tones, -0.62, -0.4), unlike),
                    (_level(found.starts, 90, 120), BUSY)]
    problems.append((int(12 < found.face < 26), SMALL_FACE.format(found.face)))
    return [problem for problem in problems if problem[0]]

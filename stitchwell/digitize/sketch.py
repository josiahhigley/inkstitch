# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Draw a photo with thread: lines like the ones of a pen, and hatching which follows the shapes and is closer where it is dark."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import areas, flow, strokes
from .chains import Line, Step, connected, size_of, to_shape, worth_a_cut
from .color import difference, to_hex
from .curves import lengths, resample, smooth_open_line
from .masks import NOTHING, distance_inside, grow, opened, parts_of
from .photo import SMALLEST_INK, Study, find_palette, ink_color, ink_lines, ink_masks, look_at, study
from .picture import Picture
from .shapes import Maker

# distance between the lines of the hatching where it is dark and where it is nearly white (mm)
CLOSE, WIDE = 0.6, 2.0
# lighter than this (0...100) stays empty
EMPTY = 82.0
STEP = 1.5
# dark areas which are bigger than this (mm²) get lines, so that the picture stays light
WIDE_LINE = 14.0
# but pupils and noses are filled
SMALL_SPOT, LARGE_SPOT = 7.0, 45.0
# lines of the hatching which are closer than this are connected (mm)
CONNECT_MM = 2.4

# isolated hatching is only worth it if it is longer than this (mm) in a picture of 100 cm²
SHORTEST = 24.0


@dataclass
class Layer:
    """The hatching with one thread."""
    # Lab
    color: np.ndarray
    lines: List[np.ndarray]
    # which part of the picture has this tone
    where: np.ndarray


# Inkscape's library lets numpy raise errors for things which are harmless in outlines
@np.errstate(invalid="ignore", divide="ignore")
def convert(picture: Picture, path: str, settings: PictureSettings, fabric: Fabric, result: Artwork, hatching: bool = True) -> None:
    """Adds the shapes to the result.  hatching: with tones, not only with lines."""
    found = look_at(picture, path, settings, result)
    seen = study(picture, found)
    dark, thin, dots = ink_masks(picture, seen, found.mask, round(24 + 48 * settings.detail))
    maker = Maker(picture, fabric)
    ink = ink_color(seen)
    ppm = picture.pixels_per_mm
    outline = [Line(maker.to_mm(line), bold=not hatching) for line in _outline(found.mask, thin | dark | dots, ppm)] if found.kind == "cut" else []
    # Where the pen would go back and forth, there are rather many lines than wide ones
    bold, filled = _wide_parts(thin | dark, ppm)
    lines: List[Line] = []
    # lines of the same color between dark areas don't disturb
    hidden = dark | dots | (cv2.resize(seen.calm[..., 0], (dark.shape[1], dark.shape[0]), interpolation=cv2.INTER_LINEAR) < 45)
    if hatching:
        thin = (thin | dark) & ~bold
        size = (seen.light.shape[1], seen.light.shape[0])
        drawn = cv2.resize((thin | dots | filled).astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0
        solid = cv2.resize((bold & ~filled).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        layers = tones(seen, drawn, solid, settings, ink)
        rim = _color_of_rim(seen, layers)
        for layer in layers:
            lines = [Line(maker.to_mm(line * ppm / seen.ppm)) for line in layer.lines] + (outline if layer is rim else [])
            if layer is not layers[-1]:
                where = cv2.resize(layer.where.astype(np.uint8), (thin.shape[1], thin.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                _add(result, _without_strays(connected(lines, CONNECT_MM, where, maker), outline, result), layer.color, fabric)
    else:
        filled &= dark
        thin = (thin | edge_of(dark, ppm)) & ~filled
        if found.kind == "frame":
            # the frame itself is no line
            thin &= distance_inside(found.mask) > 1.2 * ppm
        lines = outline
    result.shapes += areas.shapes_of(np.where(filled, 0, NOTHING).astype(np.int16), {}, [to_hex(ink)], limits_for(fabric), maker)
    # the lines are on top, with the same thread as the darkest tone
    drawing = connected(lines + ink_lines(thin, dots, seen.flow, maker, 1.2), CONNECT_MM, hidden, maker)
    _add(result, worth_a_cut(drawing, SMALLEST_INK), ink, fabric)


def _without_strays(found: List[List[Step]], outline: List[Line], result: Artwork) -> List[List[Step]]:
    """Lines of the outline always stay: without them an ear is missing."""
    shortest = SHORTEST * min(1.0, (result.width * result.height / 1e4) ** 0.5)
    important = {id(line) for line in outline}
    return [chain for chain in found if size_of(chain) > shortest or any(isinstance(step, tuple) and id(step[0]) in important for step in chain)]


def _add(result: Artwork, found: List[List[Step]], color: np.ndarray, fabric: Fabric) -> None:
    shape = to_shape(found, to_hex(color), fabric)
    if shape is not None:
        result.shapes.append(shape)


def limits_for(fabric: Fabric) -> areas.Limits:
    return areas.Limits(speck=2.0, contrast_speck=1.5, narrow=0.8, satin_max=min(6.2, fabric.max_satin_width - 0.3), smooth=0.3)


def _wide_parts(ink: np.ndarray, ppm: float) -> Tuple[np.ndarray, np.ndarray]:
    """What is too wide for a line of a pen, and which part of it is filled because it is round like the pupil of a cat."""
    wide = grow(opened(ink, 0.95 * ppm), 0.3 * ppm) & ink
    bold, filled = np.zeros(ink.shape, dtype=bool), np.zeros(ink.shape, dtype=bool)
    for box, part, area in parts_of(wide):
        if area > SMALL_SPOT * ppm ** 2 and area < LARGE_SPOT * ppm ** 2 and strokes.is_dot(part, area):
            filled[box] |= part
            bold[box] |= part
        elif area > WIDE_LINE * ppm ** 2:
            bold[box] |= part
    return bold, filled


def _outline(mask: np.ndarray, ink: np.ndarray, ppm: float) -> List[np.ndarray]:
    """Lines (pixels) along the edge of the subject where there isn't a dark line already."""
    size = round(2 * ppm)
    calm = cv2.GaussianBlur(np.pad(mask, size, mode="edge").astype(np.float32), (0, 0), 0.7 * ppm) > 0.55
    contours, _hierarchy = cv2.findContours(calm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    near = grow(ink, 0.9 * ppm)
    height, width = mask.shape
    margin = 0.6 * ppm
    result = []
    for contour in contours:
        points = resample(contour[:, 0].astype(float) - size, 0.3 * ppm)[0]
        inside = ((points > margin) & (points < (width - margin, height - margin))).all(axis=1)
        x, y = np.clip(points[:, 0].astype(int), 0, width - 1), np.clip(points[:, 1].astype(int), 0, height - 1)
        # start where there is no line anyway
        free = inside & ~near[y, x]
        start = int(np.argmin(free))
        points, free = np.roll(points, -start, axis=0), np.roll(free, -start)
        changes = np.flatnonzero(np.diff(np.concatenate([[False], free, [False]]).astype(int)))
        for first, last in zip(changes[::2], changes[1::2]):
            if (last - first) * 0.3 > 3:
                result.append(smooth_open_line(points[first:last], 1.5))
    return result


def _color_of_rim(seen: Study, layers: List[Layer]) -> Layer:
    """The thread for the outline.  A tongue is red, but the outline of the dog isn't."""
    rim = seen.seen & (distance_inside(np.pad(seen.seen, 1, mode="edge"))[1:-1, 1:-1] < 3 * seen.ppm)
    wanted = _strong(seen.calm[rim].mean(axis=0)) if rim.any() else np.array([30.0, 0.0, 0.0])
    wanted[0] = min(wanted[0], 45.0)
    return min(layers, key=lambda layer: float(difference(layer.color, wanted)))


def edge_of(dark: np.ndarray, ppm: float) -> np.ndarray:
    """The outline of dark areas as a line."""
    return dark & (distance_inside(dark) < 0.8 * ppm)


def tones(seen: Study, lines: np.ndarray, solid: np.ndarray, settings: PictureSettings, black: np.ndarray) -> List[Layer]:
    """For each thread, light ones first, the lines of its hatching."""
    along = flow.directions(cv2.GaussianBlur(seen.calm, (0, 0), 0.4 * seen.ppm), 1.0 * seen.ppm, wide=8 * seen.ppm)
    fade = _fading(seen)
    light = cv2.GaussianBlur(seen.calm[..., 0], (0, 0), 0.5 * seen.ppm)
    light = np.where(solid, np.minimum(light, 10), light) + 60 * (1 - fade)
    where = seen.seen & ~grow(lines, 0.45 * seen.ppm)
    pieces = hatch(light, along, where, seen.ppm, settings.detail)
    count = min(settings.color_count, 4) - 1
    if count < 1:
        return [Layer(black, pieces, where | lines)]
    colors = find_palette(seen, seen.seen & ~solid & (light < EMPTY + 5), count, 0.4)
    costs = np.stack([cv2.GaussianBlur(difference(seen.calm, color[None, None]).astype(np.float32), (0, 0), seen.ppm) for color in colors], axis=2)
    labels = np.argmin(costs, axis=2)
    labels[solid] = -1
    result = []
    for index in np.argsort(-colors[:, 0]):
        mine = [part for line in pieces for part in _parts_with(line, labels, int(index), 2.5 * seen.ppm)]
        result.append(Layer(_strong(colors[index]), mine, labels == index))
    mine = [part for line in pieces for part in _parts_with(line, labels, -1, 1.5 * seen.ppm)]
    result.append(Layer(black, mine, solid))
    return result


def _strong(color: np.ndarray) -> np.ndarray:
    """Single lines on fabric look paler than an area."""
    return np.array([min(color[0], 62.0) * 0.9, color[1] * 1.15, color[2] * 1.15])


def _fading(seen: Study) -> np.ndarray:
    """0...1: a picture with a round frame ends softly."""
    if seen.seen.all():
        return np.ones(seen.seen.shape, dtype=np.float32)
    distance = distance_inside(np.pad(seen.seen, 1, mode="edge"))[1:-1, 1:-1]
    return np.clip(distance / (6 * seen.ppm), 0, 1) * np.clip(1.6 * seen.focus, 0, 1) if seen.framed else np.ones(seen.seen.shape, dtype=np.float32)


def _parts_with(line: np.ndarray, labels: np.ndarray, index: int, shortest: float) -> List[np.ndarray]:
    """The pieces of a line where the picture has this color."""
    height, width = labels.shape
    x, y = np.clip(line[:, 0].astype(int), 0, width - 1), np.clip(line[:, 1].astype(int), 0, height - 1)
    mine = np.concatenate([[False], labels[y, x] == index, [False]])
    changes = np.flatnonzero(np.diff(mine.astype(int)))
    return [line[start:end] for start, end in zip(changes[::2], changes[1::2]) if end - start > 1 and lengths(line[start:end])[-1] > shortest]


# ------------------------------------------------------------------------------------------------------------ hatching

def hatch(light: np.ndarray, along: np.ndarray, where: np.ndarray, ppm: float, amount: float) -> List[np.ndarray]:
    """Lines (pixels) along the flow.  The darker the picture, the closer they are."""
    share = np.clip((light - 12) / (EMPTY - 12), 0, 1)
    gap = (CLOSE + (WIDE - CLOSE) * share ** 1.2) * (1.35 - 0.7 * amount) * ppm
    free = where & (light < EMPTY)
    height, width = free.shape
    # where no line can start, and where a line has to end
    no_start, no_line = np.zeros(free.shape, dtype=np.uint8), np.zeros(free.shape, dtype=np.uint8)
    stride = max(1, round(0.4 * ppm))
    rows, columns = np.nonzero(free[::stride, ::stride])
    order = np.argsort(gap[rows * stride, columns * stride], kind='stable')
    result = []
    for row, column in zip(rows[order] * stride, columns[order] * stride):
        if no_start[row, column]:
            continue
        halves = [_follow(along, free, no_line, float(column), float(row), direction, (width, height), 60 * ppm) for direction in (1.0, -1.0)]
        line = np.array(halves[1][::-1] + [(float(column), float(row))] + halves[0])
        if len(line) * STEP < 3.5 * ppm:
            cv2.circle(no_start, (int(column), int(row)), max(1, int(0.4 * gap[row, column])), 1, -1)
            continue
        for x, y in line[::2]:
            space = gap[int(y), int(x)]
            cv2.circle(no_start, (int(x), int(y)), int(round(space)), 1, -1)
            cv2.circle(no_line, (int(x), int(y)), int(round(0.62 * space)), 1, -1)
        result.append(smooth_open_line(line, 1.5))
    return result


def _follow(along: np.ndarray, free: np.ndarray, taken: np.ndarray, x: float, y: float, direction: float, size: Tuple[int, int],
            longest: float) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    dx, dy = along[int(y), int(x)] * direction
    while len(points) * STEP < longest:
        x, y = x + dx * STEP, y + dy * STEP
        if not (0 <= x < size[0] and 0 <= y < size[1]) or taken[int(y), int(x)] or not free[int(y), int(x)]:
            break
        points.append((x, y))
        next_x, next_y = along[int(y), int(x)]
        cosine = next_x * dx + next_y * dy
        if cosine < 0:
            next_x, next_y, cosine = -next_x, -next_y, -cosine
        if cosine < 0.6:
            break
        dx, dy = next_x, next_y
    return points

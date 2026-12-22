# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Draw a photo with thread like somebody with a few pens: a clear outline, careful eyes, nose and mouth, a few lines and open hatching.

Most of the fabric stays empty.  The background is left out.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

import cv2
import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import features, flow, strokes, subject
from .chains import Line, Step, connected, size_of, to_shape
from .color import difference, to_hex
from .curves import lengths, resample, smooth_open_line
from .faces import Face, important
from .features import Features
from .masks import closed, components, distance_inside, grow, opened
from .photo import PREFERRED, People, Study, chosen_tones, find_colors, find_palette, ink_color, look_at, near_subject, people_of, study
from .picture import Picture
from .shapes import Maker

# distance between the lines of the hatching where it is dark and where it ends (mm)
CLOSE, WIDE = 1.1, 2.4
# lighter than this (0...100) stays empty
EMPTY = 56.0
STEP = 1.5
# direction of the parallel lines
SLANT = np.radians(63)
# length of the shortest lines (mm) where people look, and anywhere else
SHORT, LONG = 3.0, 8.0
# lines of the hatching which are closer than this are connected (mm)
CONNECT_MM = 2.4
# every piece needs a cut of the thread
MOST_PIECES = 36
# eyes and noses of animals: radius in mm
SPOTS = (0.6, 0.85, 1.2, 1.7, 2.4, 3.2)
MOST_SPOTS = 4
# fur has lines up to this lightness, and they are further apart
FUR = 76.0


@dataclass
class Layer:
    """Everything with one thread."""
    # Lab
    color: np.ndarray
    lines: List[Line] = field(default_factory=list)
    # where nobody sees a step from one line to the next one, pixels of the study
    where: Optional[np.ndarray] = None


@dataclass
class Plan:
    """Where to draw how carefully.  All masks have the size of the study."""
    seen: Study
    # 0...1: nothing is drawn where it is 0
    wanted: np.ndarray
    # 0...1: 1 for faces
    careful: np.ndarray
    # the lines of their faces are known already
    people: People
    # these lines and the outline
    taken: np.ndarray


# Inkscape's library lets numpy raise errors for things which are harmless in outlines
@np.errstate(invalid="ignore", divide="ignore")
def convert(picture: Picture, path: str, settings: PictureSettings, fabric: Fabric, result: Artwork, hatching: bool = True) -> None:
    """Adds the shapes to the result.  hatching: with tones, not only with lines."""
    found = look_at(picture, path, settings, result)
    seen = study(picture, found)
    maker = Maker(picture, fabric)
    ppm = picture.pixels_per_mm
    people = important(found.faces, picture.size)
    animals = [face for face in found.faces if not face.person]
    portraits = [features.draw(picture, face) for face in people] + [features.eyes_of_pet(picture, face) for face in animals]
    outline = _outline(found.mask, ppm) if found.kind == "cut" else []
    plan = _plan(picture, found, seen, portraits, outline)

    ink = Layer(ink_color(seen))
    important_lines = [_line(stroke, maker) for portrait in portraits for stroke in portrait.lines + portrait.chin]
    important_lines += [strokes.spot(spot, maker) for portrait in portraits for spot in portrait.spots]
    important_lines += [Line(maker.to_mm(line), bold=True) for line in outline]
    ink.lines = [line for line in important_lines if line is not None]
    kept = {id(line) for line in ink.lines}
    pets = [face.moved(0, 0, seen.ppm / ppm) for face in animals]
    spots = np.zeros(seen.seen.shape, dtype=bool)
    if pets or not people:
        spots = _spots(plan, pets, bool(animals) and any(portrait.spots for portrait in portraits))
    ink.lines += strokes.dots(cv2.resize(spots.astype(np.uint8), (picture.size[1], picture.size[0]), interpolation=cv2.INTER_LINEAR) > 0, maker)
    kept |= {id(line) for line in ink.lines}
    pen = _pen_lines(plan, spots, settings.detail, hatching)
    ink.lines += [line for line in (_line(_scaled(stroke, ppm / seen.ppm), maker) for stroke in pen) if line is not None]
    layers = tones(plan, pen, spots, settings, ink, maker) if hatching else [ink]
    drawn = [(layer, _connected(layer, maker)) for layer in layers]
    _drop_small_pieces([chains for _layer, chains in drawn], kept)
    for layer, chains in drawn:
        shape = to_shape(chains, to_hex(layer.color), fabric)
        if shape is not None:
            result.shapes.append(shape)


def _line(stroke: strokes.Stroke, maker: Maker) -> Optional[Line]:
    return strokes.to_line(stroke, maker, 1.0)


def _scaled(stroke: strokes.Stroke, factor: float) -> strokes.Stroke:
    return strokes.Stroke((stroke.points + 0.5) * factor - 0.5, stroke.widths * factor)


def _connected(layer: Layer, maker: Maker) -> List[List[Step]]:
    size = maker.picture.size
    where = np.zeros(size, dtype=bool)
    if layer.where is not None:
        where = cv2.resize(layer.where.astype(np.uint8), (size[1], size[0]), interpolation=cv2.INTER_NEAREST) > 0
    return connected(layer.lines, CONNECT_MM, where, maker)


def _drop_small_pieces(drawn: List[List[List[Step]]], kept: Set[int]) -> None:
    """The pieces which would be missed least, until the thread is cut only a few times.  kept: ids of lines which have to stay"""
    def is_kept(chain: List[Step]) -> bool:
        return any(isinstance(step, tuple) and id(step[0]) in kept for step in chain)

    loose = sorted((size_of(chain), number, index) for number, chains in enumerate(drawn) for index, chain in enumerate(chains) if not is_kept(chain))
    too_many = sum(len(chains) for chains in drawn) - MOST_PIECES
    dropped = {(number, index) for order, (size, number, index) in enumerate(loose) if order < too_many or size < LONG}
    for number, chains in enumerate(drawn):
        chains[:] = [chain for index, chain in enumerate(chains) if (number, index) not in dropped]


# ---------------------------------------------------------------------------------------------------------------- plan

def _plan(picture: Picture, found: subject.Subject, seen: Study, portraits: List[Features], outline: List[np.ndarray]) -> Plan:
    size = seen.seen.shape
    scale = seen.ppm / picture.pixels_per_mm
    people = important(found.faces, picture.size)
    heads = np.zeros(size, dtype=np.float32)
    for face in found.faces:
        small = face.moved(0, 0, scale)
        if face in people or not face.person:
            heads = np.maximum(heads, small.oval(size, 1.6, 1.8, 1.2))
    heads = cv2.GaussianBlur(heads, (0, 0), 2 * seen.ppm)
    interest = cv2.resize(found.interest, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    known = people_of(picture, seen, found.faces)
    if found.kind == "cut":
        wanted = np.ones(size, dtype=np.float32)
    else:
        wanted = _wanted_in_frame(picture, found, seen, known)
        wanted *= np.clip(distance_inside(np.pad(seen.seen, 1, mode="edge"))[1:-1, 1:-1] / (4 * seen.ppm), 0, 1)
    careful = np.maximum(heads, 0.35 if people else np.clip(0.5 + 0.5 * interest, 0, 1))
    taken = np.zeros(picture.size, dtype=bool)
    for portrait in portraits:
        taken |= features.zone_of(portrait, picture.size, 0.0)
        for stroke in portrait.chin:
            _draw(taken, stroke.points)
    for line in outline:
        _draw(taken, line)
    taken = cv2.resize(taken.astype(np.uint8), (size[1], size[0]), interpolation=cv2.INTER_AREA) > 0 if scale == 1 else \
        cv2.resize(taken.astype(np.float32), (size[1], size[0]), interpolation=cv2.INTER_AREA) > 0.05
    return Plan(seen, wanted, careful, known, taken)


def _wanted_in_frame(picture: Picture, found: subject.Subject, seen: Study, known: People) -> np.ndarray:
    """0...1: a picture without scissors ends softly around the people or the animal."""
    size, ppm = seen.seen.shape, seen.ppm
    _colors, labels = find_colors(picture, seen, found.mask, 6, known)
    near = near_subject(labels, found.interest, picture.pixels_per_mm, known.faces.any()).astype(np.float32)
    near = cv2.GaussianBlur(cv2.resize(near, (size[1], size[0]), interpolation=cv2.INTER_AREA), (0, 0), 0.8 * ppm)
    animals = [face.moved(0, 0, ppm / picture.pixels_per_mm) for face in found.faces if not face.person]
    if known.faces.any():
        interest = cv2.resize(found.interest, (size[1], size[0]), interpolation=cv2.INTER_AREA)
        near *= np.clip((cv2.GaussianBlur(interest, (0, 0), 3 * ppm) - 0.15) / 0.25, 0, 1)
    elif animals:
        # its body is not far away from its head
        close = np.max([face.oval(size, 4.0, 2.5, 5.5) for face in animals], axis=0).astype(np.float32)
        sure = np.max([face.oval(size, 1.6, 2.0, 2.6) for face in animals], axis=0).astype(np.float32)
        near = np.maximum(near * cv2.GaussianBlur(close, (0, 0), 3 * ppm), cv2.GaussianBlur(sure, (0, 0), 2 * ppm))
    return near


def _draw(mask: np.ndarray, line: np.ndarray) -> None:
    canvas = mask.astype(np.uint8)
    cv2.polylines(canvas, [line.round().astype(np.int32)], False, 1, 2)
    mask |= canvas > 0


def _outline(mask: np.ndarray, ppm: float) -> List[np.ndarray]:
    """The edge of the subject (pixels), except where the picture ends."""
    size = round(2 * ppm)
    calm = cv2.GaussianBlur(np.pad(mask, size, mode="edge").astype(np.float32), (0, 0), 0.7 * ppm) > 0.55
    contours, _hierarchy = cv2.findContours(calm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    height, width = mask.shape
    margin = 0.6 * ppm
    result = []
    for contour in contours:
        points = resample(contour[:, 0].astype(float) - size, 0.3 * ppm)[0]
        inside = ((points > margin) & (points < (width - margin, height - margin))).all(axis=1)
        start = int(np.argmin(inside))
        points, inside = np.roll(points, -start, axis=0), np.roll(inside, -start)
        changes = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]]).astype(int)))
        for first, last in zip(changes[::2], changes[1::2]):
            if (last - first) * 0.3 > 3:
                line = points[first:last]
                if inside.all():
                    line = np.vstack([line, line[:1]])
                result.append(smooth_open_line(line, 2.0))
    return result


# --------------------------------------------------------------------------------------------------------------- lines

def _pen_lines(plan: Plan, spots: np.ndarray, detail: float, hatching: bool) -> List[strokes.Stroke]:
    """The strongest and longest edges and dark lines.  Small things are only drawn where people look."""
    seen, ppm = plan.seen, plan.seen.ppm
    finest, fine, middle, coarse = flow.across(seen.light, seen.flow, (0.25 * ppm, 0.6 * ppm, 0.6 * ppm, 1.5 * ppm))
    edges = plan.careful * (finest - fine) + (1 - plan.careful) * (middle - coarse)
    edges = flow.along(edges.astype(np.float32), seen.flow, 1.2 * ppm)
    # in a face there are lines for everything important already, only glasses and beards are missing
    needed = (7.5 - 3.5 * detail) * (1.5 - 0.5 * plan.careful) * np.where(plan.people.faces, 1.8, 1.0) / np.maximum(plan.wanted, 0.05)
    if not hatching:
        needed *= 0.8
    if plan.seen.framed:
        # there is no outline
        needed *= 0.75
    if not plan.people.faces.any():
        # the shape of an animal or a flower is not known, so it needs more lines
        needed *= 0.7
    free = seen.seen & ~grow(plan.taken, 0.8 * ppm) & ~grow(spots, 0.5 * ppm)
    weak = free & (edges < -0.5 * needed)
    _count, parts, _stats = components(weak)
    strong = np.unique(parts[weak & (edges < -needed)])
    mask = np.isin(parts, strong[strong > 0])
    scored = []
    for stroke in strokes.trace(mask, seen.flow, ppm, SHORT):
        x, y = (np.clip(stroke.points[:, axis].round().astype(int), 0, mask.shape[1 - axis] - 1) for axis in (0, 1))
        careful = float(plan.careful[y, x].mean())
        length = float(lengths(stroke.points)[-1]) / ppm
        if length > LONG + (SHORT - LONG) * careful:
            stroke.widths = np.clip(stroke.widths, 0, 0.85 * ppm)
            scored.append((length ** 0.7 * float(-edges[y, x].mean()) * (0.4 + 0.6 * careful), stroke))
    scored.sort(key=lambda pair: -pair[0])
    return [stroke for _score, stroke in scored[:round(25 + 50 * detail)]]


def _spots(plan: Plan, pets: List[Face], with_eyes: bool) -> np.ndarray:
    """The eyes and noses of animals, and other small round things which are much darker than everything around them.

    with_eyes: the eyes are done already
    """
    seen, ppm = plan.seen, plan.seen.ppm
    light = np.where(seen.seen, seen.light, 100).astype(np.float32)
    fine = cv2.GaussianBlur(light, (0, 0), 0.2 * ppm)
    known = np.zeros(light.shape)
    rows, columns = np.mgrid[0:light.shape[0], 0:light.shape[1]]
    for face in pets:
        for x, y in face.points[2 if with_eyes else 0:3]:
            known = np.maximum(known, np.exp(-((columns - x) ** 2 + (rows - y) ** 2) / (0.09 * face.height) ** 2))
    height, width = light.shape
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    found = []
    for radius in SPOTS:
        size = radius * ppm
        darker = cv2.GaussianBlur(light, (0, 0), 1.4 * size) - cv2.GaussianBlur(light, (0, 0), 0.7 * size)
        peaks = (darker >= cv2.dilate(darker, np.ones((2 * round(size) + 1,) * 2, dtype=np.uint8))) & (darker > 8) & seen.seen & ~plan.people.faces
        for row, column in zip(*np.nonzero(peaks & (plan.wanted > 0.6))):
            x = np.clip(np.round(column + 1.9 * size * np.cos(angles)).astype(int), 0, width - 1)
            y = np.clip(np.round(row + 1.9 * size * np.sin(angles)).astype(int), 0, height - 1)
            center = float(fine[row, column])
            contrast = float(np.percentile(fine[y, x], 35)) - center
            if center < 40 and contrast > (12 if known[row, column] > 0.3 else 20):
                score = contrast * float(plan.careful[row, column]) * (1 + 3 * float(known[row, column]))
                found.append((score, row, column, size, center + 0.5 * contrast))
    result = np.zeros(light.shape, dtype=bool)
    most = 1 if with_eyes else MOST_SPOTS
    best = max((spot[0] for spot in found), default=0.0)
    count = 0
    for score, row, column, size, level in sorted(found, key=lambda spot: -spot[0]):
        place = np.zeros(light.shape, dtype=np.uint8)
        cv2.circle(place, (int(column), int(row)), round(1.5 * size), 1, -1)
        if score < max(14, 0.4 * best) or count == most or (grow(result | plan.taken & with_eyes, ppm) & (place > 0)).any():
            continue
        parts = components((place > 0) & (fine < level))[1]
        spot = opened(closed(parts == parts[row, column], 0.3 * ppm), 0.35 * ppm)
        # stripes of the fur are dark too
        if spot.any() and spot.sum() < 1.8 * (2 * float(distance_inside(spot).max())) ** 2:
            result |= spot
            count += 1
    return result


# --------------------------------------------------------------------------------------------------------------- tones

def tones(plan: Plan, pen: List[strokes.Stroke], spots: np.ndarray, settings: PictureSettings, ink: Layer, maker: Maker) -> List[Layer]:
    """The hatching, one layer for each thread, light ones first.  The last one is the ink."""
    seen, ppm = plan.seen, plan.seen.ppm
    light = _shade(plan) + 60 * (1 - plan.wanted)
    drawn = plan.taken | spots
    for stroke in pen:
        _draw(drawn, stroke.points)
    # there is something bright around the pupil of a cat
    where = seen.seen & ~grow(drawn, 0.6 * ppm) & ~grow(spots, 1.6 * ppm)
    # hair and fur have a direction, skin and clothes are drawn with parallel lines
    plain = ~plan.people.hairs if plan.people.faces.any() else np.zeros(where.shape, dtype=bool)
    along = flow.directions(cv2.GaussianBlur(seen.calm, (0, 0), 0.6 * ppm), 1.8 * ppm, wide=8 * ppm, slant=0.6)
    amount = 1.3 - 0.6 * settings.detail
    dark = EMPTY if plan.people.faces.any() else FUR
    pieces = hatch(light, along, where & ~plain, ppm, amount, plan.careful, dark) + parallel(light, where & plain, ppm, amount, plan.careful)
    count = min(settings.color_count, 4) - 1
    if count < 1:
        ink.lines += [Line(maker.to_mm((line + 0.5) * maker.picture.pixels_per_mm / ppm - 0.5)) for line in pieces]
        return [ink]
    colors, labels = _threads(plan, light, count, ink.color)
    layers = [Layer(_strong(color), where=labels == index) for index, color in enumerate(colors)] + [ink]
    ink.where = labels == len(colors)
    for index, layer in enumerate(layers):
        layer.lines += [Line(maker.to_mm((part + 0.5) * maker.picture.pixels_per_mm / ppm - 0.5))
                        for line in pieces for part in _parts_with(line, labels, index, 3 * ppm)]
    return sorted(layers[:-1], key=lambda layer: -float(layer.color[0])) + [ink]


def _shade(plan: Plan) -> np.ndarray:
    """The lightness which decides how close the lines are."""
    ppm = plan.seen.ppm
    light = cv2.GaussianBlur(plan.seen.calm[..., 0], (0, 0), 0.8 * ppm)
    shade = light
    # no lines for a wrinkle or for one side of the nose
    large = cv2.GaussianBlur(plan.seen.calm[..., 0], (0, 0), 1.8 * ppm)
    for skin in plan.people.skins:
        # The shadows show the shape of a face, and its color.  Dark skin has some lines everywhere.
        middle = float(np.median(large[skin.where])) if skin.where.any() else 50.0
        darker = float(np.interp(skin.color[0], (30, 45, 65), (14, 6, 1)))
        shadow = np.clip(EMPTY - 6 - 1.2 * (middle + darker - large), 20, 100)
        soft = cv2.GaussianBlur(skin.where.astype(np.float32), (0, 0), 0.8 * ppm)
        shade = np.where(light < 25, light, soft * shadow + (1 - soft) * shade)
    return np.where(plan.people.hairs, np.clip(shade, 0, 40), shade)


def _threads(plan: Plan, light: np.ndarray, count: int, ink: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """The colors of the hatching, and which one every pixel has.  The last number is the ink."""
    seen, ppm = plan.seen, plan.seen.ppm
    hatched = seen.seen & (light < (EMPTY if plan.people.faces.any() else FUR))
    chosen = chosen_tones(plan.people, count)
    colors = [tone.color for tone in chosen]
    if count > len(colors):
        others = find_palette(seen, hatched & ~plan.people.faces & ~plan.people.hairs, count - len(colors), 0.4)
        # nearly black hair and clothes are drawn with the ink
        colors += [color for color in others if (color[0] > 24 or np.hypot(*color[1:]) > 18)
                   and all(difference(color, tone.seen) > 8 for tone in chosen)]
    looks = [tone.seen for tone in chosen] + colors[len(chosen):] + [ink]
    costs = np.stack([cv2.GaussianBlur(difference(seen.calm, color[None, None], 0.7).astype(np.float32), (0, 0), ppm) for color in looks], axis=2)
    for index, tone in enumerate(chosen):
        # shadows on a face are still skin
        costs[tone.where, index] -= PREFERRED
    return colors, np.argmin(costs, axis=2)


def _strong(color: np.ndarray) -> np.ndarray:
    """Single lines on fabric look paler than an area."""
    return np.array([min(color[0], 66.0) * 0.92, color[1] * 1.12, color[2] * 1.12])


def _parts_with(line: np.ndarray, labels: np.ndarray, index: int, shortest: float) -> List[np.ndarray]:
    """The pieces of a line where the picture has this color."""
    height, width = labels.shape
    x, y = np.clip(line[:, 0].astype(int), 0, width - 1), np.clip(line[:, 1].astype(int), 0, height - 1)
    mine = np.concatenate([[False], labels[y, x] == index, [False]])
    changes = np.flatnonzero(np.diff(mine.astype(int)))
    return [line[start:end] for start, end in zip(changes[::2], changes[1::2]) if end - start > 1 and lengths(line[start:end])[-1] > shortest]


def parallel(light: np.ndarray, where: np.ndarray, ppm: float, amount: float, careful: np.ndarray) -> List[np.ndarray]:
    """Straight lines (pixels) from the lower left to the upper right.  Where it is brighter, every second one is missing."""
    height, width = where.shape
    light = np.where(where, cv2.GaussianBlur(light, (0, 0), 0.8 * ppm), 100)
    direction = np.array([np.cos(SLANT), -np.sin(SLANT)])
    across = np.array([-direction[1], direction[0]])
    middle, half = np.array([width, height]) / 2, float(np.hypot(width, height)) / 2
    along = np.arange(-half, half)
    count = int(half / (CLOSE * amount * ppm))
    result = []
    for number in range(-count, count + 1):
        darkest = EMPTY - (0 if number % 2 == 0 else 24)
        points = middle + across * number * CLOSE * amount * ppm + along[:, None] * direction
        x, y = points.round().astype(int).T
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        drawn = np.zeros(len(points) + 2, dtype=np.uint8)
        drawn[1:-1][inside] = light[y[inside], x[inside]] < darkest
        # a line doesn't stop for every fold
        drawn = cv2.morphologyEx(drawn[None], cv2.MORPH_CLOSE, np.ones((1, int(1.2 * ppm)), dtype=np.uint8))[0]
        drawn[1:-1][inside] &= where[y[inside], x[inside]]
        changes = np.flatnonzero(np.diff(drawn.astype(int)))
        for start, end in zip(changes[::2], changes[1::2]):
            at = points[(start + end) // 2].astype(int)
            shortest = LONG + (SHORT - LONG) * careful[min(max(at[1], 0), height - 1), min(max(at[0], 0), width - 1)]
            if end - start > 0.7 * shortest * ppm:
                result.append(points[start:end][::3])
    return result


def hatch(light: np.ndarray, along: np.ndarray, where: np.ndarray, ppm: float, amount: float, careful: np.ndarray, empty: float) -> List[np.ndarray]:
    """Lines (pixels) along the flow.  The darker the picture, the closer they are.  empty: lighter places have none"""
    share = np.clip((light - 12) / (empty - 12), 0, 1)
    gap = (CLOSE + (WIDE - CLOSE) * share) * amount * (1.15 - 0.15 * careful) * ppm
    free = where & (light < empty)
    height, width = free.shape
    # where no line can start, and where a line has to end
    no_start, no_line = np.zeros(free.shape, dtype=np.uint8), np.zeros(free.shape, dtype=np.uint8)
    stride = max(1, round(0.4 * ppm))
    rows, columns = np.nonzero(free[::stride, ::stride])
    # in the middle of the dark areas first, there the lines get long
    depth = distance_inside(free)
    order = np.argsort(-depth[rows * stride, columns * stride], kind='stable')
    result = []
    for row, column in zip(rows[order] * stride, columns[order] * stride):
        if no_start[row, column]:
            continue
        halves = [_follow(along, free, no_line, float(column), float(row), direction, (width, height), 70 * ppm) for direction in (1.0, -1.0)]
        line = np.array(halves[1][::-1] + [(float(column), float(row))] + halves[0])
        if len(line) * STEP < (LONG + (SHORT - LONG) * careful[row, column]) * 0.8 * ppm:
            cv2.circle(no_start, (int(column), int(row)), max(1, int(0.4 * gap[row, column])), 1, -1)
            continue
        for x, y in line[::2]:
            space = gap[int(y), int(x)]
            cv2.circle(no_start, (int(x), int(y)), int(round(space)), 1, -1)
            cv2.circle(no_line, (int(x), int(y)), int(round(0.7 * space)), 1, -1)
        result.append(smooth_open_line(line, 2.5))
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

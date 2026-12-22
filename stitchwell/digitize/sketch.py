# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Draw a photo with thread like somebody with a few pens: a clear outline, careful eyes, nose and mouth, a few lines and open hatching.

Most of the fabric stays empty.  The background is left out.
"""

from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import features, flow, strokes, subject
from .chains import Line, Step, bent, connected, to_shape, value_of
from .color import difference, norm, to_hex
from .curves import lengths, resample, smooth_open_line
from .faces import Face, important, maybe_animals
from .features import Features
from .masks import closed, components, distance_inside, grow, opened, parts_of
from .photo import PREFERRED, People, Study, Tone, chosen_tones, find_colors, find_palette, ink_color, look_at, near_subject, people_of, study
from .picture import Picture
from .shapes import Maker

# lighter than this (0...100) stays empty
EMPTY = 56.0
# clothes which are lighter than this only have folds, unless they have a strong color
CLOTHES, BRIGHT_CLOTHES, COLORFUL = 48.0, 75.0, 28.0
# skin which is darker than this has a tone.  Brown skin in the light of a lamp isn't dark, but its color is strong.
DARK_SKIN = 52.0
# distance of the lines (mm) of such a tone, of clothes and of hair
SKIN_GAP, CLOTHES_GAP, HAIR_GAP = 1.0, 2.3, 1.7
STEP = 1.5
# direction of the parallel lines
SLANT = np.radians(63)
# length of the shortest lines (mm) where people look, and anywhere else
SHORT, LONG = 3.0, 8.0
# What is smaller than this share of a face is only a crease or a shadow below an eye.  Glasses are bigger.
SMALLEST_IN_FACE = 0.045
# width of the outer line of a drawing without tones (mm)
BOLD = 1.1
# lines of the hatching which are closer than this are connected (mm)
CONNECT_MM = 2.2
# every piece needs a cut of the thread
MOST_PIECES = 24
# but there is room for so many which are not a part of a face or the outline
FEWEST_OTHERS = 16
# A thread for less than this (mm, share of all lines) isn't worth the change, another one which differs less than this can do it (CIEDE2000)
RARE_MM, RARE_SHARE, NEARLY_SAME = 180.0, 0.04, 25.0
# the tufts of a fur: how far they stand out, and how long they are (mm)
TUFT, TUFT_LENGTH = 1.2, 8.0
# distance of the strokes in dark and in light fur (mm)
FUR_GAPS = 2.4, 5.0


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
    # eyes, nose and mouth
    faces: np.ndarray
    # these, chins and the outline
    taken: np.ndarray
    # pixels per mm of the picture
    picture_ppm: float


# Inkscape's library lets numpy raise errors for things which are harmless in outlines
@np.errstate(invalid="ignore", divide="ignore")
def convert(picture: Picture, path: str, settings: PictureSettings, fabric: Fabric, result: Artwork, hatching: bool = True) -> None:
    """Adds the shapes to the result.  hatching: with tones, not only with lines."""
    found = look_at(picture, path, settings, result)
    seen = study(picture, found)
    maker = Maker(picture, fabric)
    ppm = picture.pixels_per_mm
    people = important(found.faces, picture.size)
    outline = _outline(found.mask, ppm) if found.kind == "cut" else []
    portraits = [features.draw(picture, face) for face in people]
    for portrait in portraits:
        portrait.chin = _away_from(outline, portrait.chin, picture)
    if not people:
        light = cv2.resize(seen.light, (picture.size[1], picture.size[0]), interpolation=cv2.INTER_LINEAR)
        faces = maybe_animals(picture.rgb, found.mask) + [face for face in found.faces if not face.person]
        portraits = [features.draw_pet(light, found.mask, faces, ppm)]
    plan = _plan(picture, found, seen, portraits, outline)

    ink = Layer(ink_color(seen))
    lines = [_line(stroke, maker) for portrait in portraits for stroke in portrait.lines]
    lines += [strokes.spot(spot, maker) for portrait in portraits for spot in portrait.spots]
    lines = [replace(line, alone=True) for line in lines if line is not None]
    lines += [_line(stroke, maker) for portrait in portraits for stroke in portrait.chin]
    # a single dark spot can be the eye of a bird or of a fish too
    furry = not people and len(portraits[0].spots) > 1
    if furry:
        outline = [_furry(line, found.mask, ppm) for line in outline]
    if hatching or furry:
        lines += [Line(maker.to_mm(line), bold=True) for line in outline]
    else:
        # without tones it is the line which has to be seen from far away
        lines += [_line(strokes.Stroke(line, np.full(len(line), BOLD * ppm)), maker) for line in outline]
    ink.lines = [line for line in lines if line is not None]
    for line in ink.lines:
        line.weight = np.inf
    pen = _pen_lines(plan, settings.detail, hatching)
    folds = [line for line in (_line(_scaled(stroke, ppm / seen.ppm), maker) for stroke in pen) if line is not None]
    for line in folds:
        # they say more than the hatching
        line.weight = 2.0
    ink.lines += folds
    if not hatching:
        # otherwise it has the thread of the hair
        ink.lines += _beards(portraits, maker)
    layers = tones(plan, list(zip(people, portraits)), pen, settings, ink, maker) if hatching else [ink]
    drawn = [(layer, _connected(layer, maker)) for layer in layers]
    _drop_small_pieces([chains for _layer, chains in drawn])
    for layer, chains in _without_rare_threads(drawn):
        shape = to_shape(chains, to_hex(layer.color), fabric)
        if shape is not None:
            # a thread from the nose to the mouth would be seen
            shape.params["min_jump_stitch_length_mm"] = "1"
            result.shapes.append(shape)


def _line(stroke: strokes.Stroke, maker: Maker) -> Optional[Line]:
    return strokes.to_line(stroke, maker, 1.0)


def _beards(portraits: List[Features], maker: Maker) -> List[Line]:
    lines = (_line(stroke, maker) for portrait in portraits for stroke in portrait.beard)
    return [replace(line, weight=4.0) for line in lines if line is not None]


def _away_from(outline: List[np.ndarray], chins: List[strokes.Stroke], picture: Picture) -> List[strokes.Stroke]:
    """Where a cheek is the outline of the person too, one line is enough."""
    drawn = np.zeros(picture.size, dtype=bool)
    for line in outline:
        _draw(drawn, line)
    free = ~grow(drawn, 1.7 * picture.pixels_per_mm)
    return [strokes.Stroke(part, np.full(len(part), float(chin.widths.mean())))
            for chin in chins for part in _parts_in(chin.points, free, 4 * picture.pixels_per_mm)]


def _scaled(stroke: strokes.Stroke, factor: float) -> strokes.Stroke:
    return strokes.Stroke((stroke.points + 0.5) * factor - 0.5, stroke.widths * factor)


def _connected(layer: Layer, maker: Maker) -> List[List[Step]]:
    size = maker.picture.size
    where: np.ndarray = np.zeros(size, dtype=bool)
    if layer.where is not None:
        where = cv2.resize(layer.where.astype(np.uint8), (size[1], size[0]), interpolation=cv2.INTER_NEAREST) > 0
    return connected(layer.lines, CONNECT_MM, where, maker)


def _drop_small_pieces(drawn: List[List[List[Step]]]) -> None:
    """The pieces which would be missed least, until the thread is cut only a few times."""
    values = sorted(value_of(chain) for chains in drawn for chain in chains)
    others = [value for value in values if np.isfinite(value)]
    # eyes and mouths are never dropped, but three people need hair and clothes too
    room = max(MOST_PIECES - (len(values) - len(others)), FEWEST_OTHERS)
    smallest = max(LONG, others[-room] if len(others) > room else 0.0)
    for chains in drawn:
        chains[:] = [chain for chain in chains if value_of(chain) >= smallest]


def _without_rare_threads(drawn: List[Tuple[Layer, List[List[Step]]]]) -> List[Tuple[Layer, List[List[Step]]]]:
    """Nobody wants to change the thread for a handful of stitches: they get the closest color which is there anyway, or are left out."""
    used = [(layer, chains) for layer, chains in drawn if chains]
    sizes = [sum(_length_of(chain) for chain in chains) for _layer, chains in used]
    enough = max(RARE_MM, RARE_SHARE * sum(sizes))
    result = [(layer, chains) for (layer, chains), size in zip(used, sizes) if size >= enough or layer is drawn[-1][0]]
    for layer, chains in used:
        if result and all(layer is not other for other, _chains in result):
            off = [float(difference(layer.color, other.color)) for other, _chains in result]
            if min(off) < NEARLY_SAME:
                result[int(np.argmin(off))][1].extend(chains)
    return result


def _length_of(chain: List[Step]) -> float:
    return sum(float(lengths(step[0].center)[-1]) for step in chain if isinstance(step, tuple))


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
    careful = np.maximum(heads, 0.35 if people or portraits[0].spots else 0.4 * np.clip(interest, 0, 1))
    faces: np.ndarray = np.zeros(picture.size, dtype=bool)
    taken: np.ndarray = np.zeros(picture.size, dtype=bool)
    for portrait in portraits:
        faces |= features.zone_of(portrait, picture.size)
        for stroke in portrait.chin:
            _draw(taken, stroke.points)
    for line in outline:
        _draw(taken, line)
    faces, taken = (cv2.resize(mask.astype(np.float32), (size[1], size[0]), interpolation=cv2.INTER_AREA) > 0.05 for mask in (faces, faces | taken))
    return Plan(seen, wanted, careful, known, faces, taken, picture.pixels_per_mm)


def _wanted_in_frame(picture: Picture, found: subject.Subject, seen: Study, known: People) -> np.ndarray:
    """0...1: a picture without scissors ends softly around the people or the animal."""
    size, ppm = seen.seen.shape, seen.ppm
    near: np.ndarray
    _colors, labels = find_colors(picture, seen, found.mask, 6, known)
    near = near_subject(labels, found.interest, picture.pixels_per_mm, bool(known.faces.any())).astype(np.float32)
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


def _furry(line: np.ndarray, mask: np.ndarray, ppm: float) -> np.ndarray:
    """The outline of an animal in tufts, their tips point down."""
    line = resample(line, 0.3 * ppm)[0]
    along = lengths(line) / ppm
    if along[-1] < 3 * TUFT_LENGTH:
        return line
    tangent = np.gradient(cv2.blur(line, (1, 9)), axis=0)
    tangent /= np.maximum(np.hypot(*tangent.T), 1e-6)[:, None]
    outside = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    x, y = (np.clip((line + 1.5 * ppm * outside)[:, axis].round().astype(int), 0, mask.shape[1 - axis] - 1) for axis in (0, 1))
    if mask[y, x].mean() > 0.5:
        outside = -outside
    # not all of them have the same length
    ends = np.cumsum(TUFT_LENGTH * (1 + 0.35 * np.sin(2.4 * np.arange(round(along[-1] / TUFT_LENGTH)))))
    ends *= along[-1] / ends[-1]
    result = []
    for start, end in zip(np.concatenate([[0.0], ends]), ends):
        falling = np.interp(end, along, line[:, 1]) > np.interp(start, along, line[:, 1])
        # every tuft starts below the one before
        first, last = (start - 0.2 * (end - start), end) if falling else (start, end + 0.2 * (end - start))
        at = np.linspace(first, last, 12)
        share = np.linspace(0, 1, 12) if falling else np.linspace(1, 0, 12)
        points, away = (np.stack([np.interp(at, along, values[:, axis]) for axis in (0, 1)], axis=1) for values in (line, outside))
        result.append(points + (TUFT * ppm * (share ** 1.7 - 0.2))[:, None] * away)
    return np.vstack(result)


# --------------------------------------------------------------------------------------------------------------- lines

def _pen_lines(plan: Plan, detail: float, hatching: bool) -> List[strokes.Stroke]:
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
        needed *= 0.8 if not plan.faces.any() else 1.0
    free = seen.seen & ~grow(plan.taken, 0.8 * ppm)
    if not plan.people.faces.any():
        free &= ~grow(plan.faces, 1.6 * ppm)
    weak = free & (edges < -0.5 * needed)
    _count, parts, _stats = components(weak)
    strong = np.unique(parts[weak & (edges < -needed)])
    mask = np.isin(parts, strong[strong > 0])
    scored = []
    _count, heads, boxes = components(plan.people.faces)
    for stroke in strokes.trace(mask, seen.flow, ppm, SHORT):
        x, y = (np.clip(stroke.points[:, axis].round().astype(int), 0, mask.shape[1 - axis] - 1) for axis in (0, 1))
        head, extent = int(np.median(heads[y, x])), float(np.hypot(*np.ptp(stroke.points, axis=0)))
        length = float(lengths(stroke.points)[-1]) / ppm
        # the more it curls, the less it looks like the rim of glasses
        if head and extent ** 2 / (length * ppm) < SMALLEST_IN_FACE * boxes[head, cv2.CC_STAT_HEIGHT]:
            continue
        careful = float(plan.careful[y, x].mean())
        if length > LONG + (SHORT - LONG) * careful:
            stroke.widths = np.clip(stroke.widths, 0, 0.85 * ppm)
            scored.append((length ** 0.7 * float(-edges[y, x].mean()) * (0.4 + 0.6 * careful), stroke))
    scored.sort(key=lambda pair: -pair[0])
    return [stroke for _score, stroke in scored[:round(25 + 50 * detail)]]


# --------------------------------------------------------------------------------------------------------------- tones

def tones(plan: Plan, faces: List[Tuple[Face, Features]], pen: List[strokes.Stroke], settings: PictureSettings, ink: Layer,
          maker: Maker) -> List[Layer]:
    """What isn't an outline, one layer for each thread, light ones first.  The last one is the ink."""
    seen, ppm, people = plan.seen, plan.seen.ppm, plan.people
    light = cv2.GaussianBlur(seen.calm[..., 0], (0, 0), 0.8 * ppm)
    drawn = plan.taken.copy()
    for stroke in pen:
        _draw(drawn, stroke.points)
    free = seen.seen & (plan.wanted > 0.4) & ~grow(drawn, 0.6 * ppm)
    amount = 1.3 - 0.6 * settings.detail
    plan.people.hairs = _all_hair(plan, faces)
    skin = _skin_of(plan)
    dark_skins = _dark_skins(people, max((face.height for face, _portrait in faces), default=0.0) / plan.picture_ppm)
    # light skin is the empty fabric: lines on it look like dirt or bars, and need a thread which the clothes are missing then
    shown = replace(people, skins=dark_skins)
    colors, labels = _threads(plan, shown, light, min(settings.color_count, 4) - 1, ink.color)
    # pixels of the study, the number of the thread, and how much 1 mm would be missed
    lines: List[Tuple[np.ndarray, int, float]] = []
    along = flow.directions(cv2.GaussianBlur(seen.calm, (0, 0), 0.8 * ppm), 2.5 * ppm, wide=10 * ppm, slant=0.3)
    hair: Optional[int] = None
    if people.faces.any():
        for number, tone in enumerate(shown.skins[:len(colors)]):
            area = opened(closed((tone.where | _neck_of(plan, tone)) & skin, ppm) & ~people.hairs, 2.5 * ppm) & ~_white_of(plan, faces)
            # a stripe which is missing looks like a scar
            lines += [(line, number, 4.0) for line in parallel(area, SKIN_GAP * ppm, 2 * ppm)]
        if people.hair is not None:
            hair = int(np.argmin(difference(np.array([*colors, ink.color]), people.hair.color)))
            combed = flow.directions(cv2.GaussianBlur(seen.calm, (0, 0), ppm), 3.5 * ppm, wide=14 * ppm)
            strands = hatch(np.full(light.shape, 20.0), combed, people.hairs & free, ppm, (HAIR_GAP * amount,) * 2, plan.careful, EMPTY)
            lines += [(line, hair, 4.0) for line in _hairlines(plan) + strands]
        for number, color in enumerate([*colors, ink.color]):
            # a calm edge: neither folds nor the pattern of a shirt make holes
            part = opened(closed((labels == number) & seen.seen & ~skin & ~people.hairs, 1.5 * ppm), 2.0 * ppm)
            colorful = float(np.hypot(*color[1:])) > COLORFUL
            if part.any() and float(np.median(light[part])) < (BRIGHT_CLOTHES if colorful else CLOTHES):
                gap = CLOTHES_GAP * amount * (1.5 if light[part].mean() > CLOTHES else 1.0)
                lines += [(line, number, 1.0) for line in parallel(part & free, gap * ppm, LONG * ppm)]
    else:
        lines += _colored(_fur(plan, light, along, free, amount), labels)
    tinted = min(len(shown.skins), len(colors))
    layers = [Layer(color if index < tinted else _strong(color), where=labels == index) for index, color in enumerate(colors)] + [ink]
    ink.where = labels == len(colors)
    if hair is not None:
        # otherwise every strand would be a piece of its own, and with too many of them people get bald
        layers[hair].where |= people.hairs
        layers[hair].lines += _beards([portrait for _face, portrait in faces], maker)
    for line, number, weight in lines:
        layers[number].lines.append(Line(maker.to_mm((line + 0.5) * maker.picture.pixels_per_mm / ppm - 0.5), weight=weight))
    return sorted(layers[:-1], key=lambda layer: -float(layer.color[0])) + [ink]


def _fur(plan: Plan, light: np.ndarray, along: np.ndarray, free: np.ndarray, amount: float) -> List[np.ndarray]:
    """Some long strokes, most of them where it is darker.  Everything else is left to the imagination."""
    if not free.any():
        return []
    empty = max(float(np.percentile(light[free], 60)), 30.0)
    ppm = plan.seen.ppm
    away = ~grow(plan.faces, 1.5 * ppm)
    return hatch(light, along, free & away, ppm, (FUR_GAPS[0] * amount, FUR_GAPS[1] * amount), np.zeros(free.shape), empty)


def _hairlines(plan: Plan) -> List[np.ndarray]:
    """Where the hair ends and the skin starts.  Without this line everybody is bald."""
    ppm = plan.seen.ppm
    beside = grow(_skin_of(plan), 1.2 * ppm) & ~grow(plan.taken, 1.2 * ppm)
    return [part for line in _outline(plan.people.hairs, ppm) for part in _parts_in(line, beside, 4 * ppm)]


def _colored(lines: List[np.ndarray], labels: np.ndarray) -> List[Tuple[np.ndarray, int, float]]:
    """Every line has the thread which fits to most of it."""
    result = []
    for line in lines:
        x, y = (np.clip(line[:, axis].astype(int), 0, labels.shape[1 - axis] - 1) for axis in (0, 1))
        result.append((line, int(np.argmax(np.bincount(labels[y, x]))), 1.0))
    return result


def _all_hair(plan: Plan, faces: List[Tuple[Face, Features]]) -> np.ndarray:
    """Also what is far away from the face, or in the shadow.  Below the chin it can be a scarf."""
    hairs, ppm = opened(plan.people.hairs, 0.8 * plan.seen.ppm), plan.seen.ppm
    if plan.people.hair is None:
        return hairs
    small = [face.moved(0, 0, ppm / plan.picture_ppm) for face, _portrait in faces]
    for face in small:
        # the shadow of the chin is as dark as hair
        top, left = face.top + 0.9 * face.height, face.left + 0.2 * face.width
        neck = np.s_[max(0, int(top)):max(0, int(top + 0.7 * face.height)), max(0, int(left)):max(0, int(left + 0.6 * face.width))]
        hairs[neck] = False
    near = np.any([face.oval(hairs.shape, 2.8, 2.2, 1.0) for face in small], axis=0)
    alike = norm((plan.seen.calm - plan.people.hair.seen) * (0.45, 1.0, 1.0)) < 14
    more = opened(near & alike & plan.seen.seen & ~_skin_of(plan), ppm)
    _count, parts, _stats = components(hairs | more)
    touching = np.unique(parts[hairs])
    return closed(np.isin(parts, touching[touching > 0]), ppm) & ~plan.people.faces | hairs


def _skin_of(plan: Plan) -> np.ndarray:
    """Faces, necks, hands and arms."""
    calm = plan.seen.calm
    result = plan.people.faces.copy()
    for tone in plan.people.skins:
        near = (norm((calm - tone.seen)[..., 1:]) < 9) & (np.abs(calm[..., 0] - tone.seen[0]) < 22)
        result |= tone.where | near | _neck_of(plan, tone)
    return opened(closed(result, 0.8 * plan.seen.ppm), 0.8 * plan.seen.ppm) & ~plan.people.hairs


def _neck_of(plan: Plan, tone: Tone) -> np.ndarray:
    """Skin below a face is in the shadow of the chin or in another light, but it has the same kind of color and touches the face."""
    calm = plan.seen.calm
    colorful, wanted = np.hypot(calm[..., 1], calm[..., 2]), float(np.hypot(*tone.seen[1:]))
    turned = norm(calm[..., 1:] / np.maximum(colorful, 1)[..., None] - tone.seen[1:] / max(wanted, 1.0))
    alike = (turned < 0.4) & (colorful > 0.6 * wanted) & (colorful < max(1.7 * wanted, 38.0)) & (np.abs(calm[..., 0] - tone.seen[0]) < 32)
    below: np.ndarray = np.zeros(alike.shape, dtype=bool)
    for box, _part, _area in parts_of(plan.people.faces):
        rows, columns = box
        height, width = rows.stop - rows.start, columns.stop - columns.start
        below[rows.start + height // 2:rows.stop + height, max(0, columns.start - width // 4):columns.stop + width // 4] = True
    alike &= below & plan.seen.seen & ~plan.people.hairs
    _count, parts, _stats = components(opened(alike, 0.8 * plan.seen.ppm))
    touching = np.unique(parts[grow(plan.people.faces & tone.where, 2 * plan.seen.ppm)])
    return np.isin(parts, touching[touching > 0])


def _dark_skins(people: People, size: float) -> List[Tone]:
    """Everybody in a picture is drawn in the same way, unless somebody's skin is much darker.  size: of the biggest face, mm"""
    # in a small face the lines would hide the eyes and the mouth
    limit = DARK_SKIN if size > 26 else DARK_SKIN - 10
    levels = [float(tone.color[0]) - 0.9 * max(float(np.hypot(*tone.color[1:])) - 20, 0) for tone in people.skins]
    lightest = max(levels, default=0.0)
    return [tone for tone, level in zip(people.skins, levels) if level < limit and (lightest < limit or level < lightest - 15)]


def _white_of(plan: Plan, faces: List[Tuple[Face, Features]]) -> np.ndarray:
    mask = np.zeros(plan.seen.seen.shape, dtype=np.uint8)
    scale = plan.seen.ppm / plan.picture_ppm
    for _face, portrait in faces:
        for outline in portrait.white:
            cv2.fillPoly(mask, [((outline + 0.5) * scale - 0.5).round().astype(np.int32)], 1)
    return mask > 0


def _threads(plan: Plan, shown: People, light: np.ndarray, count: int, ink: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """The colors of the hatching, and which one every pixel has.  The last number is the ink.  shown: without skin which stays empty"""
    seen, ppm = plan.seen, plan.seen.ppm
    if plan.people.faces.any():
        colorful = cv2.GaussianBlur(np.hypot(seen.calm[..., 1], seen.calm[..., 2]), (0, 0), ppm) > COLORFUL
        hatched = seen.seen & (light < np.where(colorful, BRIGHT_CLOTHES, CLOTHES)) & ~_skin_of(plan)
    else:
        hatched = seen.seen & (light < 80)
    chosen = chosen_tones(shown, count)
    colors = [tone.color for tone in chosen]
    if count > len(colors):
        others = find_palette(seen, hatched & ~plan.people.hairs, count - len(colors), 0.4)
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


def _parts_in(line: np.ndarray, where: np.ndarray, shortest: float) -> List[np.ndarray]:
    """The pieces of a line which are inside of a mask."""
    height, width = where.shape
    x, y = line.round().astype(int).T
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    inside[inside] = where[y[inside], x[inside]]
    changes = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]]).astype(int)))
    return [line[start:end] for start, end in zip(changes[::2], changes[1::2]) if end - start > 1 and lengths(line[start:end])[-1] > shortest]


def parallel(where: np.ndarray, gap: float, shortest: float) -> List[np.ndarray]:
    """Lines from the lower left to the upper right, like somebody draws them without lifting the pen.  All numbers are pixels."""
    height, width = where.shape
    direction = np.array([np.cos(SLANT), -np.sin(SLANT)])
    across = np.array([-direction[1], direction[0]])
    middle, half = np.array([width, height]) / 2, float(np.hypot(width, height)) / 2
    along = np.arange(-half, half, 2.0)[:, None] * direction
    count = int(half / gap)
    rows = [_parts_in(middle + across * number * gap + along, where, shortest) for number in range(-count, count + 1)]
    result = []
    for number, row in enumerate(rows):
        while row:
            pieces, end = [row.pop()], -1
            for following in rows[number + 1:]:
                here = pieces[-1][end]
                near = min(range(len(following)), key=lambda index: float(np.hypot(*(following[index][end] - here))), default=-1)
                if near < 0 or np.hypot(*(following[near][end] - here)) > 3 * gap:
                    break
                line = following.pop(near)
                meeting = (here + line[end]) / 2
                pieces[-1], line = bent(pieces[-1], meeting, end == 0, 2.5 * gap), bent(line, meeting, end == 0, 2.5 * gap)
                pieces.append(line)
                end = -1 - end
            result.append(np.vstack([piece if index % 2 == 0 else piece[::-1] for index, piece in enumerate(pieces)]))
    return result


def hatch(light: np.ndarray, along: np.ndarray, where: np.ndarray, ppm: float, gaps: Tuple[float, float], careful: np.ndarray,
          empty: float) -> List[np.ndarray]:
    """Lines (pixels) along the flow.  gaps: their distance where it is dark and where it ends, mm.  empty: lighter places have none"""
    share = np.clip((light - 12) / (empty - 12), 0, 1)
    gap = (gaps[0] + (gaps[1] - gaps[0]) * share) * ppm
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

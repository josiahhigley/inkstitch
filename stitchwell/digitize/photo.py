# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Photos: turn them into an illustration, a few calm tones with dark lines on top."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import areas, chains, features, flow, strokes, subject
from .color import difference, to_hex
from .faces import Face, hair_of, important, skin_color
from .flat import merge_colors
from .masks import NOTHING, closed, distance_inside, fill_from_neighbours, grow, opened, parts_of
from .picture import Picture, read_picture
from .shapes import Maker

# Everything smaller than some of these pixels is lost in thread anyway
PIXELS_PER_MM = 5.0
# how strongly edges turn into dark lines, and how dark (0...100) an area has to be to be a part of the lines
LINE_STRENGTH, SHADE_STRENGTH, DARK = 9.0, 5.0, 25.0

# A subject which is tiny in the photo doesn't get sharper by making it bigger
LARGEST_ZOOM = 2.5
ROUND_FRAME = "The outline of the subject is not clear, so the picture got a round frame."


# from this difference on two people have their own skin threads
OTHER_SKIN = 10.0
# how much closer a thread which was chosen for a place is to its colors
PREFERRED = 20.0
# mm² of thread: a line of 5 mm, or a dot which is large enough for an eye
SMALLEST_INK = 2.0


@dataclass
class Study:
    """A small copy of the photo and what somebody who draws it would see."""
    ppm: float
    seen: np.ndarray
    # Lab, without texture
    calm: np.ndarray
    # 0...1: where people look
    focus: np.ndarray
    # lightness 0...100, the darkest place of the subject is black and the brightest one white
    light: np.ndarray
    # along the edges
    flow: np.ndarray
    # below 0: dark lines and dark areas
    ink: np.ndarray
    # there is a frame around the subject and not its own outline
    framed: bool


@dataclass
class Tone:
    """A thread which was chosen for a part of a person."""
    # Lab: the thread, and how this part looks in the study
    color: np.ndarray
    seen: np.ndarray
    # pixels of the study
    where: np.ndarray


@dataclass
class People:
    """The skin and the hair of the people somebody took the photo of.  All masks have the size of the study."""
    skins: List[Tone]
    # of the most important person who has some
    hair: Optional[Tone]
    # faces from the forehead to the chin, and everybody's hair
    faces: np.ndarray
    hairs: np.ndarray


def look_at(picture: Picture, path: str, settings: PictureSettings, result: Artwork) -> subject.Subject:
    """Find the subject.  Without its background it gets as big as the whole picture was, and the picture has only this part."""
    found = subject.find(picture, path, settings)
    result.background_removed = found.kind != "all"
    if found.kind == "frame":
        result.notes.append(ROUND_FRAME)
    if found.kind == "cut":
        found = _enlarged(picture, path, settings, found)
        result.width, result.height = picture.width_mm, picture.height_mm
    return found


def _enlarged(picture: Picture, path: str, settings: PictureSettings, found: subject.Subject) -> subject.Subject:
    height, width = picture.size
    rows, columns = np.flatnonzero(found.mask.any(axis=1)), np.flatnonzero(found.mask.any(axis=0))
    margin = picture.pixels(1.0)
    top, bottom = max(rows[0] - margin, 0) / height, min(rows[-1] + 1 + margin, height) / height
    left, right = max(columns[0] - margin, 0) / width, min(columns[-1] + 1 + margin, width) / width
    factor = min(1 / (right - left), 1 / (bottom - top), LARGEST_ZOOM)
    if factor < 1.1:
        return found
    x, y, across, down = 0.0, 0.0, 1.0, 1.0
    if settings.crop and len(settings.crop) == 4:
        x, y, across, down = settings.crop[0], settings.crop[1], settings.crop[2] - settings.crop[0], settings.crop[3] - settings.crop[1]
    closer = read_picture(path, picture.width_mm * (right - left) * factor,
                          [x + left * across, y + top * down, x + right * across, y + bottom * down])
    for name in ("rgb", "lab", "opaque", "pixels_per_mm", "width_mm", "height_mm", "original_size"):
        setattr(picture, name, getattr(closer, name))
    part = np.s_[round(top * height):round(bottom * height), round(left * width):round(right * width)]
    size = (closer.size[1], closer.size[0])
    soft = cv2.GaussianBlur(found.mask[part].astype(np.float32), (0, 0), 0.002 * width)
    bigger = size[0] / (part[1].stop - part[1].start)
    return subject.Subject(cv2.resize(soft, size, interpolation=cv2.INTER_CUBIC) > 0.5, found.kind,
                           cv2.resize(found.interest[part], size, interpolation=cv2.INTER_LINEAR),
                           [face.moved(part[1].start, part[0].start, bigger) for face in found.faces])


def study(picture: Picture, found: subject.Subject) -> Study:
    scale = min(1.0, PIXELS_PER_MM / picture.pixels_per_mm)
    ppm = picture.pixels_per_mm * scale
    size = (round(picture.size[1] * scale), round(picture.size[0] * scale))
    lab = cv2.resize(picture.lab, size, interpolation=cv2.INTER_AREA)
    seen = cv2.resize(found.mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    if not seen.all() and seen.any():
        # the color of the background must not leak into the subject
        inner = seen & (distance_inside(seen) > 0.8 * ppm)
        index = np.arange(seen.size, dtype=np.int32).reshape(seen.shape)
        lab = lab.reshape(-1, 3)[fill_from_neighbours(index, ~(inner if inner.any() else seen))]
    lab = brightened(lab, seen)
    light = lab[..., 0].astype(float)
    low, high = np.percentile(light[seen] if seen.any() else light, (1.5, 98))
    light = (np.clip((light - low) / max(high - low, 20.0), 0, 1) * 100).astype(np.float32)
    along = flow.directions(cv2.GaussianBlur(lab, (0, 0), 0.2 * ppm), 0.6 * ppm)
    focus = _focus(found, size, ppm)
    calm = flow.calm(lab, 0.35 * ppm)
    if found.kind == "frame":
        # what is behind the subject is only a hint
        far = np.clip(1.6 - 2 * focus, 0, 1)[..., None]
        calm += far * (cv2.GaussianBlur(calm, (0, 0), 1.5 * ppm) - calm)
    ink = _ink(light, along, seen, ppm, focus)
    return Study(ppm, seen, calm, focus, light, along, ink, found.kind == "frame")


def people_of(picture: Picture, seen: Study, found: List[Face]) -> People:
    size = seen.seen.shape
    scale = seen.ppm / picture.pixels_per_mm
    natural = cv2.resize(picture.lab, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    result = People([], None, np.zeros(size, dtype=bool), np.zeros(size, dtype=bool))
    for face in important(found, picture.size):
        small = face.moved(0, 0, scale)
        inside = small.oval(size, 1.0, 1.0, 1.05) & seen.seen
        result.faces |= inside
        skin, looks = skin_color(picture.lab, face), skin_color(seen.calm, small)
        if skin is None or looks is None:
            continue
        hair, where = hair_of(natural, small, skin, seen.seen)
        result.hairs |= where
        if hair is not None and where.any() and result.hair is None:
            result.hair = Tone(hair, np.median(seen.calm[where], axis=0), where)
        # a bald head, ears and the neck
        near = small.oval(size, 1.5, 1.45, 2.0) & seen.seen & ~where
        inside = inside | near & (np.linalg.norm((seen.calm - looks) * (0.4, 1.0, 1.0), axis=2) < 13)
        # the same thread for everybody who has nearly the same skin
        alike = [tone for tone in result.skins if float(difference(tone.color, skin)) < OTHER_SKIN]
        if alike:
            alike[0].where |= inside
        elif len(result.skins) < 2:
            result.skins.append(Tone(skin, looks, inside))
    for tone in result.skins:
        tone.where &= ~result.hairs
    return result


def _focus(found: subject.Subject, size: Tuple[int, int], ppm: float) -> np.ndarray:
    """0...1: fewer lines where nobody looks.  A subject without its background gets all of them."""
    if found.kind != "frame":
        return np.ones(size[::-1], dtype=np.float32)
    interest = cv2.GaussianBlur(cv2.resize(found.interest, size, interpolation=cv2.INTER_AREA), (0, 0), 3 * ppm)
    return np.clip(0.25 + 1.8 * interest, 0.25, 1.0)


def _ink(light: np.ndarray, along: np.ndarray, seen: np.ndarray, ppm: float, focus: np.ndarray) -> np.ndarray:
    """Below 0 where somebody would draw with a dark pen: edges and features which are darker than what is around them, and dark areas."""
    finest, fine, middle, coarse = flow.across(light, along, (0.25 * ppm, 0.4 * ppm, 0.6 * ppm, 1.0 * ppm))
    edges = flow.along(LINE_STRENGTH * (finest - fine) + SHADE_STRENGTH * (fine - coarse), along, 0.6 * ppm)
    weight = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 5 * ppm) + 1e-3
    around = cv2.GaussianBlur(light * seen, (0, 0), 5 * ppm) / weight
    # a line in a bright face doesn't have to be as dark as one in dark hair
    return middle + focus * edges - DARK - 0.35 * np.clip(around - 45, 0, 50)


def brightened(lab: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Thread has no light of its own: use the whole range from dark to bright and clear colors."""
    result = lab.copy()
    lightness = lab[..., 0]
    low, middle, high = np.percentile(lightness[seen] if seen.any() else lightness, (1, 50, 99))
    stretch = min(max(78.0 / max(high - low, 20.0), 1.0), 1.6)
    top = min(max(high, 88.0), 97.0)
    lighter = np.clip(top - (high - lightness) * stretch, 0, 100)
    # dark pictures get more light in the middle
    center = np.clip((top - (high - middle) * stretch) / 100, 0.05, 0.95)
    gamma = float(np.clip(np.log(0.55) / np.log(center), 0.6, 1.0))
    result[..., 0] = 100 * (lighter / 100) ** gamma
    result[..., 1:] *= 1.0 + 0.25 * np.clip(np.hypot(lab[..., 1], lab[..., 2]) / 15, 0, 1)[..., None]
    return result


# Inkscape's library lets numpy raise errors for things which are harmless in outlines
@np.errstate(invalid="ignore", divide="ignore")
def convert(picture: Picture, path: str, settings: PictureSettings, fabric: Fabric, limits: areas.Limits, result: Artwork) -> None:
    """Adds the shapes to the result."""
    found = look_at(picture, path, settings, result)
    visible = found.mask
    seen = study(picture, found)
    people = people_of(picture, seen, found.faces)
    portraits = [features.draw(picture, face) for face in important(found.faces, picture.size)]
    portraits = [portrait for portrait in portraits if portrait.lines or portrait.spots]
    if portraits:
        # Eyes, nose and mouth are drawn on purpose, everything else would only be a stain
        seen.ink[people.faces & ~people.hairs] = 100
    colors, labels = find_colors(picture, seen, visible, settings.color_count - 1, people)
    if seen.framed:
        visible = visible & near_subject(labels, found.interest, picture.pixels_per_mm, people.faces.any())
        labels[~visible] = NOTHING
    dark, thin, dots = ink_masks(picture, seen, visible, round(16 + 32 * settings.detail))
    labels, _lost = areas.absorb_specks(labels, colors, limits, picture.pixels_per_mm)
    black = ink_color(seen)
    colors = np.vstack([colors, black])
    labels[dark] = len(colors) - 1
    labels = _without_necks(labels, 0.62 * picture.pixels_per_mm)
    names = [to_hex(color) for color in colors]
    maker = Maker(picture, fabric)
    result.shapes = areas.shapes_of(labels, {}, names, limits, maker)
    for shape in result.shapes:
        if shape.role == "fill":
            # A photo covers everything with thread, so every area is a little looser and the fabric stays soft
            shape.params["row_spacing_mm"] = f"{1.3 * fabric.fill_spacing:.3g}"
            shape.params["max_stitch_length_mm"] = "4"
            shape.params["fill_underlay_row_spacing_mm"] = f"{max(1.5, fabric.underlay_spacing):.3g}"
    lines = chains.connected(_lines_of(portraits, maker) + ink_lines(thin, dots, seen.flow, maker), 2.4,
                             grow(labels == len(colors) - 1, 0.3 * picture.pixels_per_mm), maker)
    drawing = chains.to_shape(chains.worth_a_cut(lines, SMALLEST_INK), names[-1], fabric, on_thread=True)
    result.shapes += [drawing] if drawing else []


def _lines_of(portraits: List[features.Features], maker: Maker) -> List[chains.Line]:
    found = [strokes.to_line(stroke, maker, 0.9) for portrait in portraits for stroke in portrait.lines]
    found += [strokes.spot(spot, maker) for portrait in portraits for spot in portrait.spots]
    return [line for line in found if line is not None]


def near_subject(labels: np.ndarray, interest: np.ndarray, ppm: float, people: bool) -> np.ndarray:
    """The background of a picture with a frame stays empty: whole areas where hardly anybody looks.

    people: it is known where their bodies are, so a dark suit ends there and not at the other end of a dark wall
    """
    interest = cv2.GaussianBlur(interest, (0, 0), 2 * ppm)
    level = (0.2 if people else 0.15) * float(interest.max())
    result = np.zeros(labels.shape, dtype=np.uint8)
    for index in np.unique(labels[labels != NOTHING]):
        for box, part, _area in parts_of(labels == index):
            if float(interest[box][part].mean()) > level:
                result[box][part] = 1
    # a calm edge, and nothing small on its own
    if people:
        result[interest < 0.25 * level] = 0
    soft = cv2.GaussianBlur(result.astype(np.float32), (0, 0), 1.5 * ppm)
    pieces = list(parts_of(soft > 0.5))
    largest = max((area for _box, _part, area in pieces), default=0)
    near = np.zeros(labels.shape, dtype=bool)
    for box, part, area in pieces:
        if area > 0.15 * largest:
            near[box] |= part
    return near if near.any() else labels != NOTHING


def _without_necks(labels: np.ndarray, radius: float) -> np.ndarray:
    """What is too narrow for rows of stitches gets the color of its neighbours, otherwise the fabric would show there."""
    unknown = np.zeros(labels.shape, dtype=bool)
    for index in np.unique(labels[labels != NOTHING]):
        mask = labels == index
        unknown |= mask & ~opened(mask, radius)
    filled = fill_from_neighbours(labels, unknown, labels != NOTHING)
    return np.where(labels == NOTHING, NOTHING, filled).astype(labels.dtype)


def ink_lines(thin: np.ndarray, dots: np.ndarray, along: np.ndarray, maker: Maker, bold: float = 0.9) -> List[chains.Line]:
    """bold: from which width on a line is satin, in smallest widths of satin"""
    found = [strokes.to_line(stroke, maker, bold) for stroke in strokes.trace(thin, along, maker.picture.pixels_per_mm)]
    return [line for line in found if line is not None] + strokes.dots(dots, maker)


def ink_masks(picture: Picture, seen: Study, visible: np.ndarray, most: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dark areas, dark lines and dots.  most: number of separate pieces, every one costs time and a cut thread."""
    ppm = picture.pixels_per_mm
    size = (picture.size[1], picture.size[0])
    ink = cv2.resize(seen.ink, size, interpolation=cv2.INTER_CUBIC) < 0
    # what is left of the background along the outline makes a dotted line
    rim = visible & (distance_inside(np.pad(visible, 2, mode="edge"))[2:-2, 2:-2] < 0.9 * ppm)
    light = cv2.resize(seen.light, size, interpolation=cv2.INTER_LINEAR)
    focus = cv2.resize(seen.focus, size, interpolation=cv2.INTER_LINEAR)
    ink = _best_pieces(closed(ink & visible & ~(rim & (light > DARK)), 0.15 * ppm), light, focus, visible, ppm, most)
    thick = opened(ink, 1.1 * ppm)
    thick = grow(thick, 0.3 * ppm) & ink
    dark, dots = np.zeros(ink.shape, dtype=bool), np.zeros(ink.shape, dtype=bool)
    for box, part, area in parts_of(thick):
        if area > 9 * ppm ** 2:
            dark[box] |= part
    for box, part, area in parts_of(ink & ~dark):
        # an eye has no direction which a line could follow
        if area < 9 * ppm ** 2 and strokes.is_dot(part, area):
            dots[box] |= part
    thin = ink & ~dark & ~dots
    # lines reach a little into the areas, so that they hold together
    return dark, thin | (grow(thin, 0.6 * ppm) & dark), dots


def _best_pieces(ink: np.ndarray, light: np.ndarray, focus: np.ndarray, visible: np.ndarray, ppm: float, most: int) -> np.ndarray:
    """Without the dashes of fur and grass.  Eyes and noses are small too, but they differ much more from what is around them."""
    found = []
    for box, part, area in parts_of(ink, margin=round(1.5 * ppm)):
        near = grow(part, 1.2 * ppm) & ~grow(part, 0.3 * ppm) & visible[box] & ~ink[box]
        contrast = float(light[box][near].mean() - light[box][part].mean()) if near.any() else 30.0
        found.append(((area / ppm ** 2) ** 0.5 * max(contrast, 1.0) / 30 * float(focus[box][part].mean()), box, part))
    result = np.zeros(ink.shape, dtype=bool)
    for score, box, part in sorted(found, key=lambda piece: -piece[0])[:most]:
        if score > 0.75:
            # the smallest dot which can be stitched
            widest = 2 * float(distance_inside(part).max())
            result[box] |= grow(part, min(0.5 * max(0.0, 0.9 * ppm - widest), 0.25 * ppm)) & visible[box]
    return result


def ink_color(seen: Study) -> np.ndarray:
    pixels = seen.calm[(seen.ink < -5) & seen.seen]
    color = np.median(pixels, axis=0) if len(pixels) > 20 else np.array([12.0, 0.0, 0.0])
    color[0] = min(color[0], 16.0)
    color[1:] *= 0.6
    return color


def find_colors(picture: Picture, seen: Study, visible: np.ndarray, count: int, people: People) -> Tuple[np.ndarray, np.ndarray]:
    """The colors (Lab) of the areas below the lines, and which one every visible pixel has."""
    # what the lines cover doesn't need a color
    free = seen.seen & (seen.ink > 3)
    index = np.arange(free.size, dtype=np.int32).reshape(free.shape)
    calm = seen.calm.reshape(-1, 3)[fill_from_neighbours(index, ~free)] if free.any() else seen.calm
    chosen = chosen_tones(people, count)
    known = np.any([tone.where for tone in chosen], axis=0) if chosen else np.zeros(free.shape, dtype=bool)
    others = free & ~known if (free & ~known).any() else seen.seen
    colors = _palette(calm, others, seen.focus, max(count - len(chosen), 1))
    if chosen:
        # not nearly the same thread again, and hands and necks don't get another skin because they are in the light
        colors = colors[[all(float(difference(color, tone.seen, 1.0 if tone is people.hair else 0.4)) > 7 for tone in chosen) for color in colors]]
        colors = np.vstack([[tone.seen for tone in chosen], colors])
    height, width = picture.size
    # the dark side of a face is still skin and not hair
    costs = [np.minimum(difference(calm, color[None, None], 0.6).astype(np.float32), 40) for color in colors]
    for cost, tone in zip(costs, chosen):
        cost -= PREFERRED * tone.where
    small = np.argmin(flow.guided(np.stack(costs, axis=2), calm / 9, 2.2 * seen.ppm), axis=2).astype(np.int16)
    small[~seen.seen] = NOTHING
    small = _without_patches(small, colors, seen.focus, seen.ppm, len(chosen))
    soft = [cv2.resize(cv2.GaussianBlur((small == index).astype(np.float32), (0, 0), 0.4 * seen.ppm), (width, height),
                       interpolation=cv2.INTER_CUBIC) for index in range(len(colors))]
    labels = np.argmax(soft, axis=0).astype(np.int16)
    labels[~visible] = NOTHING
    colors = _clear_colors(colors, calm, small)
    if chosen:
        colors[:len(chosen)] = [tone.color for tone in chosen]
    return colors, labels


def chosen_tones(people: People, count: int) -> List[Tone]:
    """The most important ones.  count: number of threads.  Nearly black hair is drawn with the dark thread."""
    tones = people.skins[:max(count - 1, 1)]
    if people.hair is not None and count > len(tones) and (people.hair.color[0] > 24 or float(np.hypot(*people.hair.color[1:])) > 18):
        tones = tones + [people.hair]
    return tones[:count]


def _without_patches(labels: np.ndarray, colors: np.ndarray, focus: np.ndarray, ppm: float, chosen: int) -> np.ndarray:
    """A tone which hardly differs from what is around it needs a big area, a clear one may be small.

    chosen: this many of the first ones are for people
    """
    result = labels.copy()
    for _round in range(3):
        changed = False
        patches = [(area, index, box, part) for index in range(len(colors)) for box, part, area in parts_of(result == index, 2, diagonal=False)]
        for area, index, box, part in sorted(patches, key=lambda patch: patch[0]):
            around = result[box][grow(part, 1.5) & ~part]
            around = around[around != NOTHING]
            if not len(around):
                continue
            neighbours, counts = np.unique(around, return_counts=True)
            contrast = float(np.average(difference(colors[index][None], colors[neighbours]), weights=counts))
            contrast = max(contrast, 16.0) if index < chosen else contrast
            size = area / ppm ** 2 * min(contrast / 16, 2.5) ** 2 * float(focus[box][part].mean()) ** 2
            # thin stripes along edges are no tone
            if size < 22 or (2 * float(distance_inside(part).max()) < 1.8 * ppm and contrast < 40):
                result[box] = fill_from_neighbours(result[box], part, result[box] != NOTHING)
                changed = True
        if not changed:
            break
    return result


def _clear_colors(colors: np.ndarray, lab: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The average of a white dog is gray.  Light threads get as light as the lighter half of their area, dark ones the other way."""
    result = colors.copy()
    for index, color in enumerate(colors):
        pixels = lab[labels == index]
        if len(pixels) > 20:
            side = np.clip((color[0] - 50) / 30, -1, 1)
            result[index, 0] = np.percentile(pixels[:, 0], 50 + 35 * side)
    middle = float(np.median(lab[labels != NOTHING][:, 0])) if (labels != NOTHING).any() else 50.0
    # white fur is white, also in the shade
    result[:, 0] += 0.045 * np.clip(middle - 62, 0, 12) * np.clip(middle - result[:, 0], 0, 40) * (result[:, 0] > 22)
    # a green meadow is reflected by white fur, but nobody wants a green dog
    chroma = np.hypot(result[:, 1], result[:, 2])
    result[:, 1:] *= np.where(result[:, 0] > 55, np.clip(chroma / 14, 0.2, 1), 1.0)[:, None]
    # thread has a shadow in every stitch, so it looks darker than the photo
    result[:, 0] += 0.2 * np.clip(92 - result[:, 0], 0, 60) * np.clip((result[:, 0] - 25) / 20, 0, 1)
    return result


def find_palette(seen: Study, where: np.ndarray, count: int, lightness: float) -> np.ndarray:
    """lightness: how much it counts that one color is darker than the other"""
    return _palette(seen.calm, where if where.any() else seen.seen, seen.focus, count, lightness)


def _palette(lab: np.ndarray, seen: np.ndarray, focus: np.ndarray, count: int, lightness: float = 0.85) -> np.ndarray:
    """Clusters of the colors, small striking ones count more than big dull ones."""
    pixels = lab[seen].astype(np.float32)
    if len(pixels) < 30:
        return pixels[:1].astype(float)
    # Colors which are found in only a few places would be outvoted by every shade of a big area
    cells = np.round(pixels / (8, 6, 6)).astype(np.int64) + 64
    _cells, index, counts = np.unique((cells[:, 0] * 256 + cells[:, 1]) * 256 + cells[:, 2], return_inverse=True, return_counts=True)
    rare = np.sqrt(np.maximum(counts, 0.002 * len(pixels)))
    weights = focus[seen].astype(float) ** 2
    share = (rare / counts)[index.ravel()] * weights
    random = np.random.default_rng(1)
    sample = pixels[random.choice(len(pixels), min(len(pixels), 9000), p=share / share.sum())]
    cv2.setRNGSeed(1)
    _error, _index, centers = cv2.kmeans(sample, min(24, len(sample)), np.empty(0, dtype=np.int32),
                                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.3), 2, cv2.KMEANS_PP_CENTERS)
    nearest = np.argmin([np.linalg.norm(pixels - center, axis=1) for center in centers], axis=0)
    amounts = np.bincount(nearest, weights=weights, minlength=len(centers))
    means = np.stack([np.bincount(nearest, weights=weights * pixels[:, channel], minlength=len(centers)) for channel in range(3)], axis=1)
    used = amounts > 0
    return merge_colors(means[used] / amounts[used, None], amounts[used], count, same=8.0, lightness=lightness)

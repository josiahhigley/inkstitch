# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Photos: turn them into a poster, a few calm tones in large shapes with the eyes, the nose and the mouth on top."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import areas, chains, features, flow, strokes, subject
from .color import difference, norm, to_hex, to_lab
from .faces import Face, hair_of, important, maybe_animals, skin_color
from .flat import merge_colors
from .masks import NOTHING, closed, components, distance_inside, fill_from_neighbours, grow, opened, parts_of
from .picture import HIGHEST, Picture, read_picture
from .shapes import Maker

# Everything smaller than some of these pixels is lost in thread anyway
PIXELS_PER_MM = 5.0
# how strongly edges turn into dark lines, and how dark (0...100) an area has to be to be a part of the lines
LINE_STRENGTH, SHADE_STRENGTH, DARK = 9.0, 5.0, 25.0

ROUND_FRAME = "The outline of the subject is not clear, so the picture got a round frame."

# Empty edge around a subject without its background, as a share of the width: every size has to show the same part of the photo, or its
# animals get other faces.  Only in tiny designs a line needs more room than that (mm).
NARROW_MARGIN, ROOM_FOR_A_LINE = 0.01, 0.5

# from this difference on two people have their own skin threads
OTHER_SKIN = 10.0
# how much closer a thread which was chosen for a place is to its colors
PREFERRED = 20.0
# a shape needs so many mm² (second row) if its color differs this much (first row) from what is around it
WORTH_IT = (8.0, 20.0, 45.0), (150.0, 60.0, 12.0)
# and this share of the subject, or it isn't worth to look different
SHARE_WORTH_IT = (8.0, 20.0, 35.0), (0.03, 0.02, 0.0)
# how far tones flow into each other where there is no clear edge, mm
SMOOTH = 2.0
# how round the shapes get, mm
ROUNDER = 0.5, 0.9
# lines of a face which are closer than this (mm) are connected.  More would look like a scar.
CONNECT = 0.3
# half of the width of the narrowest shapes, mm
NARROW = 0.9
# a thread which is darker than this can draw eyes and mouths
INK = 34.0
# Lab.  Eyes which are more red than this look evil.  A thread with less than this share of the subject has no other use.
REDDEST, RARE = 11.0, 0.04
# Lab
WHITE = np.array([96.0, 0.0, 1.0])
# mm², of an eye or a mouth
SMALLEST_WHITE = 4.0


@dataclass
class Study:
    """A small copy of the photo and what somebody who draws it would see."""
    ppm: float
    seen: np.ndarray
    # Lab, without texture
    calm: np.ndarray
    # 0...1: where people look
    focus: np.ndarray
    # see full_range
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
    shadow: bool = False


@dataclass
class People:
    """The skin and the hair of the people somebody took the photo of.  All masks have the size of the study."""
    skins: List[Tone]
    # of the most important person who has some
    hair: Optional[Tone]
    # faces from the forehead to the chin, and everybody's hair
    faces: np.ndarray
    hairs: np.ndarray
    # around the face of the one with the hair, but not below the chin
    head: np.ndarray


def look_at(picture: Picture, path: str, settings: PictureSettings, result: Artwork) -> subject.Subject:
    """Find the subject.  Without its background it gets as big as the whole picture was, and the picture has only this part."""
    found = subject.find(picture, path, settings)
    result.background_removed = found.kind != "all"
    if found.kind == "frame":
        result.notes.append(ROUND_FRAME)
    if found.kind == "cut":
        found = _enlarged(picture, path, found)
        result.width, result.height = picture.width_mm, picture.height_mm
    picture.heads = found.faces
    return found


def _enlarged(picture: Picture, path: str, found: subject.Subject) -> subject.Subject:
    """The picture again, but only the subject with a narrow margin, and as large that the subject is as wide as the whole picture was."""
    mask = found.close if found.close is not None else found.mask
    height, width = mask.shape
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    margin = max(NARROW_MARGIN, ROOM_FOR_A_LINE / picture.width_mm) * width
    # the picture can have an empty edge around it which isn't in the file
    x, y = picture.region[:2]
    across, down = picture.region[2] - x, picture.region[3] - y
    top, bottom = max((rows[0] - margin) / height, 0, -y / down), min((rows[-1] + 1 + margin) / height, 1, (1 - y) / down)
    left, right = max((columns[0] - margin) / width, 0, -x / across), min((columns[-1] + 1 + margin) / width, 1, (1 - x) / across)
    factor = min(width / (columns[-1] + 1 - columns[0]), HIGHEST / picture.height_mm * height / (rows[-1] + 1 - rows[0]))
    if factor < 1.02 and bottom - top > 0.98:
        return found
    closer = read_picture(path, picture.width_mm * (right - left) * factor,
                          [x + left * across, y + top * down, x + right * across, y + bottom * down], picture)

    def part_of(image: np.ndarray, size: Tuple[int, ...], way: int = cv2.INTER_CUBIC) -> np.ndarray:
        """The same part of a mask, as large as the new picture."""
        rows, columns = image.shape
        box = np.s_[round(top * rows):round(bottom * rows), round(left * columns):round(right * columns)]
        return cv2.resize(image[box].astype(np.float32), (size[1], size[0]), interpolation=way)

    def without_stairs(image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image.astype(np.float32), (0, 0), 0.002 * image.shape[1])

    bigger = closer.size[1] / ((right - left) * picture.size[1])
    interest = part_of(found.interest, closer.size, cv2.INTER_LINEAR)
    result = subject.Subject(part_of(without_stairs(found.mask), closer.size) > 0.5, found.kind, interest,
                             [face.moved(left * picture.size[1], top * picture.size[0], bigger) for face in found.faces],
                             part_of(without_stairs(mask), closer.close_look.shape[:2]) > 0.5)
    for name in ("rgb", "lab", "opaque", "pixels_per_mm", "width_mm", "height_mm", "original_size", "region", "look"):
        setattr(picture, name, getattr(closer, name))
    return result


def study(picture: Picture, found: subject.Subject) -> Study:
    scale = min(1.0, PIXELS_PER_MM / picture.pixels_per_mm)
    ppm = picture.pixels_per_mm * scale
    size = (round(picture.size[1] * scale), round(picture.size[0] * scale))
    lab = cv2.resize(picture.lab, size, interpolation=cv2.INTER_AREA)
    seen = cv2.resize(found.mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    lab = brightened(_without_background(lab, seen, 0.8 * ppm), seen)
    light = full_range(lab, seen)
    along = flow.directions(cv2.GaussianBlur(lab, (0, 0), 0.2 * ppm), 0.6 * ppm)
    focus = _focus(found, size, ppm)
    calm = flow.calm(lab, 0.35 * ppm)
    if found.kind == "frame":
        # what is behind the subject is only a hint
        far = np.clip(1.6 - 2 * focus, 0, 1)[..., None]
        calm += far * (cv2.GaussianBlur(calm, (0, 0), 1.5 * ppm) - calm)
    ink = _ink(light, along, seen, ppm, focus)
    return Study(ppm, seen, calm, focus, light, along, ink, found.kind == "frame")


def _without_background(lab: np.ndarray, seen: np.ndarray, edge: float) -> np.ndarray:
    """Its color must not leak into the subject.  edge: how many pixels inside of it are mixed with it"""
    if seen.all() or not seen.any():
        return lab
    inner = seen & (distance_inside(seen) > edge)
    index = np.arange(seen.size, dtype=np.int32).reshape(seen.shape)
    return np.asarray(lab.reshape(-1, 3)[fill_from_neighbours(index, ~(inner if inner.any() else seen))])


def pets_of(picture: Picture, found: subject.Subject) -> features.Features:
    """Eyes and noses of animals.  Every size of the design looks at the same pixels, or a larger one gets another face."""
    rgb, scale = picture.close_look, picture.close_scale
    mask = found.close if found.close is not None else np.ones(rgb.shape[:2], dtype=bool)
    light = full_range(brightened(_without_background(to_lab(rgb), mask, 0.008 * max(mask.shape)), mask), mask)
    more = maybe_animals(rgb, mask)
    animals = more + [face.moved(0, 0, scale) for face in found.faces if not face.person]
    result = features.draw_pet(light, mask, animals, picture.pixels_per_mm * scale).enlarged(1 / scale)
    picture.heads, picture.pets = found.faces + [face.moved(0, 0, 1 / scale) for face in more], result.pets
    return result


def full_range(lab: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Lightness 0...100, the darkest place of the subject is black and the brightest one white."""
    light = lab[..., 0].astype(float)
    low, high = np.percentile(light[seen] if seen.any() else light, (1.5, 98))
    return np.asarray(np.clip((light - low) / max(high - low, 20.0), 0, 1) * 100, dtype=np.float32)


def people_of(picture: Picture, seen: Study, found: List[Face]) -> People:
    size = seen.seen.shape
    scale = seen.ppm / picture.pixels_per_mm
    natural = cv2.resize(picture.lab, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    result = People([], None, *(np.zeros(size, dtype=bool) for _mask in range(3)))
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
            result.head = small.oval(size, 2.0, 1.9, 0.9) & seen.seen & ~inside
        # a bald head, ears and the neck
        near = small.oval(size, 1.5, 1.45, 2.0) & seen.seen & ~where
        skinny = inside | near & (norm((seen.calm - looks) * (0.4, 1.0, 1.0)) < 13)
        inside = _touching(skinny, inside)
        # the same thread for everybody who has nearly the same skin
        alike = [tone for tone in result.skins if float(difference(tone.color, skin)) < OTHER_SKIN]
        if alike:
            alike[0].where |= inside
        elif len(result.skins) < 2:
            result.skins.append(Tone(skin, looks, inside))
    for tone in result.skins:
        tone.where &= ~result.hairs
    return result


def _touching(mask: np.ndarray, core: np.ndarray) -> np.ndarray:
    """The parts of the mask which reach into the core."""
    _count, parts, _stats = components(mask)
    return np.isin(parts, np.unique(parts[mask & core])) & mask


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
    portraits = _portraits(picture, found)
    white = settings.color_count > 4 and _needs_white(picture, portraits)
    colors, labels = find_colors(picture, seen, visible, settings.color_count, people, white, bool(portraits))
    if seen.framed:
        labels[~near_subject(labels, found.interest, picture.pixels_per_mm, bool(people.faces.any()))] = NOTHING
    labels, _lost = areas.absorb_specks(labels, colors, limits, picture.pixels_per_mm)
    brightest = int(np.argmax(colors[:, 0] - np.hypot(colors[:, 1], colors[:, 2])))
    if white:
        labels[_white_of(portraits, labels.shape) & (labels != NOTHING)] = brightest
    names = [to_hex(color) for color in colors]
    maker = Maker(picture, fabric)
    # the white of the eyes comes last, like lines, so that it lies on the skin and not the other way round
    last = {brightest: np.zeros(labels.shape, dtype=bool)} if white else {}
    result.shapes = areas.shapes_of(labels, last, names, limits, maker)
    for shape in result.shapes:
        if shape.role == "fill":
            # A photo covers everything with thread, so every area is a little looser and the fabric stays soft
            shape.params["row_spacing_mm"] = f"{1.3 * fabric.fill_spacing:.3g}"
            shape.params["max_stitch_length_mm"] = "4"
            shape.params["fill_underlay_row_spacing_mm"] = f"{max(1.5, fabric.underlay_spacing):.3g}"
    ink = int(np.argmin(colors[:, 0]))
    beards = [line for portrait in portraits for stroke in portrait.beard for line in [strokes.to_line(stroke, maker, 0.9)] if line is not None]
    hair = int(np.argmin(difference(colors, people.hair.color))) if people.hair is not None else ink
    beard = chains.to_shape(chains.connected(beards, CONNECT, labels == hair, maker), names[hair], fabric, on_thread=True)
    if beard:
        result.shapes.append(beard)
    lines = chains.connected(_lines_of(portraits, maker), CONNECT, labels == ink, maker)
    drawing = chains.to_shape(lines, names[ink], fabric, on_thread=True)
    if drawing:
        # a thread from the brow to the lid would be seen
        drawing.params["min_jump_stitch_length_mm"] = "1"
        result.shapes.append(drawing)


def _portraits(picture: Picture, found: subject.Subject) -> List[features.Features]:
    result = [features.draw(picture, face) for face in important(found.faces, picture.size)] or [pets_of(picture, found)]
    return [portrait for portrait in result if portrait.lines or portrait.spots]


def _needs_white(picture: Picture, portraits: List[features.Features]) -> bool:
    """A smile without teeth looks strange, but in a small face there is no room for them."""
    areas = [cv2.contourArea(polygon.astype(np.float32)) for portrait in portraits for polygon in portrait.white]
    return max(areas, default=0.0) > SMALLEST_WHITE * picture.pixels_per_mm ** 2


def _white_of(portraits: List[features.Features], size: Tuple[int, ...]) -> np.ndarray:
    mask = np.zeros(size, dtype=np.uint8)
    for portrait in portraits:
        cv2.fillPoly(mask, [polygon.round().astype(np.int32) for polygon in portrait.white], 1)
    return mask > 0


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


def ink_color(seen: Study) -> np.ndarray:
    pixels = seen.calm[(seen.ink < -5) & seen.seen]
    color = np.median(pixels, axis=0) if len(pixels) > 20 else np.array([12.0, 0.0, 0.0])
    color[0] = min(color[0], 16.0)
    color[1:] *= 0.6
    return color


def _colors_to_find(calm: np.ndarray, seen: Study, chosen: List[Tone], count: int, white: bool) -> Tuple[List[Tone], np.ndarray]:
    """The tones of people there is a thread for, and how all colors look in the photo: these ones first, then clothes and everything else."""
    known = np.any([tone.where for tone in chosen], axis=0) if chosen else np.zeros(seen.seen.shape, dtype=bool)
    others = seen.seen & ~known
    room = count - len(chosen)
    colors: np.ndarray = np.zeros((0, 3))
    if room > 0 and others.sum() > 0.03 * seen.seen.sum():
        for more in range(4):
            found = _palette(calm, others, seen.focus, room + more, same=11.0)
            # not nearly the same thread again
            colors = found[[all(float(difference(color, tone.seen, 0.7)) > 9 for tone in chosen) for color in found]][:room]
            if len(colors) == room or len(found) < room + more:
                break
    needed: List[np.ndarray] = []
    # the least important ones make room for them, and one of these can be the only dark one
    for _round in range(3):
        kept = colors[:max(room - len(needed), 0)]
        threads = np.vstack([*(tone.color[None] for tone in chosen), kept])
        lacks_white = white and (threads[:, 0] - np.hypot(threads[:, 1], threads[:, 2])).max(initial=0) < 70
        needed = [WHITE] * bool(lacks_white) + [ink_color(seen)] * bool(threads[:, 0].min(initial=100) > INK)
    others_and_needed = [*kept, *needed]
    chosen = chosen[:max(count - len(others_and_needed), 0)]
    return chosen, np.array([*(tone.seen for tone in chosen), *others_and_needed])


def find_colors(picture: Picture, seen: Study, visible: np.ndarray, count: int, people: People, white: bool = False,
                eyes: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """The threads (Lab) and which one every visible pixel of the picture has.

    white: one of them has to be bright enough for teeth, eyes: one has to be dark enough for eyes and mouths
    """
    calm = flow.calm(seen.calm, 0.7 * seen.ppm, 2, 14.0)
    chosen = _tones_of_people(people, calm, seen.ppm, count)
    chosen, colors = _colors_to_find(calm, seen, chosen, count, white)
    # the dark side of a face is still skin and not hair
    costs = [np.minimum(difference(calm, color[None, None], 0.8).astype(np.float32), 40) for color in colors]
    for cost, tone in zip(costs, chosen):
        cost -= PREFERRED * tone.where
        # somewhere else it would be a stain.  Hands have the color of the face, but no shadows.
        cost += (PREFERRED if tone.shadow else 6.0) * ~grow(tone.where, 0.5 * seen.ppm)
    small = np.argmin(flow.guided(np.stack(costs, axis=2), calm / 9, SMOOTH * seen.ppm, noise=1.0), axis=2).astype(np.int16)
    small[~seen.seen] = NOTHING
    for sigma in ROUNDER:
        small = _without_necks(_rounded(small, len(colors), sigma * seen.ppm), NARROW * seen.ppm)
        small = _without_patches(small, colors, seen.ppm, len(chosen))
    if not chosen and not seen.framed:
        colors = _with_shade(small, colors, calm, seen.ppm, count)
    height, width = picture.size
    soft = [cv2.resize(share, (width, height), interpolation=cv2.INTER_CUBIC) for share in _shares(small, len(colors), 0.3 * seen.ppm)]
    labels = np.argmax(soft, axis=0).astype(np.int16)
    labels[~visible] = NOTHING
    natural = cv2.resize(picture.lab, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    threads = _clear_colors(colors, calm, small, natural)
    if chosen:
        threads[:len(chosen)] = [tone.color for tone in chosen]
    elif not seen.framed:
        threads = _warm_shadows(threads, np.bincount(small[small != NOTHING], minlength=len(threads)))
    darkest = int(np.argmin(colors[:, 0]))
    if eyes and threads[:, 0].min() > INK:
        # few places of a pale animal are really dark, and their average isn't
        threads[darkest] = colors[darkest]
    ink = int(np.argmin(threads[:, 0]))
    if eyes and (small == ink).mean() < RARE * (small != NOTHING).mean():
        # it is only for eyes and mouths, but took its color from the shadows of something red
        threads[ink, 1:] *= min(REDDEST / max(threads[ink, 1], REDDEST), 1.0)
    return threads, labels


def _warm_shadows(threads: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """In the shade golden fur looks olive because of the grass around it, but on fabric it would look dirty."""
    chroma = np.hypot(threads[:, 1], threads[:, 2])
    main = threads[int(np.argmax(areas * chroma)), 1:].copy()
    # only what has nearly the same hue
    alike = threads[:, 1:] @ main > 0.6 * chroma * np.hypot(*main)
    shade = alike & (chroma < 28) & (threads[:, 0] > 25) & (threads[:, 0] < 60)
    if np.hypot(*main) > 18 and main[1] > abs(main[0]):
        threads[shade, 1:] = 1.25 * chroma[shade, None] * main / np.hypot(*main)
    return threads


def _with_shade(labels: np.ndarray, colors: np.ndarray, calm: np.ndarray, ppm: float, count: int) -> np.ndarray:
    """If nearly everything has the same color, it gets a side in the shade.  Changes the labels and returns the colors with this one."""
    areas = np.bincount(labels[labels != NOTHING], minlength=len(colors))
    main = int(np.argmax(areas))
    unused = np.flatnonzero((areas == 0) & (colors[:, 0] > INK))
    if areas[main] < 0.7 * areas.sum() or (len(colors) >= count and not len(unused)):
        return colors
    where = labels == main
    shadow = _shadow_of(calm[..., 0], where, ppm)
    if shadow is None:
        return colors
    index = int(unused[0]) if len(colors) >= count else len(colors)
    colors = np.vstack([colors, np.zeros((1, 3))]) if index == len(colors) else colors.copy()
    labels[shadow] = index
    colors[index], colors[main] = np.median(calm[shadow], axis=0), np.median(calm[where & ~shadow], axis=0)
    return colors


def _tones_of_people(people: People, calm: np.ndarray, ppm: float, count: int) -> List[Tone]:
    """Skin with its shadow, and hair.  count: number of threads"""
    result: List[Tone] = []
    for tone in people.skins[:max(count - 2, 1)]:
        # In a dark room everybody looks darker, and thread has a shadow in every stitch
        light = 0.5 * max(float(tone.seen[0] - tone.color[0]), 0)
        color = (tone.color + (light, 0, 0)) * (1, *[min(1 + light / tone.color[0], 1.3)] * 2)
        shadow = None if result or count < 5 else _shadow_of(calm[..., 0], tone.where, ppm)
        if shadow is None:
            result.append(Tone(color, tone.seen, tone.where))
            continue
        bright, dark = tone.where & ~shadow, shadow
        darker = color + (-9.0 if color[0] > 45 else -7.0, 1.5, 2.5)
        result += [Tone(color, np.median(calm[bright], axis=0), bright), Tone(darker, np.median(calm[dark], axis=0), dark, shadow=True)]
    if people.hair is not None and len(result) < count:
        looks = np.median(calm[people.hair.where], axis=0)
        # it is still hair where the light is reflected and where it is in the shade
        alike = people.head & (norm((calm - looks)[..., 1:]) < 16) & (calm[..., 0] < looks[0] + 32)
        where = _touching(closed(opened(people.hair.where | alike, ppm), 2 * ppm), people.hair.where)
        result.append(Tone(people.hair.color, looks, where & ~np.any([tone.where for tone in result], axis=0) if result else where))
    return result


def _shadow_of(light: np.ndarray, where: np.ndarray, ppm: float) -> Optional[np.ndarray]:
    """The side of the face where the light doesn't come from.  None if the light comes from the front."""
    if where.sum() < 150 * ppm ** 2:
        return None
    soft = _blurred_inside(light, where, max(1.5 * ppm, 0.07 * float(np.sqrt(where.sum()))))
    level, _mask = cv2.threshold(np.clip(soft[where] * 2.55, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = opened(where & (soft < level / 2.55), 2 * ppm)
    # no bruises
    for box, part, area in parts_of(dark):
        if area < 0.12 * where.sum():
            dark[box] &= ~part
    bright = where & ~dark
    if not 0.08 < dark.sum() / where.sum() < 0.7 or np.median(light[bright]) - np.median(light[dark]) < 9:
        return None
    return dark


def _blurred_inside(values: np.ndarray, where: np.ndarray, sigma: float) -> np.ndarray:
    """What is outside doesn't count."""
    weight = cv2.GaussianBlur(where.astype(np.float32), (0, 0), sigma) + 1e-4
    result: np.ndarray = cv2.GaussianBlur(values.astype(np.float32) * where, (0, 0), sigma) / weight
    return result


def _shares(labels: np.ndarray, count: int, sigma: float) -> List[np.ndarray]:
    """For each color how much of the surroundings of a pixel it has."""
    return [_blurred_inside(labels == index, labels != NOTHING, sigma) for index in range(count)]


def _rounded(labels: np.ndarray, count: int, sigma: float) -> np.ndarray:
    result = np.argmax(_shares(labels, count, sigma), axis=0).astype(labels.dtype)
    result[labels == NOTHING] = NOTHING
    return result


def chosen_tones(people: People, count: int) -> List[Tone]:
    """The most important ones.  count: number of threads.  Nearly black hair is drawn with the dark thread."""
    tones = people.skins[:max(count - 1, 1)]
    if people.hair is not None and count > len(tones) and (people.hair.color[0] > 24 or float(np.hypot(*people.hair.color[1:])) > 18):
        tones = tones + [people.hair]
    return tones[:count]


def _without_patches(labels: np.ndarray, colors: np.ndarray, ppm: float, chosen: int) -> np.ndarray:
    """A tone which hardly differs from what is around it needs a big area, a clear one may be small.

    chosen: this many of the first ones are skin and hair, and spots on them would look like dirt
    """
    result = labels.copy()
    total = int((labels != NOTHING).sum())
    for _round in range(3):
        changed = False
        patches = [(area, index, box, part) for index in range(len(colors)) for box, part, area in parts_of(result == index, 2, diagonal=False)]
        for area, index, box, part in sorted(patches, key=lambda patch: patch[0]):
            around = result[box][grow(part, 1.5) & ~part]
            around = around[around != NOTHING]
            if not len(around):
                continue
            neighbours, counts = np.unique(around, return_counts=True)
            # another color is a thing, only darker or brighter is a shadow or a reflection
            contrast = float(np.average(difference(colors[index][None], colors[neighbours], 0.5), weights=counts))
            on_person = index >= chosen > neighbours[counts.argmax()] and counts.max() > 0.8 * counts.sum()
            smallest = max(np.interp(contrast, *WORTH_IT) * ppm ** 2 * (8 if on_person else 1), np.interp(contrast, *SHARE_WORTH_IT) * total)
            if area < smallest:
                result[box] = fill_from_neighbours(result[box], part, result[box] != NOTHING)
                changed = True
        if not changed:
            break
    return result


def _clear_colors(colors: np.ndarray, lab: np.ndarray, labels: np.ndarray, natural: np.ndarray) -> np.ndarray:
    """The average of a white dog is gray.  Light threads get as light as the lighter half of their area, dark ones the other way.

    natural: the photo before it was made brighter
    """
    result = colors.copy()
    # 1: gray and pale, 0: red, blue and other clear colors.  They would turn into pink or brown.
    pale = np.clip(1.6 - np.hypot(result[:, 1], result[:, 2]) / 32, 0, 1)
    # but yellow turns into olive if it is dark
    pale = np.maximum(pale, np.clip((result[:, 0] - 55) / 15, 0, 1) * (result[:, 2] > np.maximum(55, 2.5 * np.abs(result[:, 1]))))
    for index, color in enumerate(colors):
        where = labels == index
        if where.sum() > 20:
            side = np.clip((color[0] - 50) / 30, -1, 1) * pale[index]
            result[index, 0] = np.percentile(lab[where][:, 0], 50 + 35 * side)
            result[index, 0] -= 0.6 * (1 - pale[index]) * max(result[index, 0] - float(np.median(natural[where][:, 0])), 0)
    middle = float(np.median(lab[labels != NOTHING][:, 0])) if (labels != NOTHING).any() else 50.0
    # white fur is white, also in the shade
    result[:, 0] += 0.045 * np.clip(middle - 62, 0, 12) * np.clip(middle - result[:, 0], 0, 40) * (result[:, 0] > 22) * pale
    # a green meadow is reflected by white fur, but nobody wants a green dog
    chroma = np.hypot(result[:, 1], result[:, 2])
    result[:, 1:] *= np.where(result[:, 0] > 55, np.clip(chroma / 14, 0.2, 1), 1.0)[:, None]
    # thread has a shadow in every stitch, so it looks darker than the photo
    result[:, 0] += 0.2 * np.clip(92 - result[:, 0], 0, 60) * np.clip((result[:, 0] - 25) / 20, 0, 1) * pale
    return result


def find_palette(seen: Study, where: np.ndarray, count: int, lightness: float) -> np.ndarray:
    """lightness: how much it counts that one color is darker than the other"""
    return _palette(seen.calm, where if where.any() else seen.seen, seen.focus, count, lightness)


def _palette(lab: np.ndarray, seen: np.ndarray, focus: np.ndarray, count: int, lightness: float = 0.85, same: float = 8.0) -> np.ndarray:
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
    return merge_colors(means[used] / amounts[used, None], amounts[used], count, same=same, lightness=lightness)

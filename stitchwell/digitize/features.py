# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Eyes, eyebrows, nose, mouth and chin of a person as a few calm lines, like in a portrait drawn with a pen.

It is known where they are, so each of them is one line along the darkest places nearby.  Lines which are found by looking for edges
fall to pieces in such small places, and one eye would look different from the other one.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from .color import norm
from .curves import lengths, smooth_values
from .faces import Face
from .masks import distance_inside
from .picture import Picture
from .strokes import Stroke

# samples for the distance between the eyes
SHARPNESS = 80
# the part of the picture around the eyes which is looked at, in distances between the eyes: left, top, right, bottom
VIEW = -1.6, -1.3, 1.6, 2.2
# a distance between the eyes (mm) which has room for two lids and lips, and one which only has room for dots and a line
LARGE, SMALL = 12.0, 3.0
# from this distance between the eyes on (mm) there is room for two lips
OPEN_MOUTH = 8.0
# how far the middle of a lip can be below the corners of the mouth, in distances between the eyes
ARCHES = np.arange(-0.14, 0.66, 0.02)
# how much brighter teeth are than the lips, compared with the contrast of the face
TEETH = 0.205
# A mouth without teeth is only open if it has less than this share of the lightness of the skin, and a clear edge.  Lips are darker too.
DARK_MOUTH = 0.5, 0.4
# How much color hair in a face has, compared with the skin.  A gray beard has nearly none.
HAIRY, GRAY = 0.68, 0.45
# in a photo without colors it isn't known
PALE_SKIN = 12.0
# below this share of their usual distance the eyes are seen from the side
PROFILE = 0.6
# radius of the eyes and noses of animals in a picture of 300 pixels
SPOT_SIZES = (2.5, 3.5, 5.0, 7.0, 10.0, 14.0)
# what a pair of eyes needs, and how much darker (0...100) a single one is than what is around it
SURE_PET, CLEAR_EYE = 100.0, 35.0
# Two dark patches of a fur can look like eyes, but there is no nose below them, so without one the eyes have to be much clearer.
# The nose isn't further away from the middle than this (distances between the eyes).
NO_NOSE, ASIDE = 15.0, 0.5
# What is closer to the outline than this (in sizes of the spot) is the nose of an animal seen from the side and not its second eye
AT_THE_EDGE = 1.7
# such a spot is an eye if it is hardly lower or higher than the other one (share of the distance)
LEVEL = 0.2
# how much darker the eye and the nose of such an animal have to be than what is around them
SURE_SIDE = 20.0
# an animal whose eyes are closer together than this (% of the picture) can't be recognized
TINY_FACE = 3.0
# radius of the eyes in distances between them
EYE_SIZES = (0.06, 0.08, 0.1, 0.12, 0.14, 0.17, 0.2)
# mm
LARGEST_PUPIL, LARGEST_EYE = 3.0, 4.0
# where the edge of a bright eye can be, in sizes of its pupil
IRIS = (1.2, 1.4, 1.6, 1.8, 2.0, 2.3, 2.6)


@dataclass
class Spot:
    """Something dark and round."""
    middle: np.ndarray
    radius: float
    # how much darker it is than what is around it, 0...100
    contrast: float

    def enlarged(self, factor: float) -> "Spot":
        return Spot((self.middle + 0.5) * factor - 0.5, self.radius * factor, self.contrast)


@dataclass
class PetFace:
    # one if the animal is seen from the side
    eyes: List[Spot]
    nose: Optional[Spot]
    score: float

    @property
    def middle(self) -> np.ndarray:
        result: np.ndarray = np.mean([eye.middle for eye in self.eyes], axis=0)
        return result

    @property
    def size(self) -> float:
        """From one eye to the other one, or to the nose."""
        other = self.eyes[-1] if len(self.eyes) > 1 else self.nose
        return float(np.hypot(*(other.middle - self.eyes[0].middle))) if other is not None else 0.0

    def enlarged(self, factor: float) -> "PetFace":
        return PetFace([eye.enlarged(factor) for eye in self.eyes], self.nose.enlarged(factor) if self.nose else None, self.score)


@dataclass
class Features:
    """All coordinates are pixels of the picture."""
    lines: List[Stroke] = field(default_factory=list)
    # outlines of the pupils
    spots: List[np.ndarray] = field(default_factory=list)
    # the line of the chin from ear to ear
    chin: List[Stroke] = field(default_factory=list)
    # outlines of what is white in every face: around the pupils, and teeth
    white: List[np.ndarray] = field(default_factory=list)
    # tufts of a gray or white beard, which have the color of the hair
    beard: List[Stroke] = field(default_factory=list)
    pets: List[PetFace] = field(default_factory=list)

    def enlarged(self, factor: float) -> "Features":
        """For a picture with so many times the pixels."""
        def places(points: np.ndarray) -> np.ndarray:
            return (points + 0.5) * factor - 0.5

        def strokes(lines: List[Stroke]) -> List[Stroke]:
            return [Stroke(places(line.points), line.widths * factor) for line in lines]

        return Features(strokes(self.lines), [places(spot) for spot in self.spots], strokes(self.chin), [places(area) for area in self.white],
                        strokes(self.beard), [pet.enlarged(factor) for pet in self.pets])


class _Portrait:
    """A face as if the head was upright.  Coordinates are distances between the eyes, 0 is the middle between them, v points down."""

    def __init__(self, picture: Picture, face: Face) -> None:
        eyes = face.points[:2]
        across = eyes[1] - eyes[0]
        apart = float(np.hypot(*across))
        # somebody who looks to the side has eyes which are closer together, but the same size of a head
        self.size = max(apart, 0.3 * face.height)
        right = across / max(apart, 1e-6) if apart > 0.12 * face.height else np.array([1.0, 0.0])
        self.axes = np.stack([right, [-right[1], right[0]]]) * self.size
        self.middle = eyes.mean(axis=0)
        self.points = self.to_portrait(face.points)
        self.millimeters = self.size / picture.pixels_per_mm
        # 1: seen from the front
        self.frontal = float(np.clip(apart / self.size, 0.45, 1.0))
        left, top, right_end, bottom = VIEW
        self.u = np.arange(left, right_end, 1 / SHARPNESS)
        self.v = np.arange(top, bottom, 1 / SHARPNESS)
        places = self.to_picture(np.stack(np.meshgrid(self.u, self.v), axis=2).reshape(-1, 2)).astype(np.float32)
        places = places.reshape(len(self.v), len(self.u), 2)
        soft = cv2.GaussianBlur(picture.lab, (0, 0), max(0.4, 0.012 * self.size))
        lab = cv2.remap(soft, places[..., 0], places[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self.light = lab[..., 0]
        self.chroma = np.hypot(lab[..., 1], lab[..., 2])
        # high for teeth: skin and lips are never as bright without a color
        self.white = self.light - self.chroma
        inner = self.light[self.rows(-0.5, 1.3), self.columns(-0.6, 0.6)]
        low, high = np.percentile(np.asarray(inner, dtype=float), (5, 90))
        self.contrast = max(float(high - low), 12.0)

    def to_portrait(self, points: np.ndarray) -> np.ndarray:
        result: np.ndarray = (np.asarray(points, dtype=float) - self.middle) @ self.axes.T / self.size ** 2
        return result

    def to_picture(self, points: np.ndarray) -> np.ndarray:
        result: np.ndarray = self.middle + np.asarray(points, dtype=float) @ self.axes
        return result

    def rows(self, first: float, last: float) -> slice:
        return slice(*np.clip(np.round((np.array([first, last]) - VIEW[1]) * SHARPNESS).astype(int), 0, len(self.v)))

    def columns(self, first: float, last: float) -> slice:
        return slice(*np.clip(np.round((np.array([first, last]) - VIEW[0]) * SHARPNESS).astype(int), 0, len(self.u)))

    def usual(self, top: float, bottom: float, left: float, right: float) -> np.ndarray:
        """Lightness and strength of the color in a part of the face."""
        parts = (image[self.rows(top, bottom), self.columns(left, right)] for image in (self.light, self.chroma))
        return np.array([float(np.median(np.asarray(part, dtype=float))) if part.size else np.inf for part in parts])

    def darkness(self, fine: float, coarse: float) -> np.ndarray:
        """Above 0: darker than what is around it."""
        small, wide = (cv2.GaussianBlur(self.light, (0, 0), size * SHARPNESS) for size in (fine, coarse))
        return (wide - small) / self.contrast

    def path(self, dark: np.ndarray, left: float, right: float, expected: np.ndarray, reach: float, bends: int = 2) -> Tuple[np.ndarray, float]:
        """The darkest line from left to right close to the expected one (v for every column), and how dark it is.

        bends: the degree of the curve, 2 is an arch
        """
        columns = self.columns(left, right)
        u = self.u[columns]
        at = np.interp(np.linspace(0, 1, len(u)), np.linspace(0, 1, len(expected)), expected)
        offsets = np.arange(-reach, reach + 1e-9, 1 / SHARPNESS)
        places = at[:, None] + offsets
        rows = np.clip(np.round((places - VIEW[1]) * SHARPNESS).astype(int), 0, len(self.v) - 1)
        values = dark[rows, np.arange(columns.start, columns.stop)[:, None]]
        chosen = _best_path(-values + 0.12 * (offsets / reach) ** 2, 0.04)
        depth = float(values[np.arange(len(u)), chosen].mean())
        # lashes and shadows make small steps, a pen doesn't
        share = np.linspace(-1, 1, len(u))
        calm = np.polyval(np.polyfit(share, at + offsets[chosen], bends), share)
        return np.stack([u, calm], axis=1), depth

    def stroke(self, line: np.ndarray, width: float, pointed: float = 0.5) -> Stroke:
        """width in distances between the eyes.  pointed: how much of the width is gone at the ends"""
        along = lengths(line)
        share = np.sin(np.pi * np.clip(along / max(along[-1], 1e-6), 0, 1)) ** 0.6
        return Stroke(self.to_picture(line), (1 - pointed * (1 - share)) * width * self.size)


def _best_path(costs: np.ndarray, bend: float) -> np.ndarray:
    """One index for each row, the smallest sum of the costs without jumps."""
    count = costs.shape[1]
    total = costs[0].copy()
    came_from = np.zeros(costs.shape, dtype=int)
    for row in range(1, len(costs)):
        best = np.full(count, np.inf)
        for jump in (0, -1, 1, -2, 2):
            before = np.arange(count) + jump
            valid = (before >= 0) & (before < count)
            cost = np.where(valid, total[np.clip(before, 0, count - 1)] + bend * abs(jump), np.inf)
            better = cost < best
            best[better], came_from[row, better] = cost[better], before[better]
        total = best + costs[row]
    index = int(np.argmin(total))
    result = [index]
    for row in range(len(costs) - 1, 0, -1):
        index = int(came_from[row, index])
        result.append(index)
    return np.array(result[::-1])


def _arch(height: float, count: int = 21) -> np.ndarray:
    return -height * (1 - np.linspace(-1, 1, count) ** 2)


def draw(picture: Picture, face: Face) -> Features:
    portrait = _Portrait(picture, face)
    result = Features()
    if portrait.millimeters < SMALL:
        chin = _chin(picture, face)
        return Features(chin=[chin] if chin is not None else [])
    _eyes(portrait, result)
    _nose(portrait, result)
    _mouth(portrait, result)
    _beard(portrait, result)
    chin = _chin(picture, face)
    result.chin = [chin] if chin is not None else []
    return result


def _eyes(portrait: _Portrait, result: Features) -> None:
    lids, shade = portrait.darkness(0.018, 0.09), portrait.darkness(0.05, 0.2)
    hair = portrait.darkness(0.03, 0.16)
    middles = portrait.points[:2]
    if portrait.frontal < PROFILE:
        # somebody seen from the side has one eye, the one which is further away from the nose
        nose = portrait.points[2, 0]
        middles = middles[[int(np.argmax(np.abs(middles[:, 0] - nose)))]]
    turn = max(portrait.frontal, 0.7)
    # both eyes look into the same direction
    shift = np.mean([_darkest(portrait, shade, middle, 0.08 * turn, 0.05) - middle for middle in middles], axis=0)
    half = 0.25 * turn
    lid = _same_for_both([portrait.path(lids, u - half, u + half, v - 0.01 + _arch(0.075), 0.05) for u, v in middles], middles)[0]
    low = _same_for_both([portrait.path(lids, u - 0.8 * half, u + 0.8 * half, v + 0.06 - _arch(0.03), 0.04) for u, v in middles], middles)[0]
    half = 0.31 * turn
    brow, depth = _same_for_both([portrait.path(hair, u + 0.03 * np.sign(u) - half, u + 0.03 * np.sign(u) + half, v - 0.21 + _arch(0.07), 0.1)
                                  for u, v in middles], middles)
    brow = _friendly(brow)
    # blond ones are only a hint
    bold = min(0.035 + 0.045 * float(np.clip((depth - 0.05) / 0.25, 0, 1)), 1.1 / portrait.millimeters)
    radius = max(0.088, 0.55 / portrait.millimeters)
    for middle in middles:
        mirrored = np.array([np.sign(middle[0]) if len(middles) > 1 else 1.0, 1.0])
        result.lines.append(portrait.stroke(middle + lid * mirrored, min(0.05, 1.1 / portrait.millimeters), 0.6))
        if portrait.millimeters > LARGE:
            result.lines.append(portrait.stroke(middle + low[len(low) // 5:-(len(low) // 5)] * mirrored, 0.012))
        if depth > 0.05:
            result.lines.append(portrait.stroke(middle + brow * mirrored, bold, 0.55))
        result.white.append(portrait.to_picture(middle + np.vstack([lid, low[::-1]]) * mirrored))
        result.spots.append(portrait.to_picture(middle + _pupil(shift * mirrored, radius, lid, low) * mirrored))


def _friendly(brow: np.ndarray) -> np.ndarray:
    """Eyebrows which are lower at the nose look angry, and in a photo it is often only a shadow.  The nose is on the left side."""
    too_low = float(brow[0, 1] - brow[-1, 1]) - 0.02
    if too_low <= 0:
        return brow
    return brow - np.stack([np.zeros(len(brow)), np.linspace(too_low, 0, len(brow))], axis=1)


def _same_for_both(found: List[Tuple[np.ndarray, float]], middles: np.ndarray) -> Tuple[np.ndarray, float]:
    """The average of what was found at both eyes, the darker line counts more.

    The line as it is on the right side, seen from its eye.
    """
    if len(found) == 1:
        return found[0][0] - middles[0], found[0][1]
    size = min(len(line) for line, _depth in found)
    left, right = ((line - middle)[np.linspace(0, len(line) - 1, size).round().astype(int)] for (line, _depth), middle in zip(found, middles))
    left = left[::-1] * (-1, 1)
    weights = np.maximum([depth for _line, depth in found], 0.0) + 0.01
    share = weights[0] ** 2 / (weights ** 2).sum()
    return share * left + (1 - share) * right, max(depth for _line, depth in found)


def _darkest(portrait: _Portrait, dark: np.ndarray, middle: np.ndarray, across: float, down: float) -> np.ndarray:
    rows, columns = portrait.rows(middle[1] - down, middle[1] + down), portrait.columns(middle[0] - across, middle[0] + across)
    part = dark[rows, columns]
    row, column = np.unravel_index(int(np.argmax(part)), part.shape)
    return np.array([portrait.u[columns.start + column], portrait.v[rows.start + row]])


def _pupil(middle: np.ndarray, radius: float, lid: np.ndarray, low: np.ndarray) -> np.ndarray:
    """A round spot, the lids hide a part of it."""
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    points = middle + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    top = np.interp(points[:, 0], lid[:, 0], lid[:, 1])
    bottom = np.maximum(np.interp(points[:, 0], low[:, 0], low[:, 1]), top + 1.3 * radius)
    points[:, 1] = np.clip(points[:, 1], top, bottom)
    return points


def _nose(portrait: _Portrait, result: Features) -> None:
    u, v = portrait.points[2]
    half = 0.2 * (0.6 + 0.4 * portrait.frontal)
    expected = v + 0.13 - 0.05 * np.linspace(-1, 1, 21) ** 2
    line, _depth = portrait.path(portrait.darkness(0.025, 0.12), u - half, u + half, expected, 0.1, 4)
    result.lines.append(portrait.stroke(line, 0.03))


def _mouth(portrait: _Portrait, result: Features) -> None:
    """It is known where its corners are.  Everything between them is an arch, because a line which follows every shadow looks grumpy."""
    left, right = portrait.points[3], portrait.points[4]
    if right[0] - left[0] < 0.15:
        return
    share = np.linspace(-1.05, 1.05, 41)
    straight = (left + right) / 2 + share[:, None] * (right - left) / 2
    arch = np.stack([np.zeros(len(share)), 1 - (share / share[-1]) ** 2], axis=1)
    lips = _open_mouth(portrait, straight, arch) if portrait.millimeters > OPEN_MOUTH else None
    if lips is None:
        # nobody wants to give away a sad face
        darkness = _across_arches(portrait.darkness(0.022, 0.1), straight, arch) - 0.12 * ((ARCHES - 0.1) / 0.12) ** 2
        lower = float(ARCHES[int(np.argmax(np.where((ARCHES > 0.05) & (ARCHES < 0.25), darkness, -np.inf)))])
        result.lines.append(portrait.stroke(straight + lower * arch, min(0.045, 1.3 / portrait.millimeters)))
    else:
        (upper, lower), teeth = lips
        outline = np.vstack([straight + upper * arch, (straight + lower * arch)[::-1]])
        # two bold lips look like a clown
        result.lines += [portrait.stroke(straight + upper * arch, min(0.035, 0.9 / portrait.millimeters)),
                         portrait.stroke(straight + lower * arch, 0.015)]
        if teeth:
            result.white.append(portrait.to_picture(outline))
        else:
            result.spots.append(portrait.to_picture(outline))
    if portrait.millimeters > LARGE:
        middle, below = (straight[len(share) // 2] + lower * arch[len(share) // 2])
        shadow, depth = portrait.path(portrait.darkness(0.03, 0.14), middle - 0.16, middle + 0.16, below + 0.2 - _arch(0.02), 0.09)
        if depth > 0.03:
            result.lines.append(portrait.stroke(shadow, 0.014))


def _beard(portrait: _Portrait, result: Features) -> None:
    """Hair on the upper lip and on the chin has hardly any color.  What is only in the shade still has the one of the skin."""
    left, right = portrait.points[3], portrait.points[4]
    width, mouth, nose = right[0] - left[0], (left + right) / 2, portrait.points[2]
    if portrait.millimeters < OPEN_MOUTH or portrait.frontal < 0.8 or width < 0.4:
        return
    skin = portrait.usual(0.25, 0.55, -0.45, 0.45)
    if skin[1] < PALE_SKIN:
        return
    lip = portrait.usual(nose[1] + 0.2, mouth[1] - 0.06, mouth[0] - 0.35 * width, mouth[0] + 0.35 * width) / skin
    chin = portrait.usual(mouth[1] + 0.42, mouth[1] + 0.72, mouth[0] - 0.3, mouth[0] + 0.3) / skin
    share = np.linspace(-1, 1, 41)
    middle = mouth[0] + 0.62 * width * share
    # from the middle below the nose down to both corners of the mouth
    top = nose[1] + 0.55 * (mouth[1] - nose[1]) + 0.24 * np.abs(share) ** 1.6
    if lip[1] < HAIRY and lip[0] < 0.8:
        result.lines.append(portrait.stroke(np.stack([middle, top], axis=1), min(0.15, 3.0 / portrait.millimeters), 0.75))
    elif lip[1] < GRAY:
        # combed to both sides
        result.beard.append(portrait.stroke(_tufts(np.stack([0.8 * middle + 0.2 * mouth[0], top - 0.08], axis=1),
                                                   np.stack([1.1 * middle - 0.1 * mouth[0], top + 0.08], axis=1), 8), 0.012))
    if chin[1] < GRAY or (chin[1] < HAIRY and 0.5 < chin[0] < 0.8):
        # around the mouth, from one cheek to the other one, a dark one is often only on the chin
        half, count = (0.52, 15) if chin[1] < GRAY else (0.23, 7)
        angles = np.pi * np.linspace(0.5 - half, 0.5 + half, 61)
        # it grows down, also on the cheeks
        lower = np.pi / 2 + 0.75 * (angles - np.pi / 2)
        inner = mouth + np.stack([0.68 * width * np.cos(angles), 0.34 * np.sin(angles)], axis=1)
        outer = mouth + np.stack([0.95 * np.cos(lower), 0.9 * np.sin(lower)], axis=1)
        result.beard.append(portrait.stroke(_tufts(inner, outer, count), 0.012))


def _tufts(inner: np.ndarray, outer: np.ndarray, count: int) -> np.ndarray:
    """One line which goes back and forth between two others, like the hatching of clothes."""
    places = np.linspace(0, len(inner) - 1, 2 * count + 1).round().astype(int)
    corners = [(outer if index % 2 else inner)[place] for index, place in enumerate(places)]
    # not all of them have the same length
    corners = [corner + 0.2 * np.sin(2.4 * index) * (corner - inner[place]) + 0.15 * (index % 2 == 0) * np.sin(1.7 * index) * (outer - inner)[place]
               for index, (corner, place) in enumerate(zip(corners, places))]
    legs = [first + np.linspace(0, 1, 6)[:, None] * (second - first) for first, second in zip(corners, corners[1:])]
    return np.vstack(legs)


def _across_arches(image: np.ndarray, straight: np.ndarray, arch: np.ndarray) -> np.ndarray:
    """The average of the image on each of the ARCHES, the middle of the mouth counts most."""
    weights = arch[:, 1] / arch[:, 1].sum()
    columns = np.clip(np.round((straight[:, 0] - VIEW[0]) * SHARPNESS).astype(int), 0, image.shape[1] - 1)
    rows = np.round((straight[:, 1] + ARCHES[:, None] * arch[:, 1] - VIEW[1]) * SHARPNESS).astype(int)
    result: np.ndarray = image[np.clip(rows, 0, image.shape[0] - 1), columns] @ weights
    return result


def _open_mouth(portrait: _Portrait, straight: np.ndarray, arch: np.ndarray) -> Optional[Tuple[Tuple[float, float], bool]]:
    """How far the lips are bent, and if there are teeth between them.  None: it is closed."""
    light, white = (_across_arches(image, straight, arch) for image in (portrait.light, portrait.white))
    skin, pale_skin = (float(np.median(np.asarray(image[portrait.rows(0.3, 0.7), portrait.columns(-0.4, 0.4)], dtype=float)))
                       for image in (portrait.light, portrait.white))
    best, result = 0.0, None
    for upper in range(1, len(ARCHES) - 1):
        for lower in range(upper + 5, min(upper + 17, len(ARCHES) - 1)):
            bright, dark = float(white[upper + 1:lower].mean()), float(light[upper + 1:lower].mean())
            teeth = (bright - max(white[upper], white[lower])) / portrait.contrast
            hole = (min(light[upper - 1], light[lower + 1]) - dark) / portrait.contrast
            # below a lower lip there is a shadow too, but a lip is not as bright as the skin
            if ARCHES[upper] < 0.18 and bright > pale_skin - 0.55 * portrait.contrast and teeth > max(best, TEETH):
                best, result = teeth, ((upper, lower), True)
            elif dark < DARK_MOUTH[0] * skin and lower - upper > 6 and hole > max(best, DARK_MOUTH[1]):
                best, result = hole, ((upper, lower), False)
    if result is None:
        return None
    (upper, lower), is_teeth = result
    # flat on top and round at the bottom, like everybody draws a laughing mouth
    top = max(float(ARCHES[upper]), -0.02)
    return (top, max(float(ARCHES[lower]), top + (0.14 if is_teeth else 0.24))), is_teeth


def _chin(picture: Picture, face: Face) -> Optional[Stroke]:
    """The strongest edge around the lower half of the face."""
    ppm = picture.pixels_per_mm
    x, y = face.center
    y += 0.05 * face.height
    # clockwise from the right ear to the left one, 0 points to the right
    first, last = -0.12, 1.12
    turned = (face.points[2, 0] - face.points[:2, 0].mean()) / face.width
    if abs(turned) > 0.12:
        # on the side of the nose it is the outline of the whole head
        first, last = (0.3, last) if turned > 0 else (first, 0.7)
    angles = np.linspace(first * np.pi, last * np.pi, 120)
    shares = np.linspace(0.75, 1.3, 56)
    reach = np.stack([np.cos(angles) * face.width / 2, np.sin(angles) * face.height / 2], axis=1)
    places = (np.array([x, y]) + reach[:, None] * shares[:, None]).astype(np.float32)
    soft = cv2.GaussianBlur(picture.lab, (0, 0), max(0.6, 0.012 * face.height))
    samples = cv2.remap(soft, places[..., 0], places[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    steps = norm(samples[:, 4:] - samples[:, :-4])
    steps = cv2.blur(np.pad(steps, ((0, 0), (2, 2))), (1, 5))
    expected = 0.6 * ((shares - 1.0) / (0.25 - 0.13 * np.clip(np.sin(angles), 0, 1) ** 4)[:, None]) ** 2
    chosen = _best_path(-np.clip(steps / 25, 0, 1.2) + expected, 0.12)
    line = np.array([x, y]) + reach * smooth_values(shares[chosen], 4)[:, None]
    height, width = picture.size
    inside = (line > 1).all(axis=1) & (line < (width - 2, height - 2)).all(axis=1)
    line = line[inside]
    if len(line) < 20:
        return None
    return Stroke(line, np.full(len(line), 0.45 * ppm))


# ----------------------------------------------------------------------------------------------------------------- pets

def dark_spots(light: np.ndarray, where: np.ndarray) -> List[Spot]:
    """The clearest one first.  light: 0...100"""
    # it doesn't get better with more pixels
    scale = min(1.0, 300 / max(light.shape))
    small = cv2.resize(light, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    inside = cv2.resize(where.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    found = []
    for radius in SPOT_SIZES:
        around = np.sort(_around(small, 1.75 * radius, 0.35 * radius), axis=0)
        # a lamp or the sky can be reflected in the middle
        middle = np.minimum(cv2.GaussianBlur(small, (0, 0), 0.5 * radius), _around(small, 0.7 * radius, 0.2 * radius).mean(axis=0))
        # stripes and edges have something dark on one or two sides
        step = around[1] - middle
        size = 2 * int(radius) + 1
        peaks = (step >= cv2.dilate(step, np.ones((size, size), dtype=np.uint8))) & (step > 6) & (middle < 50) & inside
        found += [Spot((np.array([x, y]) + 0.5) / scale - 0.5, radius / scale, float(step[y, x])) for y, x in zip(*np.nonzero(peaks))]
    result: List[Spot] = []
    for spot in sorted(found, key=lambda spot: -spot.contrast):
        if all(np.hypot(*(spot.middle - other.middle)) > 0.8 * max(spot.radius, other.radius) for other in result):
            result.append(spot)
    return result[:40]


def _around(image: np.ndarray, distance: float, sigma: float) -> np.ndarray:
    """What is this far away from every pixel, in 12 directions."""
    soft = cv2.GaussianBlur(image, (0, 0), max(sigma, 0.3))
    size = image.shape[1], image.shape[0]
    return np.array([cv2.warpAffine(soft, np.array([[1, 0, -distance * np.cos(angle)], [0, 1, -distance * np.sin(angle)]]), size,
                                    borderMode=cv2.BORDER_REPLICATE) for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False)])


def draw_pet(light: np.ndarray, mask: np.ndarray, faces: List[Face], ppm: float) -> Features:
    """Two round eyes of the same size, a dark nose and the mouth below it, for every animal.  Nothing where no dark pair can be a face."""
    result = Features()
    pets, alone = find_pets(light, mask, faces)
    if alone is not None:
        result.spots.append(alone.middle + with_light(max(alone.radius, 0.8 * ppm), ppm))
    result.pets = [pet for pet in pets if pet.size > SMALL * ppm]
    for pet in result.pets:
        if len(pet.eyes) == 1:
            _draw_side(pet, ppm, result)
        else:
            _draw_front(pet, light, mask, ppm, result)
    return result


def find_pets(light: np.ndarray, mask: np.ndarray, faces: List[Face]) -> Tuple[List[PetFace], Optional[Spot]]:
    """The faces of animals, or else the only eye of a bird.  The size of the design must not matter here, so nothing is measured in mm."""
    share = max(mask.shape) / 100
    inside = distance_inside(mask)
    spots = dark_spots(light, mask)
    # how far they are from the outline, in sizes of the spot
    edges = [float(inside[tuple(np.clip(spot.middle[::-1].astype(int), 0, np.array(mask.shape) - 1))]) / spot.radius for spot in spots]
    inner = [spot for spot, edge in zip(spots, edges) if edge > AT_THE_EDGE]
    outer = [spot for spot, edge in zip(spots, edges) if edge <= AT_THE_EDGE]
    found = [_best_pet_face(inner, spots, face, share) or _from_the_side(inner, outer, face, share) or _half_turned(spots, face, share)
             for face in faces]
    pets: List[PetFace] = []
    for pet in sorted((pet for pet in found if pet is not None), key=lambda pet: (-len(pet.eyes), -pet.score)):
        # the finder looks several times, and an ear can look like another small face
        if all(np.hypot(*(pet.middle - other.middle)) > 1.5 * max(pet.size, other.size) for other in pets):
            pets.append(pet)
    # Something can only be an eye if there is hardly anything like it.  There are many dark places between the petals of a flower.
    clear = [spot for spot in spots if spot.contrast > max(CLEAR_EYE, 0.5 * spots[0].contrast)]
    if pets or not 0 < len(clear) < 5:
        return pets, None
    unseen = _best_pet_face(clear, clear, None, share)
    if unseen is not None and unseen.nose is not None:
        return [unseen], None
    single = len(clear) == 1 and all(spot.contrast < 0.62 * clear[0].contrast for spot in spots[1:]) and _is_aside(clear[0], mask)
    return [], clear[0] if single else None


def _draw_front(pet: PetFace, light: np.ndarray, mask: np.ndarray, ppm: float, result: Features) -> None:
    left, right = (eye.middle for eye in pet.eyes)
    apart = pet.size
    axis = (right - left) / apart
    axes = np.stack([axis, [-axis[1], axis[0]]])
    _pet_eyes(light, (left, right), apart, ppm, result)
    nose, width = (left + right) / 2 + 0.95 * apart * axes[1], 0.36 * apart
    if pet.nose is not None:
        nose, width = pet.nose.middle, float(np.clip(2.3 * pet.nose.radius, 0.34 * apart, 0.62 * apart))
    width = max(width, 2.2 * ppm)
    result.spots.append(nose + 0.5 * width * _nose_of_pet() @ axes)
    # like a wide w
    share = np.linspace(-1, 1, 41)
    lips = np.stack([0.95 * share, 0.75 + 0.33 * np.sin(np.pi * np.abs(share)) - 0.05 * np.abs(share)], axis=1)
    for line in (np.array([[0, 0.3], [0, 0.55], [0, 0.75]]), lips):
        places = nose + width * line @ axes
        x, y = (np.clip(places[:, axis].round().astype(int), 0, mask.shape[1 - axis] - 1) for axis in (0, 1))
        if mask[y, x].all():
            result.lines.append(Stroke(places, np.full(len(places), 0.5 * ppm)))


def _draw_side(pet: PetFace, ppm: float, result: Features) -> None:
    """The mouth isn't the same on both sides, so it is left to the lines of the picture."""
    assert pet.nose is not None
    eye, size = pet.eyes[0], pet.size
    result.spots.append(eye.middle + with_light(float(np.clip(eye.radius, max(0.07 * size, 0.8 * ppm), max(0.13 * size, 0.8 * ppm))), ppm))
    result.spots.append(pet.nose.middle + float(np.clip(1.1 * pet.nose.radius, max(0.1 * size, ppm), max(0.2 * size, ppm))) * _nose_of_pet())


def _nose_of_pet() -> np.ndarray:
    """Wider than high and narrow at the bottom, 2 wide around 0, 0."""
    angles = np.linspace(-np.pi, np.pi, 40, endpoint=False)
    return np.stack([np.cos(angles) * (1 - 0.4 * np.clip(np.sin(angles), 0, 1)), 0.7 * np.sin(angles)], axis=1)


def _is_aside(spot: Spot, mask: np.ndarray) -> bool:
    """What is dark in the middle is the heart of a flower and not an eye."""
    rows, columns = np.nonzero(mask)
    return float(np.hypot(columns.mean() - spot.middle[0], rows.mean() - spot.middle[1])) > 0.15 * float(np.sqrt(len(rows)))


def _best_pet_face(eyes: List[Spot], noses: List[Spot], face: Optional[Face], share: float) -> Optional[PetFace]:
    """The finder is made for people, so it doesn't know exactly where the eyes of an animal are.  None: it hasn't seen anything.

    share: 1 % of the picture"""
    best: Optional[PetFace] = None
    for left in eyes:
        for right in eyes:
            across = right.middle - left.middle
            apart = float(np.hypot(*across))
            sizes = left.radius / right.radius
            if across[0] < 0.8 * apart or apart < TINY_FACE * share or not 0.45 < sizes < 2.2 \
                    or not 0.06 < (left.radius + right.radius) / 2 / apart < 0.3:
                continue
            middle = (left.middle + right.middle) / 2
            sure = 30.0
            if face is not None:
                # the finder sees them too low
                off = float(np.hypot(*(middle - face.points[:2].mean(axis=0) + (0, 0.06 * face.height)))) / face.height
                usual = apart / (0.58 * face.width)
                if off > 0.35 or not 0.35 < usual < 1.8:
                    continue
                sure = 30 * face.score + 30 * float(np.exp(-(off / 0.25) ** 2)) - 20 * abs(np.log(usual))
            # both eyes of an animal look alike
            unlike = abs(np.log(sizes)) + abs(np.log(left.contrast / right.contrast))
            score = sure + 1.5 * min(left.contrast, right.contrast, 60) - 12 * unlike
            axes = np.stack([across, [-across[1], across[0]]]) / apart ** 2
            nose, extra = None, -NO_NOSE
            for spot in noses:
                aside, below = axes @ (spot.middle - middle)
                if spot is left or spot is right or abs(aside) > ASIDE or not 0.45 < below < 1.8 or not 0.08 < spot.radius / apart < 0.6:
                    continue
                # of two dark places below each other the lower one is the mouth
                value = 8 + 0.7 * min(spot.contrast, 40) - 14 * abs(aside) - 12 * abs(below - 0.8) + 20 * min(spot.radius / apart, 0.3)
                if value > extra:
                    nose, extra = spot, value
            # a mouth looks like a small face
            score += extra + 15 * float(np.log(apart / share / 10))
            if best is None or score > best.score:
                best = PetFace([left, right], nose, score)
    return best if best is not None and best.score > SURE_PET else None


def _half_turned(spots: List[Spot], face: Face, share: float) -> Optional[PetFace]:
    """The second eye is close to the outline, but the nose would be lower than the first one, and here it is somewhere else."""
    pet = _best_pet_face(spots, spots, face, share)
    if pet is None or pet.nose is None:
        return None
    across, down = np.abs(pet.eyes[1].middle - pet.eyes[0].middle)
    return pet if down < LEVEL * across else None


def _from_the_side(eyes: List[Spot], noses: List[Spot], face: Face, share: float) -> Optional[PetFace]:
    """One eye, and a nose which is a part of the outline."""
    best: Optional[PetFace] = None
    for eye in eyes:
        for nose in noses:
            across, down = (nose.middle - eye.middle) / face.width
            apart = float(np.hypot(across, down))
            off = float(np.hypot(*((eye.middle + nose.middle) / 2 - face.center))) / face.width
            if min(eye.contrast, nose.contrast) < SURE_SIDE or not 0.2 < apart < 0.8 or not 0 < down < 1.2 * abs(across) or off > 0.5 \
                    or apart * face.width < TINY_FACE * share or not 0.4 < nose.radius / eye.radius < 3.5:
                continue
            score = min(eye.contrast, 45) + min(nose.contrast, 45) - 30 * off
            if best is None or score > best.score:
                best = PetFace([eye], nose, score)
    return best


def _pet_eyes(light: np.ndarray, middles: Tuple[np.ndarray, np.ndarray], apart: float, ppm: float, result: Features) -> None:
    soft = cv2.GaussianBlur(light, (0, 0), max(0.02 * apart, 0.5))
    found = [[_round_edge(soft, middle, apart, share) for middle in middles] for share in EYE_SIZES]
    index = int(np.argmax([first[0] + second[0] for first, second in found]))
    radius = EYE_SIZES[index] * apart
    eyes = [middle for _step, middle in found[index]] if min(step for step, _middle in found[index]) > 5 else list(middles)
    angles = np.linspace(-0.5 * np.pi, 1.5 * np.pi, 40)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    # A cat has a dark pupil in a bright eye with a dark edge.  Either the edge or the pupil is found first.
    rings = {share: float(np.mean([_ring(soft, middle, share * radius).mean() for middle in eyes])) for share in (0.1, 0.45, 0.6, 0.9, *IRIS)}
    iris = 0.0
    if max(rings[0.45], rings[0.6]) - max(rings[0.1], rings[0.9]) > 9:
        iris = radius
        radius *= 0.45
    else:
        edge = min(IRIS[2:], key=lambda share: rings[share])
        between = max(rings[share] for share in IRIS if share < edge)
        if between - max(rings[edge], rings[0.1]) > 9 and edge * radius < 0.3 * apart:
            iris = edge * radius
    solid = iris == 0 and max(rings[0.45], rings[0.6]) - rings[0.1] < 6
    if radius > (LARGEST_EYE if solid else LARGEST_PUPIL) * ppm:
        # nobody wants to be looked at by black plates
        iris = max(iris, radius)
        radius = 0.5 * iris
    for middle in eyes:
        if iris > 1.6 * ppm:
            result.lines.append(Stroke(middle + iris * circle, np.full(len(circle), 0.6 * ppm)))
            result.white.append(middle + iris * circle)
            result.spots.append(middle + with_light(float(np.clip(radius, 0.45 * iris, 0.6 * iris)), ppm) * (0.9, 1.2))
        else:
            result.spots.append(middle + with_light(max(radius, 0.8 * ppm), ppm))


def with_light(radius: float, ppm: float) -> np.ndarray:
    """A round eye which looks alive: the fabric shines through where the light is reflected.  Around 0, 0."""
    eye: BaseGeometry = Point(0, 0).buffer(radius)
    if radius > 1.1 * ppm:
        # open on the side, so that every stitch goes from one edge to another one
        light = np.array([0.5, -0.46]) * radius
        size = max(0.27 * radius, 0.35 * ppm)
        eye = eye.difference(LineString([light, light + (radius, -0.1 * radius)]).buffer(size))
    assert isinstance(eye, Polygon)
    return np.array(eye.exterior.coords[:-1])


def _ring(light: np.ndarray, middle: np.ndarray, radius: float) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    height, width = light.shape
    x = np.clip(np.round(middle[0] + radius * np.cos(angles)).astype(int), 0, width - 1)
    y = np.clip(np.round(middle[1] + radius * np.sin(angles)).astype(int), 0, height - 1)
    result: np.ndarray = light[y, x]
    return result


def _round_edge(light: np.ndarray, expected: np.ndarray, apart: float, share: float) -> Tuple[float, np.ndarray]:
    """How much darker the inside of a circle is than what is around it, for the best place close to the expected one."""
    best = -100.0, expected
    offsets = np.linspace(-0.06, 0.06, 5) * apart
    for down in offsets:
        for aside in offsets:
            middle = expected + (aside, down)
            inside = float(np.median(_ring(light, middle, 0.75 * share * apart)))
            step = float(np.percentile(_ring(light, middle, 1.35 * share * apart), 40)) - inside
            if inside < 45 and step > best[0]:
                best = step, middle
    return best


def zone_of(features: Features, size: Tuple[int, int]) -> np.ndarray:
    """Where nothing else is drawn: eyes, nose and mouth."""
    mask = np.zeros(size, dtype=np.uint8)
    for stroke in features.lines:
        cv2.polylines(mask, [stroke.points.round().astype(np.int32)], False, 1, max(1, round(float(stroke.widths.mean()))))
    for outline in features.spots + features.white:
        cv2.fillPoly(mask, [outline.round().astype(np.int32)], 1)
    return mask > 0

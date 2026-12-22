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

from .curves import lengths, smooth_values
from .faces import Face
from .masks import grow
from .picture import Picture
from .strokes import Stroke

# samples for the distance between the eyes
SHARPNESS = 80
# the part of the picture around the eyes which is looked at, in distances between the eyes: left, top, right, bottom
VIEW = -1.6, -1.3, 1.6, 2.2
# a distance between the eyes (mm) which has room for two lids and lips, and one which only has room for dots and a line
LARGE, SMALL = 12.0, 3.0
# below this share of their usual distance the eyes are seen from the side
PROFILE = 0.6


@dataclass
class Features:
    """All coordinates are pixels of the picture."""
    lines: List[Stroke] = field(default_factory=list)
    # outlines of the pupils
    spots: List[np.ndarray] = field(default_factory=list)
    # the line of the chin from ear to ear
    chin: List[Stroke] = field(default_factory=list)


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
        light = cv2.GaussianBlur(picture.lab[..., 0], (0, 0), max(0.4, 0.012 * self.size))
        self.light = cv2.remap(light, places[..., 0], places[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inner = self.light[self.rows(-0.5, 1.3), self.columns(-0.6, 0.6)]
        low, high = np.percentile(inner, (5, 90))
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
    bold = 0.05 + 0.05 * float(np.clip((depth - 0.05) / 0.25, 0, 1))
    radius = max(0.088, 0.55 / portrait.millimeters)
    for middle in middles:
        mirrored = np.array([np.sign(middle[0]) if len(middles) > 1 else 1.0, 1.0])
        result.lines.append(portrait.stroke(middle + lid * mirrored, min(0.05, 1.4 / portrait.millimeters), 0.6))
        if portrait.millimeters > LARGE:
            result.lines.append(portrait.stroke(middle + low[len(low) // 5:-(len(low) // 5)] * mirrored, 0.012))
        if depth > 0.05:
            result.lines.append(portrait.stroke(middle + brow * mirrored, bold, 0.55))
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
    left, right = portrait.points[3], portrait.points[4]
    if right[0] - left[0] < 0.15:
        return
    expected = np.linspace(left[1], right[1], 21) - _arch(0.05)
    dark = portrait.darkness(0.022, 0.1)
    start, end = left[0] - 0.05, right[0] + 0.05
    line, depth = portrait.path(dark, start, end, expected, 0.15, 4)
    other = _second_lip(portrait, dark, line, depth)
    if other is None:
        result.lines.append(portrait.stroke(line, min(0.045, 1.3 / portrait.millimeters)))
    else:
        # two bold lips look like a clown
        upper, line = sorted((line, other), key=lambda lip: float(lip[:, 1].mean()))
        result.lines += [portrait.stroke(upper, min(0.035, 0.9 / portrait.millimeters)), portrait.stroke(line, 0.015)]
    if portrait.millimeters > LARGE:
        middle = (start + end) / 2
        below = float(np.interp(middle, line[:, 0], line[:, 1]))
        shadow, depth = portrait.path(portrait.darkness(0.03, 0.14), middle - 0.16, middle + 0.16, below + 0.2 - _arch(0.02), 0.09)
        if depth > 0.03:
            result.lines.append(portrait.stroke(shadow, 0.014))


def _second_lip(portrait: _Portrait, dark: np.ndarray, line: np.ndarray, depth: float) -> Optional[np.ndarray]:
    """Somebody who laughs shows bright teeth between two lines."""
    if portrait.millimeters < 0.7 * LARGE:
        return None
    skin = float(np.median(portrait.light[portrait.rows(0.3, 0.7), portrait.columns(-0.4, 0.4)]))
    for side in (1, -1):
        width = np.linspace(-1, 1, len(line)) ** 2
        other, other_depth = portrait.path(dark, line[0, 0], line[-1, 0] + 1 / SHARPNESS, line[:, 1] + side * 0.17 * (1 - width), 0.08, 4)
        gap = np.abs(other[:, 1] - line[:, 1])
        middle = slice(len(line) // 4, -(len(line) // 4))
        if other_depth < 0.35 * depth or gap[middle].min() < 0.07:
            continue
        columns = np.round((line[:, 0] - VIEW[0]) * SHARPNESS).astype(int)
        between, beyond = (np.round(((line[:, 1] + share * (other[:, 1] - line[:, 1])) - VIEW[1]) * SHARPNESS).astype(int) for share in (0.5, 1.0))
        teeth = portrait.light[np.clip(between, 0, len(portrait.v) - 1), columns][middle].mean()
        lips = portrait.light[np.clip(beyond, 0, len(portrait.v) - 1), columns][middle].mean()
        if teeth - lips > 0.35 * portrait.contrast and teeth > skin:
            # both lines meet in the corners of the mouth
            meet = np.clip(1.15 - np.abs(np.linspace(-1, 1, len(line))) ** 4, 0, 1)
            other[:, 1] = line[:, 1] + (other[:, 1] - line[:, 1]) * meet
            return other
    return None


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
    steps = np.linalg.norm(samples[:, 4:] - samples[:, :-4], axis=2)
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

def eyes_of_pet(picture: Picture, face: Face) -> Features:
    """Two round eyes of the same size.  Nothing, if there is nothing dark and round: the finder is made for people and can be wrong."""
    result = Features()
    left, right, nose = face.points[:3]
    apart = float(np.hypot(*(right - left)))
    if apart < 0.25 * face.width or apart < SMALL * picture.pixels_per_mm or nose[1] < max(left[1], right[1]):
        return result
    light = cv2.GaussianBlur(picture.lab[..., 0], (0, 0), 0.02 * apart)
    best = max(((_round_edge(light, left, apart, share), _round_edge(light, right, apart, share), share) for share in (0.1, 0.12, 0.14, 0.17, 0.2)),
               key=lambda found: found[0][0] + found[1][0])
    eyes, radius = best[:2], best[2] * apart
    if min(step for step, _middle in eyes) < 10:
        return result
    bright = np.mean([_ring(light, middle, 0.65 * radius).mean() - _ring(light, middle, 0.15 * radius).mean() for _step, middle in eyes])
    angles = np.linspace(-0.5 * np.pi, 1.5 * np.pi, 40)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    for _step, middle in eyes:
        if bright > 14 and radius > 1.3 * picture.pixels_per_mm:
            # a cat has a dark pupil in a bright eye
            result.lines.append(Stroke(middle + radius * circle, np.full(len(circle), 0.6 * picture.pixels_per_mm)))
            result.spots.append(middle + max(0.4 * radius, 0.55 * picture.pixels_per_mm) * circle[:-1] * (0.85, 1.25))
        else:
            result.spots.append(middle + max(0.9 * radius, 0.6 * picture.pixels_per_mm) * circle[:-1])
    return result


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
    offsets = np.linspace(-0.09, 0.09, 7) * apart
    for down in offsets:
        for aside in offsets:
            middle = expected + (aside, down)
            inside = min(float(np.median(_ring(light, middle, 0.85 * share * apart))), float(np.median(_ring(light, middle, 0.2 * share * apart))))
            step = float(np.percentile(_ring(light, middle, 1.35 * share * apart), 40)) - inside
            if inside < 45 and step > best[0]:
                best = step, middle
    return best


def zone_of(features: Features, size: Tuple[int, int], margin: float) -> np.ndarray:
    """Where nothing else is drawn: the lines of the face and what is close to them."""
    mask = np.zeros(size, dtype=np.uint8)
    for stroke in features.lines:
        cv2.polylines(mask, [stroke.points.round().astype(np.int32)], False, 1, max(1, round(float(stroke.widths.mean()))))
    for spot in features.spots:
        cv2.fillPoly(mask, [spot.round().astype(np.int32)], 1)
    return grow(mask > 0, margin)

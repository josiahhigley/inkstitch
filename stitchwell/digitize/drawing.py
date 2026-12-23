# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Photos of drawings: remove shadows and the table around the paper, and make the ink clear."""

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .color import difference, norm, to_lab, to_rgb
from .flat import groups, merge_colors
from .masks import NOTHING, closed, components, distance_to, fill_from_neighbours, grow, opened, parts_of
from .picture import Picture

# measured on a small copy of this size, shadows are big and soft
SMALL = 250
# Crayons leave gaps of paper which are as wide as this (mm)
STROKE_GAP = 3.0
# A pen is darker than this (lightness), and two lines of it differ less than this (CIEDE2000)
DARK_PEN, SAME_PEN = 55.0, 12.0
# The same pen gives more or less ink.  Shades of it differ less than this: altogether (CIEDE2000), and only in the hue (Lab).
# An angle is not enough for that: orange and red have nearly the same.
SAME_INK, SAME_HUE = 11.0, 7.0


def find_colors(picture: Picture, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """The colors (Lab) of the pens and which one every pixel has.  Empty paper: NOTHING."""
    ppm = picture.pixels_per_mm
    clear, ink = clean(picture)
    labels = np.full(picture.size, NOTHING, dtype=np.int16)
    if not ink.any():
        return np.zeros((0, 3)), labels
    lab = to_lab(clear)
    colors, areas = groups(lab[ink], ppm ** 2)
    colors = merge_colors(colors, areas, max(count, 6), same=7)
    areas = _areas(lab[ink], colors)
    keep = _without_mixtures(colors, areas)
    colors = merge_colors(colors[keep], areas[keep], count, same=7)
    colors = colors[_one_for_each_ink(colors, _areas(lab[ink], colors))]
    # What is next to each other was drawn with the same pen
    votes = np.stack([cv2.GaussianBlur(((norm(lab - color) * ink).astype(np.float32)), (0, 0), 0.6 * ppm) for color in colors])
    labels[ink] = votes.argmin(axis=0)[ink]
    labels = _same_pen_along_lines(labels, lab, ink, colors, ppm)
    # Lines which were drawn several times become one.  Thread is wider than a pen, they would lie on top of each other anyway.
    joined = closed(ink, 0.25 * ppm)
    for index in range(len(colors)):
        same_pen = labels == index
        joined |= closed(same_pen, 0.5 * ppm) if colors[index][0] < 45 and same_pen.sum() > 0.3 * ink.sum() else same_pen
    return colors, fill_from_neighbours(labels, joined & ~ink, ink)


def content_box(picture: Picture) -> Optional[Tuple[float, float, float, float]]:
    """Left, top, right and bottom (0...1) of what has been drawn, with the same margin of paper on opposite sides."""
    ink = clean(picture)[1]
    box = []
    for along in (np.atleast_1d(ink.any(axis=0)), np.atleast_1d(ink.any(axis=1))):
        used = np.flatnonzero(along)
        if not len(used):
            return None
        margin = min(int(used[0]), len(along) - 1 - int(used[-1]), round(0.03 * len(along)))
        box.append(((used[0] - margin) / len(along), (used[-1] + 1 + margin) / len(along)))
    (left, right), (top, bottom) = box
    return left, top, right, bottom


def fill_between_strokes(labels: np.ndarray, paper: int, ppm: float) -> np.ndarray:
    """Crayons leave stripes of white paper in everything they fill.  paper: its number"""
    empty = labels == paper
    return fill_from_neighbours(labels, empty & closed(~empty, 0.5 * STROKE_GAP * ppm), ~empty)


def one_color_for_each_pen(colors: np.ndarray, labels: np.ndarray, ppm: float) -> None:
    """A gray pencil line is brown where it crosses orange crayon and pale where it is thin, but nobody wants to change the thread for that.

    The last color is the paper.  Changes the labels."""
    light = [to_rgb(color) / 255 for color in colors]
    pens = sorted((index for index in range(len(colors) - 1) if colors[index][0] < DARK_PEN and (labels == index).any()),
                  key=lambda index: -int((labels == index).sum()))
    for number, pen in enumerate(pens):
        crayons = [index for index in range(len(colors) - 1) if colors[index][0] > colors[pen][0] + 15]
        crossing = [to_lab((255 * light[pen] * light[crayon])[None])[0] for crayon in crayons]
        thin = [to_lab((255 * (light[pen] + share * (light[-1] - light[pen])))[None])[0] for share in (0.0, 0.15, 0.3)]
        for other in pens[number + 1:]:
            mask = labels == other
            is_line = opened(mask, 0.8 * ppm).sum() < 0.3 * mask.sum()
            if any(difference(color, colors[other]) < SAME_PEN for color in crossing + (thin if is_line else [])):
                labels[mask] = pen


def _same_pen_along_lines(labels: np.ndarray, lab: np.ndarray, ink: np.ndarray, colors: np.ndarray, ppm: float) -> np.ndarray:
    """Nobody changes the pen for a few millimeters in the middle of a line."""
    result = labels.copy()
    for index in range(len(colors)):
        for box, part, area in parts_of(labels == index, margin=4):
            around = result[box][grow(part, 2.5) & ~part & (result[box] != NOTHING)]
            if area > 5 * ppm ** 2 or not len(around):
                continue
            other = int(np.bincount(around).argmax())
            typical = np.mean(lab[box][part & ink[box]], axis=0) if (part & ink[box]).any() else colors[other]
            if np.linalg.norm(typical - colors[index]) > 0.5 * np.linalg.norm(typical - colors[other]):
                result[box][part] = other
    return result


def _areas(lab: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Which part of the pixels is closest to each color."""
    nearest = np.argmin(norm(lab[:, None] - colors[None]), axis=1)
    return np.bincount(nearest, minlength=len(colors)) / len(nearest)


def _one_for_each_ink(colors: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Which colors are no other shade of something which was used more.  A child presses hard here and lightly there."""
    hues, strength = np.arctan2(colors[:, 2], colors[:, 1]), np.hypot(colors[:, 1], colors[:, 2])
    apart = 2 * np.sqrt(strength[:, None] * strength[None]) * np.abs(np.sin((hues[:, None] - hues[None]) / 2))
    is_shade = (difference(colors[:, None], colors[None]) < SAME_INK) & (apart < SAME_HUE) & (areas[:, None] < areas[None])
    return np.asarray(~is_shade.any(axis=1))


def _without_mixtures(colors: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Where two pens cross there is a color which belongs to none of them, and in a shadow the same pen looks a bit different."""
    keep = areas >= min(0.03, areas.max())
    keep &= ~((difference(colors[:, None], colors[None]) < 11) & (areas[:, None] < 0.1 * areas[None])).any(axis=1)
    for index in np.argsort(areas):
        others = [other for other in range(len(colors)) if other != index and keep[other] and areas[other] > areas[index]]
        for first in others:
            for second in others:
                span = colors[second] - colors[first]
                if first < second and keep[index] and np.hypot.reduce(span) > 1:
                    along = float((colors[index] - colors[first]) @ span / (span @ span))
                    off = float(np.linalg.norm(colors[index] - colors[first] - along * span)) / float(np.linalg.norm(span))
                    keep[index] = not (0.12 < along < 0.88 and off < 0.3)
    return keep


def clean(picture: Picture) -> Tuple[np.ndarray, np.ndarray]:
    """The drawing (RGB) on white paper, and where the ink is."""
    ppm = picture.pixels_per_mm
    rgb = cv2.GaussianBlur(picture.rgb.astype(np.float32), (0, 0), 0.06 * ppm)
    paper, table = _paper(rgb)
    ratio = np.clip(rgb / np.maximum(paper, 1), 0, 1)
    ratio[grow(table, 0.02 * max(picture.size))] = 1
    strength = 1 - ratio.min(axis=2)

    # Thin and blurry lines never reach the color of the ink.  Every place is compared with the darkest one next to it.
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(0.7 * ppm) + 1,) * 2)
    around = cv2.dilate(cv2.GaussianBlur(strength, (0, 0), 0.1 * ppm), window)
    strongest = np.asarray(cv2.GaussianBlur(around, (0, 0), 0.5 * ppm), dtype=float)
    noise = float(np.percentile(strength, 60))
    typical = float(np.percentile(strongest[strongest > noise + 0.12], 70)) if (strongest > noise + 0.12).any() else 0.5
    ink = (strength > 0.5 * strongest) & (strongest > max(noise + 0.1, 0.28 * typical))
    ink = _without_dirt(ink, strongest, typical, ppm)

    # the color of the ink where it is darkest, in all of the line
    weight = np.where(ink, np.maximum(strength / np.maximum(strongest, 1e-3) - 0.4, 0) ** 2, 0).astype(np.float32)
    total = cv2.GaussianBlur(weight, (0, 0), 0.6 * ppm)[..., None]
    color = cv2.GaussianBlur(ratio * weight[..., None], (0, 0), 0.6 * ppm) / np.maximum(total, 1e-6)
    # Pressing harder makes a line darker, but it is still the same pen: only the kind of color counts
    density = -np.log(np.clip(color, 0.02, 1))
    density *= float(np.clip(-2.0 * np.log(max(1 - typical, 0.05)), 1.6, 3.0)) / np.maximum(density.max(axis=2), 0.05)[..., None]
    return (np.where(ink[..., None], np.exp(-density), 1.0) * 255).astype(np.uint8), ink


def _paper(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The color the empty paper has at every place, and where there is no paper at all."""
    height, width = rgb.shape[:2]
    scale = SMALL / max(height, width)
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 5)
    brightness = small.min(axis=2)
    dark = brightness < 0.62 * np.median(brightness)
    table = _table(dark)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    dark = paper.min(axis=2) < 0.62 * np.median(paper.min(axis=2))
    # what is painted dark in the middle of the paper is not a shadow
    unknown = grow(dark | table, 4)
    if unknown.any() and not unknown.all():
        weight = (~unknown).astype(np.float32)
        spread = cv2.GaussianBlur(weight, (0, 0), 20)[..., None]
        filled = cv2.GaussianBlur(paper * weight[..., None], (0, 0), 20) / np.maximum(spread, 1e-4)
        paper = np.where(unknown[..., None], filled, paper)
    paper = cv2.GaussianBlur(paper, (0, 0), 4)
    size = (width, height)
    return cv2.resize(paper, size, interpolation=cv2.INTER_CUBIC), cv2.resize(table.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


def _table(dark: np.ndarray) -> np.ndarray:
    """What is dark at the edge of the photo and wider than a pen.  Lines which leave the picture belong to the drawing."""
    radius = round(0.02 * SMALL)
    margin = 4 * radius
    around = np.pad(dark, margin, mode="edge")
    inner = (slice(margin, -margin),) * 2
    result = np.zeros(around.shape, dtype=bool)
    for wide, _area in _parts_at_edge(opened(around, radius)):
        height, width = wide[inner].any(axis=1).sum(), wide[inner].any(axis=0).sum()
        # a line which touches the edge from inside is neither deep nor long
        if min(height, width) > 2 * radius or max(height, width) > 0.15 * SMALL:
            result |= grow(wide, radius) & around
    if result.any():
        for part, area in sorted(_parts_at_edge(around), key=lambda found: -found[1]):
            # the rest of the table, like the folds of a cloth
            near = area > 0.002 * dark.size and not (result & part).any() and (result & grow(part, 0.06 * SMALL)).any()
            if near or result[part].sum() > 0.5 * area:
                result |= part
    return result[inner]


def _parts_at_edge(mask: np.ndarray) -> List[Tuple[np.ndarray, int]]:
    _count, parts, stats = components(mask)
    numbers = np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))
    return [(parts == number, int(stats[number, cv2.CC_STAT_AREA])) for number in numbers if number]


def _without_dirt(ink: np.ndarray, strongest: np.ndarray, typical: float, ppm: float) -> np.ndarray:
    """Folds, dots and stains are paler or smaller than what has been drawn."""
    count, parts, stats = components(ink)
    if count < 2:
        return ink
    numbers = parts.ravel()
    level = np.bincount(numbers, weights=strongest.ravel(), minlength=count) / np.maximum(np.bincount(numbers, minlength=count), 1)
    extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) / ppm
    keep = (level > 0.45 * typical) & (extent > 1.2)
    keep[0] = False
    result = keep[parts]
    # a little dot next to a line belongs to it
    near = ink & ~result & (distance_to(result) < 1.0 * ppm)
    return result | near

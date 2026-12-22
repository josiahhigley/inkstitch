# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Photos of drawings: remove shadows and the table around the paper, and make the ink clear."""

from typing import Optional, Tuple

import cv2
import numpy as np

from .color import to_lab
from .flat import groups, merge_colors
from .masks import NOTHING, closed, components, distance_to, fill_from_neighbours, grow, parts_of
from .picture import Picture

# measured on a small copy of this size, shadows are big and soft
SMALL = 250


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
    nearest = np.argmin(np.linalg.norm(lab[ink][:, None] - colors[None], axis=2), axis=1)
    areas = np.bincount(nearest, minlength=len(colors)) / len(nearest)
    keep = _without_mixtures(colors, areas)
    colors = merge_colors(colors[keep], areas[keep], count, same=7)
    # What is next to each other was drawn with the same pen
    votes = np.stack([cv2.GaussianBlur(((np.linalg.norm(lab - color, axis=2) * ink).astype(np.float32)), (0, 0), 0.6 * ppm) for color in colors])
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
    for along in (ink.any(axis=0), ink.any(axis=1)):
        used = np.flatnonzero(along)
        if not len(used):
            return None
        margin = min(int(used[0]), len(along) - 1 - int(used[-1]), round(0.03 * len(along)))
        box.append(((used[0] - margin) / len(along), (used[-1] + 1 + margin) / len(along)))
    (left, right), (top, bottom) = box
    return left, top, right, bottom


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


def _without_mixtures(colors: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Where two pens cross there is a color which belongs to none of them."""
    keep = areas > min(0.03, areas.max())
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
    _count, parts, stats = components(np.pad(dark, 1, mode='edge'))
    at_edge = np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))
    # a line which leaves the picture is not a table
    table = np.isin(parts, [part for part in at_edge if part and stats[part, cv2.CC_STAT_AREA] > 0.002 * dark.size])[1:-1, 1:-1]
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

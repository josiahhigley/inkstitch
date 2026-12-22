# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Words in pictures: small letters need thin lines, and tiny ones can't be read in thread at all."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from ..fabrics import Fabric
from .masks import NOTHING, components, distance_inside, fill_from_neighbours, grow

# Lower letters are stitched with single lines, down to this part of the height at which letters look good.  Even lower ones can't be read.
READABLE = 0.66
# Single lines disappear in towels and plush
READABLE_ON_ROUGH = 0.8

# left, top, width, height, number of the component
Box = Tuple[int, int, int, int, int]


@dataclass
class Words:
    """A row of letters."""
    # mm
    height: float
    label: int
    # the pixels of the letters
    mask: np.ndarray


@dataclass
class SmallWords:
    """The letters which are not stitched like everything else."""
    # for each color the letters which get single lines
    thin: Dict[int, np.ndarray]
    # nobody could read them
    left_out: bool = False


def is_rough(fabric: Fabric) -> bool:
    return fabric.min_satin_width > 1.5


def readable_height(fabric: Fabric) -> float:
    return (READABLE_ON_ROUGH if is_rough(fabric) else READABLE) * fabric.min_letter_height


def find_words(labels: np.ndarray, count: int, ppm: float) -> List[Words]:
    """Letters have the same color, about the same height and stand in a row."""
    found = []
    for index in range(count):
        number, parts, stats = components(labels == index)
        if number > 4:
            pieces = [(*box, part) for part, box in enumerate(stats[1:, :4].tolist(), 1)]
            # small letters often touch each other
            boxes = [box for box in pieces if 0.8 * ppm < box[3] < 25 * ppm and box[2] < (12 if box[3] < 4 * ppm else 2.2) * box[3]]
            for row in _complete(_rows_of_letters(boxes), pieces):
                mask = np.isin(parts, [box[4] for box in row])
                words = Words(_height_of(row, mask) / ppm, index, mask)
                if _stands_on_a_line(row, words.height * ppm) and _stroke_width(mask) < 0.42 * words.height * ppm:
                    found.append(words)
    return found


def add_hairlines(words: List[Words], labels: np.ndarray, colors: np.ndarray, lab: np.ndarray, ppm: float) -> None:
    """Many letters have parts which are much thinner than thread, and without them an o becomes two lines and an e a c."""
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(0.25 * ppm) + 1,) * 2)
    for row in words:
        near = grow(row.mask, 0.6 * ppm) & ~row.mask
        ground = labels[near & (labels != NOTHING) & (labels != row.label)]
        if not len(ground) or not is_written(row, ppm):
            continue
        paper = colors[np.bincount(ground).argmax()]
        span = colors[row.label] - paper
        along = (lab - paper) @ span / max(float(span @ span), 1e-6)
        # neither the blurry edges of what is there already nor the gaps between letters
        hairs = near & (cv2.morphologyEx(along.astype(np.float32), cv2.MORPH_TOPHAT, window) > 0.2)
        hairs = grow(hairs, max(1.5, 0.12 * ppm)) & near
        row.mask |= hairs
        labels[hairs] = row.label


def take_out(labels: np.ndarray, words: List[Words], fabric: Fabric, ppm: float, background: int = NOTHING) -> SmallWords:
    """Removes small letters from the labels.  Those which can't be read stay there if there is nearly nothing else.

    background: the label of what will not be stitched.
    """
    result = SmallWords({})
    content = (labels != NOTHING) & (labels != background)
    # thick things in a row are windows or wheels
    small = [row for row in words if row.height < fabric.min_letter_height and is_written(row, ppm)]
    tiny = np.zeros(labels.shape, dtype=bool)
    for row in small:
        if row.height < readable_height(fabric):
            tiny |= row.mask
    if (content & ~tiny).sum() < 2 * tiny.sum():
        tiny[:] = False
    removed = tiny.copy()
    result.left_out = bool(tiny.any())
    for row in small:
        if row.height >= readable_height(fabric) and not is_rough(fabric):
            result.thin[row.label] = result.thin.get(row.label, False) | row.mask
            removed |= row.mask
    if removed.any():
        labels[:] = fill_from_neighbours(labels, grow(removed, 1.5))
    return result


def _stands_on_a_line(row: List[Box], height: float) -> bool:
    """Windows, tufts of hair and stones aren't as orderly as letters."""
    bottoms = np.array([box[1] + box[3] for box in sorted(row)], dtype=float)
    # words can also be in a bow
    neighbours = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(bottoms, 3, mode="edge"), 7), axis=1)
    return any((abs(bottoms - line) < 0.15 * height).mean() > 0.55 for line in (np.median(bottoms), neighbours))


def _stroke_width(mask: np.ndarray) -> float:
    distance = distance_inside(mask)
    ridge = mask & (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 0.001)
    return 2 * float(np.median(distance[ridge]))


def is_written(row: Words, ppm: float) -> bool:
    """Letters are made of lines."""
    return bool(2 * distance_inside(row.mask).max() < 0.42 * row.height * ppm)


def _rows_of_letters(boxes: List[Box]) -> List[List[Box]]:
    result: List[List[Box]] = []
    waiting = sorted(boxes)
    while waiting:
        row = [waiting.pop(0)]
        for box in list(waiting):
            if _follows(row[-1], box):
                row.append(box)
                waiting.remove(box)
        widths = np.array([box[2] for box in row])
        # a row of dots or stripes is not a word
        if len(row) >= 4 and np.ptp(widths) > 0.15 * widths.mean():
            result.append(row)
    return result


def _height_of(row: List[Box], mask: np.ndarray) -> float:
    """Of letters like a, e and m.  Whoever can read them can read the higher ones as well."""
    ink = mask.sum(axis=1)
    # small letters often touch each other, but only a few reach out of the others
    high = np.flatnonzero(ink > 0.45 * np.percentile(ink[ink > 0], 90))
    # in a bow or uphill the row is higher than its letters
    return min(float(np.ptp(high)) + 1, float(np.percentile([box[3] for box in row], 90)))


def _complete(rows: List[List[Box]], pieces: List[Box]) -> List[List[Box]]:
    """With everything else on the same line: broken letters, dots and the other words."""
    result: List[List[Box]] = []
    for row in rows:
        if any(row[0] in other for other in result):
            continue
        top, bottom = min(box[1] for box in row), max(box[1] + box[3] for box in row)
        height = bottom - top
        rest = [box for box in pieces if box not in row and top - 0.1 * height < box[1] + box[3] / 2 < bottom + 0.1 * height
                and box[3] < 1.3 * height and box[2] < 12 * height]
        while True:
            left, right = min(box[0] for box in row), max(box[0] + box[2] for box in row)
            near = [box for box in rest if left - 1.5 * height < box[0] + box[2] and box[0] < right + 1.5 * height]
            if not near:
                break
            row = row + near
            rest = [box for box in rest if box not in near]
        result.append(row)
    return result


def _follows(last: Box, box: Box) -> bool:
    height = max(last[3], box[3])
    gap = box[0] - (last[0] + last[2])
    same_line = abs(last[1] + last[3] - box[1] - box[3]) < 0.3 * height or abs(last[1] - box[1]) < 0.15 * height
    return same_line and min(last[3], box[3]) > 0.55 * height and -0.1 * height < gap < 1.2 * height

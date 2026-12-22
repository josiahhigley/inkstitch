# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Words in pictures: small letters need thin lines, and tiny ones can't be read in thread at all."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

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
            # small letters often touch each other
            boxes = [(*box, part) for part, box in enumerate(stats[1:, :4].tolist(), 1)
                     if 0.8 * ppm < box[3] < 25 * ppm and box[2] < (12 if box[3] < 4 * ppm else 2.2) * box[3]]
            for row in _rows_of_letters(boxes):
                found.append(Words(float(np.percentile([box[3] for box in row], 75)) / ppm, index, np.isin(parts, [box[4] for box in row])))
    return found


def take_out(labels: np.ndarray, words: List[Words], fabric: Fabric, background: int = NOTHING) -> SmallWords:
    """Removes small letters from the labels.  Those which can't be read stay there if there is nearly nothing else.

    background: the label of what will not be stitched.
    """
    result = SmallWords({})
    content = (labels != NOTHING) & (labels != background)
    # thick things in a row are windows or wheels
    small = [row for row in words if row.height < fabric.min_letter_height and _is_written(row.mask)]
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


def _is_written(mask: np.ndarray) -> bool:
    """Letters are made of lines."""
    _count, _parts, stats = components(mask)
    return bool(2 * distance_inside(mask).max() < 0.42 * np.median(stats[1:, 3]))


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


def _follows(last: Box, box: Box) -> bool:
    height = max(last[3], box[3])
    gap = box[0] - (last[0] + last[2])
    same_line = abs(last[1] + last[3] - box[1] - box[3]) < 0.3 * height or abs(last[1] - box[1]) < 0.15 * height
    return same_line and min(last[3], box[3]) > 0.55 * height and -0.1 * height < gap < 1.2 * height

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What somebody who wants to sew this should know."""

from typing import List, Optional

import numpy as np

from ..fabrics import Fabric
from .masks import NOTHING, components

UNREADABLE = "This picture couldn't be opened. Please save it again as PNG or JPG and add it once more."
EMPTY = "There is nothing to stitch in this picture: it is empty or has only one color."
ALL_BACKGROUND = "Everything here looked like background. Choose \"Keep the background\" to stitch the whole picture."


def about_details(lost: int) -> List[str]:
    if lost < 3:
        return []
    return [f"{lost} tiny details were left out, because thread is too thick for them."]


def about_words(height: Optional[float], thin: np.ndarray, fabric: Fabric, ppm: float) -> List[str]:
    """height: of the smallest letters.  thin: what is thinner than thread, because tiny letters have no color of their own."""
    heights = [height, height_of_words(np.where(thin, 0, NOTHING), 1, ppm)]
    height = min((height for height in heights if height is not None), default=None)
    if height is None or height >= fabric.min_letter_height:
        return []
    size = f"{height:.0f} mm" if height >= 1.5 else "only about 1 mm"
    return [f"The words in this picture are {size} high, that's very small for thread. They look much better if you type them with \"Add a name\"."]


def height_of_words(labels: np.ndarray, count: int, ppm: float) -> Optional[float]:
    """The height of the smallest letters in mm.  Letters have the same color, about the same height and stand in a row."""
    found = []
    for index in range(count):
        number, _parts, stats = components(labels == index)
        if number > 4:
            # small letters often touch each other
            boxes = np.array([box for box in stats[1:, :4].tolist() if 0.8 * ppm < box[3] < 25 * ppm
                              and box[2] < (12 if box[3] < 4 * ppm else 2.2) * box[3]], dtype=float)
            found += [height / ppm for height in _rows_of_letters(boxes)]
    return min(found) if found else None


def _rows_of_letters(boxes: np.ndarray) -> List[float]:
    result: List[float] = []
    waiting = boxes[np.argsort(boxes[:, 0])].tolist() if len(boxes) else []
    while waiting:
        row = [waiting.pop(0)]
        for box in list(waiting):
            if _follows(row[-1], box):
                row.append(box)
                waiting.remove(box)
        widths, heights = np.array(row)[:, 2], np.array(row)[:, 3]
        # a row of dots or stripes is not a word
        if len(row) >= 4 and np.ptp(widths) > 0.15 * widths.mean():
            result.append(float(np.percentile(heights, 75)))
    return result


def _follows(last: List[float], box: List[float]) -> bool:
    height = max(last[3], box[3])
    gap = box[0] - (last[0] + last[2])
    same_line = abs(last[1] + last[3] - box[1] - box[3]) < 0.3 * height or abs(last[1] - box[1]) < 0.15 * height
    return same_line and min(last[3], box[3]) > 0.55 * height and -0.1 * height < gap < 1.2 * height


def about_nothing(labels: np.ndarray, removed: bool) -> List[str]:
    if (labels != NOTHING).any():
        return []
    return [ALL_BACKGROUND if removed else EMPTY]

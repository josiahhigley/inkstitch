# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Clean up a picture of labels: no specks, no thin stripes at edges, and lines separated from areas."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .colors import distance
from .skeleton import thin

# Labels are uint8
HOLE = 255


@dataclass
class Limits:
    """What is large enough to be stitched, in mm and mm²."""
    # smaller areas are merged into what is around them
    area: float
    # unless they are clearly different from it, like the pupil of an eye
    detail_area: float
    # narrower lines are left out
    line_width: float
    # details of outlines which are smaller than this are removed
    smoothing: float

    @classmethod
    def for_detail(cls, detail: float) -> 'Limits':
        detail = float(np.clip(detail, 0, 1))

        def between(low: float, middle: float, high: float) -> float:
            return float(np.interp(detail, [0, 0.5, 1], [low, middle, high]))

        return cls(between(14, 5, 2.5), between(4, 1.4, 0.7), between(0.5, 0.25, 0.15), between(0.6, 0.35, 0.25))


def fill_holes(labels: np.ndarray, reach: Optional[float] = None) -> np.ndarray:
    """Give the pixels with HOLE the label of the closest other pixel, or 0 if it is further away than reach (pixels)."""
    holes = labels == HOLE
    if not holes.any():
        return labels
    if holes.all():
        return np.zeros_like(labels)
    steps, nearest = cv2.distanceTransformWithLabels(holes.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    table = np.zeros(int(nearest.max()) + 1, dtype=np.uint8)
    known = ~holes
    table[nearest[known]] = labels[known]
    result = np.where(holes, table[nearest], labels)
    if reach is not None:
        result[holes & (steps > reach)] = 0
    return result


def components(mask: np.ndarray, connectivity: int = 8) -> Tuple[int, np.ndarray, np.ndarray]:
    count, labels, stats, _centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    return count, labels, stats


def remove_specks(labels: np.ndarray, palette: np.ndarray, scale: float, limits: Limits, contrast: float = 22.0) -> Tuple[np.ndarray, int]:
    """Merge areas which are too small into the most similar neighbor.  Returns the number of details which are really lost."""
    labels = labels.copy()
    lost = 0
    for limit in (0.25, 1.0):
        for label in range(0, len(palette) + 1):
            count, parts, stats = components(labels == label, 4 if label == 0 else 8)
            sizes = stats[:, cv2.CC_STAT_AREA] / scale ** 2
            small = np.flatnonzero(sizes < limit * limits.area)
            for part in small[np.argsort(sizes[small])]:
                if part == 0:
                    continue
                left, top, width, height = stats[part, :4]
                window = (slice(max(0, top - 2), top + height + 2), slice(max(0, left - 2), left + width + 2))
                mask = parts[window] == part
                ring = (cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~mask
                around = np.bincount(labels[window][ring], minlength=len(palette) + 1).astype(float)
                around[label] = 0
                if not around.any():
                    continue
                differences = np.full(len(palette) + 1, 40.0)
                if label:
                    differences[1:] = distance(palette[label - 1], palette)
                thickness = 2 * float(cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5).max()) / scale
                stands_out = float((differences * around).sum() / around.sum()) > contrast
                # the hole of a small letter
                if label == 0 and sizes[part] >= 0.4 * limits.detail_area and thickness > 0.6:
                    continue
                if stands_out and sizes[part] >= limits.detail_area and thickness > 0.75:
                    continue
                # lines are thin, but long enough to be seen
                if stands_out and label and thickness > max(limits.line_width, 0.3) and sizes[part] / max(thickness, 0.1) > 5:
                    continue
                lost += bool(stands_out and label and sizes[part] > 0.35 and thickness > 0.35)
                target = int(np.argmax(around / (differences + 6)))
                labels[window][mask] = target
    return labels, lost


def remove_edge_stripes(labels: np.ndarray, palette: np.ndarray, width: float) -> np.ndarray:
    """Soft edges between two colors look like a thin stripe of a third color: divide it between both.

    width: stripes up to this many pixels are removed
    """
    labels = labels.copy()
    radius = width / 2
    for label in range(1, len(palette) + 1):
        mask = labels == label
        if not mask.any():
            continue
        steps = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        wide = steps > radius
        core = cv2.distanceTransform((~wide).astype(np.uint8), cv2.DIST_L2, 5) <= radius + 1.5
        count, parts, stats = components(mask & ~core)
        for part in range(1, count):
            left, top, columns, rows = stats[part, :4]
            window = (slice(max(0, top - 2), top + rows + 2), slice(max(0, left - 2), left + columns + 2))
            here = parts[window] == part
            ring = (cv2.dilate(here.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~here
            around = np.bincount(labels[window][ring], minlength=len(palette) + 1)
            around[label] = 0
            neighbors = np.argsort(-around)[:2]
            if around[neighbors[1]] < 0.2 * around[neighbors[0]]:
                continue
            if 0 in neighbors:
                # the background has no color of its own here
                between = True
            else:
                one, two, own = palette[neighbors[0] - 1], palette[neighbors[1] - 1], palette[label - 1]
                between = float(np.linalg.norm(own - one) + np.linalg.norm(own - two)) < 1.12 * float(np.linalg.norm(one - two))
            if between:
                area = labels[window]
                area[here] = HOLE
    return fill_holes(labels)


@dataclass
class LineWork:
    """The lines of one color."""
    label: int
    # everything with this color which belongs to lines
    mask: np.ndarray
    # wide areas of the same color where lines start
    wide: np.ndarray


def separate_lines(labels: np.ndarray, palette: np.ndarray, scale: float, ink_width: float, other_width: float) -> Tuple[np.ndarray, List[LineWork]]:
    """Take lines out of the picture.  Returns the labels with HOLE where lines are, and the lines.

    ink_width, other_width: how wide lines can be (mm), for dark outlines and for other colors
    """
    result = labels.copy()
    lines = []
    for label in range(1, len(palette) + 1):
        mask = labels == label
        if mask.sum() < 0.4 * scale ** 2:
            continue
        ink = _is_ink(labels, mask, palette, label)
        radius = (ink_width if ink else other_width) / 2 * scale
        steps = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        core = steps > radius
        wide = mask & (cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5) <= radius + 1.0) if core.any() else core
        near_wide = cv2.dilate(wide.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        count, parts, stats = components(mask & ~wide)
        chosen = np.zeros(count, dtype=bool)
        for part in range(1, count):
            area = stats[part, cv2.CC_STAT_AREA]
            left, top, columns, rows = stats[part, :4]
            window = (slice(top, top + rows), slice(left, left + columns))
            here = parts[window] == part
            thickness = 2 * float(np.percentile(steps[window][here], 97))
            length = area / max(thickness * 0.85, 1)
            contact = here & near_wide[window]
            if contact.any() and not ink:
                # a narrow part of an area is stitched together with it
                continue
            if contact.any():
                _count, _pieces, contacts = components(contact)
                widest = float(np.hypot(contacts[1:, cv2.CC_STAT_WIDTH], contacts[1:, cv2.CC_STAT_HEIGHT]).max())
                chosen[part] = widest < 1.5 * radius and widest < 2.2 * thickness and length > 1.6 * thickness and length > 1.5 * scale
            else:
                chosen[part] = length > (2.2 if ink else 3.0) * thickness and length > 2.0 * scale and \
                    (ink or _is_even(here, steps[window]))
        line_mask = chosen[parts]
        if line_mask.any():
            lines.append(LineWork(label, line_mask, wide))
            result[line_mask] = HOLE
    return result, lines


def _is_even(mask: np.ndarray, steps: np.ndarray) -> bool:
    """Does a stripe have the same width everywhere?"""
    middle = steps[thin(mask)]
    return len(middle) > 0 and float(np.percentile(middle, 15)) > 0.6 * float(np.percentile(middle, 85))


def _is_ink(labels: np.ndarray, mask: np.ndarray, palette: np.ndarray, label: int) -> bool:
    """Is this a color outlines are drawn with: darker than what is around it?"""
    lightness = palette[label - 1][0]
    if lightness > 62:
        return False
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~mask
    around = np.bincount(labels[ring], minlength=256).astype(float)
    # the background is usually light
    others = np.concatenate([[90.0], palette[:, 0]])
    around = around[:len(others)]
    if not around.sum():
        return False
    return float((around * (others - lightness)).sum() / around.sum()) > 18

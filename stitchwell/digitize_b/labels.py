# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Give every pixel its thread, with exact edges and without the blends between two colors."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .colors import choose_threads, difference, nearest, to_lab, to_rgb
from .picture import Picture

# where nothing is stitched
NOTHING = -1


@dataclass
class LabelMap:
    # index of the thread for each pixel, NOTHING where the fabric stays visible
    labels: np.ndarray
    # Lab colors of the threads
    palette: np.ndarray
    pixels_per_mm: float


def disk(radius: float) -> np.ndarray:
    size = max(1, int(round(radius)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1, 2 * size + 1))


def flat_labels(picture: Picture, count: int, enlarged: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Labels, palette and the clean picture (Lab) for clip art.

    Only pixels in the middle of areas and lines decide about the colors.  Each pixel of an edge then gets one of the colors
    which are really there next to it, so blurry edges and JPEG artifacts don't turn into stripes of a color in between.
    enlarged: how much a small picture was blown up.
    """
    enlarged = max(enlarged, 1.0)
    lab = to_lab(cv2.bilateralFilter(picture.rgb, 7, 22, 3))
    if enlarged > 1.3:
        lab = cv2.GaussianBlur(lab, (0, 0), 0.45 * enlarged)
    opaque = np.ones(picture.size, dtype=bool) if picture.opaque is None else picture.opaque
    reach = 5 * enlarged + 2
    flat = _without_specks((_range(lab, 3).max(axis=2) < max(1.6, 5.0 / enlarged)) & opaque, round(20 * enlarged))
    if flat.sum() < 0.05 * opaque.sum():
        flat = opaque.copy()
    lines = _without_specks(_middle_of_lines(lab, enlarged) & opaque & ~flat, round(12 * enlarged))
    palette = _palette(lab, flat, lines, count, enlarged)

    core_labels = np.full(picture.size, NOTHING, dtype=np.int32)
    core_labels[flat] = nearest(lab[flat], palette)
    line_labels = np.full(picture.size, NOTHING, dtype=np.int32)
    line_labels[lines] = nearest(lab[lines], palette)
    kernel = disk(reach)
    for index in range(len(palette)):
        # lines only have to tell about colors which can't be seen in a flat area next to them
        news = (line_labels == index) & (cv2.dilate((core_labels == index).astype(np.uint8), kernel) == 0)
        core_labels[_without_specks(news, round(12 * enlarged))] = index
    # JPEG stores colors with less detail than brightness
    labels = _label_edges(lab, core_labels, palette, reach, opaque, 1.0 if enlarged < 1.3 else 0.5)
    labels[~opaque] = NOTHING
    return labels, palette, lab


def _palette(lab: np.ndarray, flat: np.ndarray, lines: np.ndarray, count: int, enlarged: float) -> np.ndarray:
    """The threads for flat areas and for lines, without colors which are only blends at the edges."""
    core = flat | lines
    weights = np.where(flat, 1.0, 0.4)[core]
    colors = lab[core]
    # areas which are wider than a blurry edge are certainly not blends
    solid = cv2.erode(flat.astype(np.uint8), disk(1.5 * enlarged))[core] > 0
    candidates = choose_threads(colors, weights, max(count + 4, 12), accent=0.25)
    index = nearest(colors, candidates)
    wide = np.bincount(index[solid], minlength=len(candidates)) > 40 * enlarged
    tolerance = 26.0 if enlarged < 1.3 else 50.0
    real = [number for number in range(len(candidates)) if wide[number] or not _is_blend(
        candidates[number], [candidates[other] for other in range(len(candidates)) if other != number and wide[other]], tolerance)]
    if not real:
        return choose_threads(colors, weights, count)
    chosen = np.isin(index, real)
    return choose_threads(colors[chosen], weights[chosen], count)


def _is_blend(color: np.ndarray, others: List[np.ndarray], tolerance: float) -> bool:
    # pictures are resized and blurred in RGB, so blends are on a straight line there
    color, others = to_rgb(color), [to_rgb(other) for other in others]
    for first in range(len(others)):
        for second in range(first):
            start, step = others[first], others[second] - others[first]
            length = float(step @ step)
            position = float((color - start) @ step) / max(length, 1e-6)
            if 0.05 < position < 0.95 and np.linalg.norm(start + position * step - color) < tolerance:
                return True
    return False


def _range(lab: np.ndarray, size: int) -> np.ndarray:
    kernel = np.ones((size, size), np.uint8)
    return cv2.dilate(lab, kernel) - cv2.erode(lab, kernel)


def _middle_of_lines(lab: np.ndarray, enlarged: float) -> np.ndarray:
    """Pixels where a thin line has its real color: darker, brighter or more colorful than everything on both sides."""
    size = 2 * int(round(enlarged)) + 3
    kernel = np.ones((size, size), np.uint8)
    lowest, highest = cv2.erode(lab, kernel), cv2.dilate(lab, kernel)
    wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * size + 1, 4 * size + 1))
    result = np.zeros(lab.shape[:2], dtype=bool)
    for channel in range(3):
        plane = lab[:, :, channel]
        dark = cv2.morphologyEx(plane, cv2.MORPH_CLOSE, wide) - plane
        bright = plane - cv2.morphologyEx(plane, cv2.MORPH_OPEN, wide)
        result |= (plane <= lowest[:, :, channel] + 2) & (dark > 14)
        result |= (plane >= highest[:, :, channel] - 2) & (bright > 14)
    return result


def _without_specks(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    _count, parts, stats, _centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    good = stats[:, cv2.CC_STAT_AREA] >= min_pixels
    good[0] = False
    return good[parts]


def _label_edges(lab: np.ndarray, core_labels: np.ndarray, palette: np.ndarray, reach: float, opaque: np.ndarray,
                 color_weight: float) -> np.ndarray:
    """Give the pixels between the cores the most similar of the colors which are close by."""
    best = np.full(lab.shape[:2], np.inf, dtype=np.float32)
    labels = np.full(lab.shape[:2], NOTHING, dtype=np.int32)
    kernel = disk(reach)
    for index, color in enumerate(palette):
        own = (core_labels == index).astype(np.uint8)
        if not own.any():
            continue
        distance = np.sqrt((((lab - color) * np.array([1, color_weight, color_weight], dtype=np.float32)) ** 2).sum(axis=2))
        distance[cv2.dilate(own, kernel) == 0] = np.inf
        better = distance < best
        best[better], labels[better] = distance[better], index
    return fill_from_neighbours(labels, (labels == NOTHING) & opaque)


def smoothed(labels: np.ndarray, sigma: float) -> np.ndarray:
    """Round off the staircase and the noise of edges, without gaps between neighbours."""
    if sigma < 0.4:
        return labels
    best = np.zeros(labels.shape, dtype=np.float32)
    result = labels.copy()
    for label in np.unique(labels):
        share = cv2.GaussianBlur((labels == label).astype(np.float32), (0, 0), sigma)
        better = share > best
        best[better], result[better] = share[better], label
    return result


def parts_of(labels: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Connected areas of the same label: count, map, label of each part, stats of OpenCV.  Part 0 is unused."""
    parts = np.zeros(labels.shape, dtype=np.int32)
    part_labels = [NOTHING]
    all_stats = [np.zeros((1, 5), dtype=np.int32)]
    count = 1
    for label in np.unique(labels):
        number, own, stats, _centers = cv2.connectedComponentsWithStats((labels == label).astype(np.uint8), connectivity=4)
        parts = np.where(own > 0, own + count - 1, parts)
        part_labels += [int(label)] * (number - 1)
        all_stats.append(stats[1:])
        count += number - 1
    return count, parts, np.array(part_labels), np.concatenate(all_stats)


def fill_from_neighbours(labels: np.ndarray, unknown: np.ndarray, allowed: Optional[np.ndarray] = None) -> np.ndarray:
    """Replace unknown pixels by the label of the closest known one."""
    known = ~unknown if allowed is None else ~unknown & allowed
    if not known.any() or not unknown.any():
        return labels
    _distance, index = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    values = np.zeros(index.max() + 1, dtype=labels.dtype)
    values[index[known]] = labels[known]
    return np.where(unknown, values[index], labels)


def contrast(palette: np.ndarray, label1: int, label2: int) -> float:
    if label1 < 0 or label2 < 0:
        return 100.0
    return float(difference(palette[label1], palette[label2]))

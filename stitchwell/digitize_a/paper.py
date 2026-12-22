# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Drawings on paper which were photographed with a phone: shadows, creases, and the table at the edge of the picture."""

from typing import Optional, Tuple

import cv2
import numpy as np

from .colors import find_palette, to_lab
from .regions import HOLE, components, fill_holes

# This part of the picture has to be empty paper
PAPER = 0.8
# Paper is not a strong color
MAX_CHROMA = 32.0
# How much darker than the paper something has to be: a line needs a clear part, and then its pale edge belongs to it as well
CLEAR, PALE = 0.70, 0.84


def even_paper(rgb: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The drawing on evenly white paper, and where the paper is.  None: this is not a drawing on paper."""
    height, width = rgb.shape[:2]
    factor = 420 / max(height, width)
    small = cv2.resize(rgb, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    # lines are thin, so the typical color around them is the paper
    paper = cv2.medianBlur(small, 35)
    lightness = cv2.GaussianBlur(to_lab(paper)[..., 0], (0, 0), 2)
    typical = float(np.percentile(lightness, 70))
    is_paper = lightness > 0.62 * typical
    _count, parts, stats = components(is_paper, 4)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    is_paper = parts == largest
    if is_paper.mean() < 0.6 or typical < 45:
        return None
    # the edge of the paper is not straight, stay away from it
    is_paper = cv2.erode(np.pad(is_paper, 1, mode="edge").astype(np.uint8), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0

    big = cv2.resize(paper, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    inside = cv2.resize(is_paper.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    even = np.clip(rgb.astype(np.float32) / np.maximum(big, 8) * 246, 0, 255)
    even[~inside] = 246
    dark = even.min(axis=-1) / 246
    chroma = np.hypot(*np.moveaxis(to_lab(paper)[..., 1:], -1, 0))
    if (dark[inside] > 0.9).mean() < PAPER or float(np.median(chroma)) > MAX_CHROMA:
        return None
    return even.astype(np.uint8), inside


def pens(lab: np.ndarray, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """The colors of the pens.  How hard somebody has pressed doesn't matter, only the hue and very different lightness."""
    flat = lab * np.array([0.15, 1.0, 1.0])
    palette, share = find_palette(flat, np.ones(len(flat)), count, same_color=9.0)
    nearest = np.linalg.norm(flat[:, None] - palette[None], axis=-1).argmin(axis=1)
    result = []
    for index in range(len(palette)):
        own = lab[nearest == index]
        if len(own):
            # the darker half
            result.append(np.median(own[own[:, 0] <= np.median(own[:, 0])], axis=0))
    return np.array(result), share


def ink_labels(even: np.ndarray, inside: np.ndarray, scale: float, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Labels and palette for the lines of a drawing."""
    smooth = cv2.GaussianBlur(even, (0, 0), max(0.6, 0.09 * scale))
    dark = smooth.min(axis=-1).astype(np.float32) / 246
    pale = dark < PALE
    parts_count, parts, stats = components(pale)
    clear = np.bincount(parts[dark < CLEAR], minlength=parts_count)
    keep = (clear > 0.15 * stats[:, cv2.CC_STAT_AREA]) & (stats[:, cv2.CC_STAT_AREA] > 0.8 * scale ** 2)
    # shadows and stains at the edge of the paper
    keep[np.unique(parts[cv2.dilate((~inside).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0])] = False
    keep[0] = False
    ink = keep[parts]
    # lines which were drawn twice become one
    size = max(3, 2 * int(round(0.35 * scale)) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0

    labels = np.zeros(even.shape[:2], dtype=np.uint8)
    if not ink.any():
        return labels, np.empty((0, 3))
    lab = to_lab(smooth)
    # Lines which were drawn quickly are pale in some places.  Only their darkest places have the color of the pen.
    darkest = cv2.blur(cv2.erode(dark, np.ones((size, size), np.uint8)), (size, size))
    middle = ink & (dark < CLEAR) & (dark <= darkest + 0.05)
    if middle.sum() < 30:
        middle = ink
    palette, _share = pens(lab[middle], max(1, min(count, 4)))
    # a pen is darker than its lines look from far away
    weights = np.array([0.15, 1.0, 1.0])
    nearest = np.linalg.norm((lab[:, :, None] - palette[None, None]) * weights, axis=-1).argmin(axis=-1).astype(np.uint8) + 1
    labels = np.where(middle, nearest, HOLE).astype(np.uint8)
    labels = fill_holes(labels)
    around = int(4 * scale) | 1
    # the most common color around each place, so that lines don't change their color all the time
    votes = np.stack([cv2.blur((labels == label).astype(np.float32) * middle, (around, around)) for label in range(1, len(palette) + 1)])
    return np.where(ink, votes.argmax(axis=0) + 1, 0).astype(np.uint8), palette

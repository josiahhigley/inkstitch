# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Find what doesn't belong to the subject.  White inside of the subject (eyes, teeth, a white belly) stays."""

from typing import Optional, Tuple

import cv2
import numpy as np

from .colors import distance, typical_color

# A plain background has to fill at least this part of the edge of the picture
PLAIN_FRAME = 0.6
DIRECTIONS = 48
# White which is surrounded in this part of all directions belongs to the subject.  It has to contain a place with more than CORE.
SURROUNDED = 0.78
CORE = 0.90
# The way out has to be narrow: the area has to be larger than this many squares as wide as the opening.
# Otherwise it is only a notch, like the space between two legs.
MIN_AREA_FOR_OPENING = 2.0
# Look this far into each direction (part of the longer side)
REACH = 0.42


def plain_background(lab: np.ndarray, noisy: bool) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The color of a plain background and where the picture has this color.  None: there is no plain background."""
    height, width = lab.shape[:2]
    border = max(2, round(max(height, width) * 0.012))
    frame = np.concatenate([lab[:border].reshape(-1, 3), lab[-border:].reshape(-1, 3),
                            lab[border:-border, :border].reshape(-1, 3), lab[border:-border, -border:].reshape(-1, 3)])
    sample = frame[::max(1, len(frame) // 4000)]
    # the color with the most similar ones around it
    candidates = sample[::max(1, len(sample) // 60)]
    close = (np.linalg.norm(sample[:, None] - candidates[None], axis=-1) < 8).sum(axis=0)
    color = typical_color(sample, candidates[int(close.argmax())], 9.0)
    tolerance = 9.0 if noisy else 2.5
    if (distance(frame, color) < tolerance).mean() < PLAIN_FRAME:
        return None
    return color, distance(lab, color) < tolerance


def _rotated(size: Tuple[int, int], angle: float) -> Tuple[np.ndarray, np.ndarray, int]:
    height, width = size
    side = int(np.ceil(np.hypot(height, width))) + 2
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    matrix[:, 2] += (side / 2 - width / 2, side / 2 - height / 2)
    return matrix, cv2.invertAffineTransform(matrix), side


def surrounded(blocked: np.ndarray) -> np.ndarray:
    """For each pixel the part of all directions (0 to 1) in which something is not far away."""
    height, width = blocked.shape
    factor = min(1.0, 260 / max(height, width))
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    small = cv2.resize(blocked.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    # thin lines have to stay closed
    small = cv2.dilate((small > 0.2).astype(np.uint8), np.ones((2, 2), np.uint8))
    reach = REACH * max(size)
    total = np.zeros(small.shape, dtype=np.float32)
    for number in range(DIRECTIONS // 2):
        there, back, side = _rotated(small.shape, 180.0 * number / (DIRECTIONS // 2))
        turned = cv2.warpAffine(small, there, (side, side), flags=cv2.INTER_NEAREST) > 0
        columns = np.broadcast_to(np.arange(side, dtype=np.float32), turned.shape)
        last = np.maximum.accumulate(np.where(turned, columns, -np.inf), axis=1)
        following = np.minimum.accumulate(np.where(turned, columns, np.inf)[:, ::-1], axis=1)[:, ::-1]
        hits = (columns - last < reach).astype(np.float32) + (following - columns < reach)
        total += cv2.warpAffine(hits, there, (small.shape[1], small.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    total = cv2.GaussianBlur(total / DIRECTIONS, (0, 0), 3.0)
    return cv2.resize(total, (width, height), interpolation=cv2.INTER_LINEAR)


def _components(mask: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
    count, labels, stats, _centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    return count, labels, stats


def outside_of_subject(lab: np.ndarray, plain: np.ndarray, flat: np.ndarray, is_line_width: float) -> np.ndarray:
    """The part of a plain colored area which is background and not a part of the subject.

    is_line_width: thinner things (pixels) are lines.  The paper inside of a pure line drawing or of letters stays free.
    """
    subject = ~plain
    noise = max(9, round(plain.size * 1.5e-5))
    count, labels, stats = _components(subject)
    subject &= ~np.isin(labels, np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < noise))
    share = surrounded(subject)

    paper = ~subject
    count, labels, _stats = _components(paper)
    frame = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    closed = np.ones(count, dtype=bool)
    closed[frame] = False
    # everything behind closed lines
    inside = closed[labels] & paper

    # what reaches the edge through a gap is only a part of the subject if it is surrounded well
    radius = max(2, round(max(lab.shape) * 0.012))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    open_paper = paper & ~inside
    deep = cv2.morphologyEx((open_paper & (share >= SURROUNDED)).astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    count, labels, stats = _components(deep)
    has_core = np.zeros(count, dtype=bool)
    has_core[np.unique(labels[deep & (share >= CORE)])] = True
    # the edge where it is open to the rest of the paper, not counting corners which only the opening has made round
    rest = cv2.erode((open_paper & ~deep).astype(np.uint8), np.ones((3, 3), np.uint8))
    rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, kernel)
    border = deep & (cv2.dilate(rest, np.ones((7, 7), np.uint8)) > 0)
    opening = np.bincount(labels[border], minlength=count) / 2.0
    keep = has_core & (stats[:, cv2.CC_STAT_AREA] > np.maximum(noise, MIN_AREA_FOR_OPENING * opening ** 2))
    keep[0] = False
    deep = keep[labels]
    # back to the lines, the opening has made corners round
    deep |= (cv2.dilate(deep.astype(np.uint8), kernel) > 0) & open_paper & (share >= SURROUNDED + 0.04)
    if deep.any():
        # there is no line to follow at the opening, so use a smooth one
        sigma = max(lab.shape) * 0.03
        weight = cv2.GaussianBlur(open_paper.astype(np.float32), (0, 0), sigma)
        deep = open_paper & (cv2.GaussianBlur(deep.astype(np.float32), (0, 0), sigma) > 0.5 * weight)
    inside |= deep

    return ~subject & ~_without_paper_in_line_art(lab, subject, inside, flat, is_line_width)


def _without_paper_in_line_art(lab: np.ndarray, subject: np.ndarray, inside: np.ndarray, flat: np.ndarray, line_width: float) -> np.ndarray:
    """Nobody wants white stitches inside of the letter A or in a plain outline drawing."""
    count, things, stats = _components(subject)
    thickness = np.zeros(count)
    np.maximum.at(thickness, things.ravel(), cv2.distanceTransform(subject.astype(np.uint8), cv2.DIST_L2, 5).ravel())
    is_line_art = np.zeros(count, dtype=bool)
    for thing in range(1, count):
        left, top, width, height = stats[thing, :4]
        window = (slice(top, top + height), slice(left, left + width))
        mask = things[window] == thing
        solid = mask & flat[window]
        colors = lab[window][solid if solid.sum() > 20 else mask]
        colors = colors[::max(1, len(colors) // 3000)]
        main = np.median(colors, axis=0)
        one_color = (distance(colors, main) > 14).mean() < 0.04
        is_line_art[thing] = one_color and 2 * thickness[thing] < line_width

    count, areas, _stats = _components(inside)
    grown = cv2.dilate(things.astype(np.float32) * 0 + is_line_art[things], np.ones((7, 7), np.uint8)) > 0
    other = cv2.dilate((subject & ~is_line_art[things]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(areas[other & inside])] = True
    keep[np.setdiff1d(np.unique(areas), np.unique(areas[(grown | other) & inside]))] = True
    keep[0] = False
    return keep[areas]

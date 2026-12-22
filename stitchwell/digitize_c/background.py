# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Find what is behind the subject.  Things inside of the subject stay, even if they have the color of the background."""

from typing import Optional

import cv2
import numpy as np

from .. import native
from .masks import closed, components, distance_inside, grow, opened, parts_of
from .picture import Picture

# this much of the edge of the picture has to look the same to be a plain background
PLAIN_SHARE = 0.6
PLAIN_TOLERANCE = 9.0


def plain_color(picture: Picture, wanted: bool = False) -> Optional[np.ndarray]:
    """The color (Lab) of the background, if it has only one."""
    lab = cv2.GaussianBlur(picture.lab, (0, 0), 1.0)
    margin = 3
    edge = np.concatenate([lab[margin], lab[-1 - margin], lab[:, margin], lab[:, -1 - margin]])
    color = _most_common(edge)
    share = (np.linalg.norm(edge - color, axis=1) < PLAIN_TOLERANCE).mean()
    return color if share > (0.3 if wanted else PLAIN_SHARE) else None


def _most_common(colors: np.ndarray) -> np.ndarray:
    cells, index, counts = np.unique(np.round(colors / 6), axis=0, return_inverse=True, return_counts=True)
    start = colors[index.ravel() == counts.argmax()].mean(axis=0)
    return np.median(colors[np.linalg.norm(colors - start, axis=1) < PLAIN_TOLERANCE], axis=0)


def outside_of(same: np.ndarray, pixels_per_mm: float) -> np.ndarray:
    """The part of the background color which can be reached from the edge.

    Outlines of drawings have gaps.  A bay is inside of the subject, if it is clearly wider than its entrance.
    """
    outside = _reachable(same)
    if not outside.any():
        return outside
    # What is outside of the picture is background too
    margin = round(0.07 * max(same.shape))
    distance = distance_inside(np.pad(outside, margin, constant_values=True))
    distance[:margin] = distance[-margin:] = distance[:, :margin] = distance[:, -margin:] = margin
    inside = np.zeros(distance.shape, dtype=bool)
    radius = 0.4 * pixels_per_mm
    while radius < 0.06 * max(same.shape):
        _count, rooms, _stats = components(distance > radius)
        for box, part, _area in parts_of((rooms > 0) & (rooms != rooms[0, 0])):
            widest = float((distance[box] * part).max())
            if widest < max(1.2 * radius, 1.2 * pixels_per_mm):
                continue
            room = np.zeros(distance.shape, dtype=bool)
            room[box] = part
            room = grow(room, radius * 1.05)
            if widest > 1.9 * radius or 2 * radius < 0.12 * _length_around(room):
                inside |= room
        radius *= 1.25
    inside = inside[margin:-margin, margin:-margin]
    # corners of a room can only be reached through the room
    return _reachable(outside & ~inside)


def _reachable(mask: np.ndarray) -> np.ndarray:
    _count, parts, _stats = components(mask, diagonal=False)
    return np.isin(parts, _touching_edge(parts))


def _length_around(mask: np.ndarray) -> float:
    contours, _hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cv2.arcLength(contour, True) for contour in contours)


def _touching_edge(parts: np.ndarray) -> np.ndarray:
    found = np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))
    return found[found > 0]


def photo_subject(picture: Picture, path: str, crop: Optional[list], wanted: bool) -> Optional[np.ndarray]:
    """The mask of the subject of a photo.  None: there is no clear subject."""
    mask = _subject_of_system(picture, path, crop)
    if mask is None:
        mask = _grab_cut(picture, wanted)
    return mask


def _subject_of_system(picture: Picture, path: str, crop: Optional[list]) -> Optional[np.ndarray]:
    mask = native.subject_mask(path)
    if mask is None:
        return None
    if crop and len(crop) == 4:
        height, width = mask.shape[:2]
        mask = mask[round(crop[1] * height):round(crop[3] * height), round(crop[0] * width):round(crop[2] * width)]
    if not mask.size:
        return None
    height, width = picture.size
    result = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA) > 127
    return result if 0.03 < result.mean() < 0.97 else None


def _grab_cut(picture: Picture, wanted: bool) -> Optional[np.ndarray]:
    scale = 320 / max(picture.size)
    rgb = cv2.resize(picture.rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.resize(picture.lab, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = lab.shape[:2]
    likely = _saliency(lab)
    mask = np.where(likely > 0.5, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    # The subject may touch the lower edge of the picture, like a portrait does
    side = max(2, round(0.02 * width))
    calm = likely < 0.5
    for border in (np.s_[:side, :], np.s_[:, :side], np.s_[:, -side:], np.s_[-side:, :]):
        mask[border][calm[border]] = cv2.GC_BGD
    mask[likely > 0.92] = cv2.GC_FGD
    if not (mask == cv2.GC_BGD).any() or not np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).any():
        return None
    cv2.setRNGSeed(1)
    models = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(cv2.bilateralFilter(rgb, 7, 30, 5)[:, :, ::-1].copy(), mask, None, *models, 6, cv2.GC_INIT_WITH_MASK)
    subject = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    subject = _main_parts(closed(opened(subject, 0.008 * width), 0.012 * width))
    if not _is_convincing(lab, subject, wanted):
        return None
    subject = _main_parts(_joined(subject))
    full = cv2.resize(cv2.GaussianBlur(subject.astype(np.float32), (0, 0), 1.2), (picture.size[1], picture.size[0]), interpolation=cv2.INTER_CUBIC)
    return full > 0.5


def _saliency(lab: np.ndarray) -> np.ndarray:
    """What differs from the edge of the picture and is close to its center, 0...1."""
    height, width = lab.shape[:2]
    smooth = cv2.bilateralFilter(lab, 9, 12, 7)
    depth = max(3, round(0.05 * min(height, width)))
    # the lower edge often belongs to the subject
    edge = np.concatenate([smooth[:depth].reshape(-1, 3), smooth[:, :depth].reshape(-1, 3), smooth[:, -depth:].reshape(-1, 3)])
    cv2.setRNGSeed(1)
    _error, index, centers = cv2.kmeans(edge.astype(np.float32), 5, np.empty(0, dtype=np.int32),
                                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(index.ravel(), minlength=len(centers)) / len(index)
    distance = np.full((height, width), 1e3, dtype=np.float32)
    for center, share in zip(centers, shares):
        # A color which is rare at the edge says less about the background
        distance = np.minimum(distance, np.linalg.norm(smooth - center, axis=2) + 25 * max(0.0, 0.1 - share) / 0.1)
    y, x = np.mgrid[0:height, 0:width]
    middle = np.exp(-(((x / width - 0.5) / 0.38) ** 2 + ((y / height - 0.52) / 0.42) ** 2) ** 1.5)
    score = np.clip(distance / 35, 0, 1) * 0.6 + 0.4 * middle
    score = cv2.GaussianBlur(score.astype(np.float32), (0, 0), 0.015 * width)
    low, high = np.percentile(score, (5, 95))
    return np.clip((score - low) / max(high - low, 1e-6), 0, 1)


def _main_parts(mask: np.ndarray) -> np.ndarray:
    result = np.zeros(mask.shape, dtype=bool)
    parts = sorted(parts_of(mask), key=lambda part: -part[2])
    for box, part, area in parts:
        if area >= 0.12 * parts[0][2]:
            result[box] |= part
    # holes in the subject are a mistake most of the time
    _count, holes, stats = components(~result)
    for index in range(1, len(stats)):
        if stats[index, cv2.CC_STAT_AREA] < 0.05 * mask.size and index not in _touching_edge(holes):
            result[holes == index] = True
    return result


def _joined(subject: np.ndarray) -> np.ndarray:
    """A dark collar can look like the background, but a head doesn't float above its body."""
    result = subject.copy()
    height = subject.shape[0]
    pieces = [(box, part) for box, part, area in parts_of(subject) if area > 0.01 * subject.size]
    for upper_box, upper in pieces:
        for lower_box, lower in pieces:
            left, right = max(upper_box[1].start, lower_box[1].start), min(upper_box[1].stop, lower_box[1].stop)
            if upper_box[0].start >= lower_box[0].start or right - left < 0.5 * min(upper.shape[1], lower.shape[1]):
                continue
            bottom = upper_box[0].start + upper.shape[0]
            for column in range(left, right):
                rows_above = np.flatnonzero(upper[:, column - upper_box[1].start])
                # below the chin, but not below the hair
                if len(rows_above) and upper_box[0].start + rows_above[-1] < bottom - 0.03 * height:
                    continue
                rows_below = np.flatnonzero(lower[:, column - lower_box[1].start])
                if len(rows_above) and len(rows_below):
                    start, end = upper_box[0].start + rows_above[-1], lower_box[0].start + rows_below[0]
                    if 0 < end - start < 0.25 * height:
                        result[start:end, column] = True
    return result


def _is_convincing(lab: np.ndarray, subject: np.ndarray, wanted: bool) -> bool:
    """The colors on both sides of the outline have to differ nearly everywhere."""
    if not 0.05 < subject.mean() < 0.93:
        return False
    if wanted:
        return True
    if np.concatenate([subject[0], subject[:, 0], subject[:, -1]]).mean() > 0.45:
        return False
    height, width = subject.shape
    contours, _hierarchy = cv2.findContours(subject.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = np.concatenate(contours)[:, 0]
    margin = 6
    points = points[(points > margin).all(axis=1) & (points < (width - margin, height - margin)).all(axis=1)]
    if len(points) < 20:
        return False
    soft = cv2.GaussianBlur(subject.astype(np.float32), (0, 0), 3)
    inward = np.stack([cv2.Sobel(soft, cv2.CV_32F, axis, 1 - axis)[points[:, 1], points[:, 0]] for axis in (1, 0)], axis=1)
    inward *= (margin - 1) / np.maximum(np.hypot(inward[:, 0], inward[:, 1]), 1e-9)[:, None]
    smooth = cv2.GaussianBlur(lab, (0, 0), 1.5)
    inner, outer = (points + inward).round().astype(int), (points - inward).round().astype(int)
    step = np.linalg.norm(smooth[inner[:, 1], inner[:, 0]] - smooth[outer[:, 1], outer[:, 0]], axis=1)
    return bool((step > 20).mean() > 0.88)

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Which part of a photo is stitched: the person, the pet or the thing it was taken of."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .. import native
from ..model import PictureSettings
from .masks import closed, components, distance_inside, distance_to, grow, opened, parts_of
from .picture import Picture

# the longer side of the pictures which are used for looking around, in pixels
SMALL, MEDIUM = 96, 360


@dataclass
class Subject:
    # what is stitched
    mask: np.ndarray
    # "all": everything, "cut": without its background, "frame": an oval or a rounded rectangle around it
    kind: str
    # 0...1: how much somebody would look at this place
    interest: np.ndarray


def find(picture: Picture, path: str, settings: PictureSettings) -> Subject:
    interest = interest_of(picture)
    full = cv2.resize(interest, (picture.size[1], picture.size[0]), interpolation=cv2.INTER_CUBIC)
    if picture.opaque is not None:
        return Subject(picture.opaque, "cut", full)
    if settings.background == "keep":
        return Subject(np.ones(picture.size, dtype=bool), "all", full)
    mask = _of_system(picture, path, settings.crop)
    if mask is None:
        mask = _cut_out(picture, interest, settings.background == "remove")
    if mask is not None:
        return Subject(mask, "cut", full)
    return Subject(_frame(interest, picture.size), "frame", full)


def _of_system(picture: Picture, path: str, crop: Optional[List[float]]) -> Optional[np.ndarray]:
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


# ----------------------------------------------------------------------------------------------------- where to look

def interest_of(picture: Picture) -> np.ndarray:
    """0...1 on a small copy: what is sharp, what differs from the edge of the picture, and what is in the middle."""
    scale = MEDIUM / max(picture.size)
    lab = cv2.resize(picture.lab, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = lab.shape[:2]
    different = cv2.resize(_far_from_border(lab), (width, height), interpolation=cv2.INTER_CUBIC)
    y, x = np.mgrid[0:height, 0:width]
    middle = np.exp(-0.5 * (((x / width - 0.5) / 0.3) ** 2 + ((y / height - 0.5) / 0.34) ** 2) ** 1.3)
    score = (0.55 * different + 0.45 * _sharpness(lab)) * (0.35 + 0.65 * middle)
    score = cv2.GaussianBlur(score.astype(np.float32), (0, 0), 0.012 * MEDIUM)
    low, high = np.percentile(score, (4, 98))
    return np.clip((score - low) / max(high - low, 1e-6), 0, 1)


def _sharpness(lab: np.ndarray) -> np.ndarray:
    """0...1: cameras blur what is behind the subject."""
    light = lab[..., 0]
    fine = np.abs(light - cv2.GaussianBlur(light, (0, 0), 1.2))
    # a soft edge with a lot of contrast is not sharp
    coarse = np.abs(light - cv2.GaussianBlur(light, (0, 0), 5.0))
    sharp = cv2.GaussianBlur(fine, (0, 0), 5) / (cv2.GaussianBlur(coarse, (0, 0), 9) + 3.0)
    sharp = cv2.GaussianBlur(sharp * np.clip(cv2.GaussianBlur(fine, (0, 0), 5) / 1.5, 0, 1), (0, 0), 6)
    low, high = np.percentile(np.asarray(sharp, dtype=float), (10, 95))
    return np.clip((sharp - low) / max(high - low, 0.08), 0, 1)


def _far_from_border(lab: np.ndarray) -> np.ndarray:
    """0...1: how many edges are between a place and the border of the picture, and how different its color is."""
    scale = SMALL / max(lab.shape[:2])
    small = cv2.resize(cv2.bilateralFilter(lab, 7, 12, 5), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = small.shape[:2]
    # a person often continues below the picture
    border = np.zeros((height, width), dtype=bool)
    border[:2] = border[:, :2] = border[:, -2:] = True
    corner = round(0.18 * width)
    border[-2:, :corner] = border[-2:, -corner:] = True
    way = _geodesic(small, border)
    colors = small[border]
    cv2.setRNGSeed(1)
    _error, index, centers = cv2.kmeans(colors.astype(np.float32), min(6, len(colors)), np.empty(0, dtype=np.int32),
                                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(index.ravel(), minlength=len(centers)) / len(index)
    other = np.full((height, width), 1e3, dtype=np.float32)
    for center, share in zip(centers, shares):
        # A color which is rare at the border says less about the background
        other = np.minimum(other, np.linalg.norm(small - center, axis=2) + 250 * max(0.0, 0.08 - share))
    return (0.5 * np.clip(way / max(float(np.percentile(way, 95)), 20.0), 0, 1) + 0.5 * np.clip(other / 40, 0, 1)).astype(np.float32)


def _geodesic(lab: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """The smallest sum of color steps on a way to one of the sources."""
    height, width = lab.shape[:2]
    result = np.where(sources, 0.0, 1e6).astype(np.float32)
    steps = []
    for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]), (np.s_[:-1, :-1], np.s_[1:, 1:]), (np.s_[:-1, 1:], np.s_[1:, :-1])):
        # small steps are gradients and noise
        steps.append((first, second, np.maximum(np.linalg.norm(lab[first] - lab[second], axis=2) - 2.5, 0) + 1e-3))
    for _round in range(4 * (height + width)):
        before = result.copy()
        for first, second, cost in steps:
            np.minimum(result[second], result[first] + cost, out=result[second])
            np.minimum(result[first], result[second] + cost, out=result[first])
        if np.array_equal(before, result):
            break
    return result


# ------------------------------------------------------------------------------------------------------------ cut out

def _cut_out(picture: Picture, interest: np.ndarray, wanted: bool) -> Optional[np.ndarray]:
    """The mask of the subject.  None: its outline is not clear."""
    height, width = interest.shape
    rgb = cv2.resize(picture.rgb, (width, height), interpolation=cv2.INTER_AREA)
    lab = cv2.resize(picture.lab, (width, height), interpolation=cv2.INTER_AREA)
    level = float(np.clip(_threshold(interest), 0.3, 0.6))
    mask = np.where(interest > level, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mask[interest < 0.35 * level] = cv2.GC_BGD
    mask[interest > level + 0.65 * (1 - level)] = cv2.GC_FGD
    side = max(2, round(0.015 * width))
    for border in (np.s_[:side, :], np.s_[:, :side], np.s_[:, -side:]):
        mask[border][interest[border] < level] = cv2.GC_BGD
    mask[(mask != cv2.GC_FGD) & _bodies(lab, interest > 0.7 * level)] = cv2.GC_PR_FGD
    if not (mask == cv2.GC_BGD).any() or not np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).any():
        return None
    calm = cv2.bilateralFilter(rgb, 7, 30, 5)[:, :, ::-1].copy()
    subject = _grab_cut(calm, mask, 5)
    # Now it is known better what is common outside, for example the lawn between the legs of a dog
    mask = np.where(subject, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mask[distance_to(subject) > 0.06 * width] = cv2.GC_BGD
    mask[distance_inside(subject) > 0.03 * width] = cv2.GC_FGD
    mask[_like_background(lab, subject)] = cv2.GC_BGD
    subject = _whole(_grab_cut(calm, mask, 2), width)
    if not 0.04 < subject.mean() < 0.93 or not (wanted or _is_convincing(lab, subject, interest)):
        return None
    without_hair = subject.sum()
    subject = _with_hair(lab, subject)
    if subject.sum() > without_hair and not wanted:
        # Where the hair ends is only a guess: long hair would be cut off
        return None
    soft = cv2.resize(cv2.GaussianBlur(subject.astype(np.float32), (0, 0), 2.0), (picture.size[1], picture.size[0]), interpolation=cv2.INTER_CUBIC)
    return soft > 0.5


def _grab_cut(bgr: np.ndarray, mask: np.ndarray, rounds: int) -> np.ndarray:
    if not (mask & 1).any() or (mask & 1).all():
        return (mask & 1).astype(bool)
    cv2.setRNGSeed(1)
    cv2.grabCut(bgr, mask, (0, 0, 1, 1), np.zeros((1, 65)), np.zeros((1, 65)), rounds, cv2.GC_INIT_WITH_MASK)
    return (mask & 1).astype(bool)


def _like_background(lab: np.ndarray, subject: np.ndarray) -> np.ndarray:
    """Places with a color which is common outside of the subject and rare inside, and which is also just next to them outside."""
    cells = np.round(cv2.GaussianBlur(lab, (0, 0), 1.5) / 7).astype(np.int64) + 32
    keys = (cells[..., 0] * 64 + cells[..., 1]) * 64 + cells[..., 2]
    outside = np.bincount(keys[~subject], minlength=64 ** 3)[keys] / max((~subject).sum(), 1)
    inside = np.bincount(keys[subject], minlength=64 ** 3)[keys] / max(subject.sum(), 1)
    alike = opened((outside > 0.002) & (outside > 1.5 * inside), 2)
    result = alike & ~subject
    for box, part, _area in parts_of(alike & subject, margin=6):
        near = grow(part, 5) & ~subject[box]
        # the dark back of a dog can have the color of some far away tree
        if near.any() and np.linalg.norm(lab[box][part].mean(axis=0) - lab[box][near].mean(axis=0)) < 13:
            result[box] |= part
    return result


def _threshold(values: np.ndarray) -> float:
    level, _mask = cv2.threshold((values * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return level / 255


def _whole(mask: np.ndarray, width: int) -> np.ndarray:
    """Without islands, holes and ragged edges."""
    calm = closed(opened(mask, 0.008 * width), 0.015 * width)
    parts = sorted(parts_of(calm), key=lambda part: -part[2])
    result = np.zeros(mask.shape, dtype=bool)
    for box, part, area in parts:
        if area >= 0.15 * parts[0][2]:
            result[box] |= part
    result = _without_holes(_joined(result))
    return cv2.GaussianBlur(result.astype(np.float32), (0, 0), 0.007 * width) > 0.5


def _without_holes(mask: np.ndarray) -> np.ndarray:
    """What is enclosed by the subject, or by the subject and the lower edges of the picture, belongs to it, like a plain shirt."""
    result = mask.copy()
    count, holes, stats = components(~mask)
    if count < 2:
        return result
    middle = int(0.3 * mask.shape[0])
    outside = {1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), *np.unique(holes[0]), *np.unique(holes[:middle, 0]), *np.unique(holes[:middle, -1]),
               *np.intersect1d(holes[:, 0], holes[:, -1])}
    for index in set(range(1, count)) - outside:
        if stats[index, cv2.CC_STAT_AREA] < 0.35 * mask.size:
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
            above, below = np.zeros(subject.shape, dtype=bool), np.zeros(subject.shape, dtype=bool)
            above[upper_box], below[lower_box] = upper, lower
            above, below = above[:, left:right], below[:, left:right]
            for column in np.flatnonzero(above.any(axis=0) & below.any(axis=0)):
                start, end = np.flatnonzero(above[:, column])[-1], np.flatnonzero(below[:, column])[0]
                # below the chin, but not below the hair
                if start > upper_box[0].stop - 0.03 * height and 0 < end - start < 0.25 * height:
                    result[start:end, left + column] = True
    return result


def _is_convincing(lab: np.ndarray, subject: np.ndarray, interest: np.ndarray) -> bool:
    """The outline follows real edges nearly everywhere, and what is inside is what people look at."""
    # shoulders often reach the sides of the picture, heads don't
    upper = subject[:round(0.55 * subject.shape[0])]
    if np.concatenate([upper[0], upper[:, 0], upper[:, -1]]).mean() > 0.3:
        return False
    clearly = float(interest[subject].mean() / max(interest[~subject].mean(), 1e-6))
    if clearly < 1.6:
        return False
    contours, _hierarchy = cv2.findContours(subject.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    height, width = subject.shape
    around = sum(cv2.arcLength(contour, True) for contour in contours)
    # islands of lawn and frayed edges make a long outline
    if around ** 2 / (4 * np.pi * subject.sum()) > 7:
        return False
    points = np.concatenate(contours)[:, 0]
    margin = 6
    points = points[(points > margin).all(axis=1) & (points < (width - margin, height - margin)).all(axis=1)]
    if len(points) < 20:
        return False
    return bool((_step_at(lab, subject, points, margin) > 14).mean() > (0.88 if clearly < 5.5 else 0.72))


def faces(lab: np.ndarray, where: np.ndarray, smallest: float, gap: float = 0) -> List[Tuple[int, int, np.ndarray]]:
    """Compact places with the color of skin on a small copy: top, left, mask.  Arms and hands are long or have fingers.

    smallest: share of the picture.  gap: size of eyes and other things which may lie between skin
    """
    chroma, hue = np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    skin = where & (lab[..., 0] > 35) & (chroma > 10) & (chroma < 48) & (hue > 15) & (hue < 75)
    result = []
    for box, part, area in parts_of(opened(closed(skin, gap) if gap else skin, 2)):
        height, width = part.shape
        # often together with the neck
        compact = 0.5 < height / width < 2.6 and area > 0.5 * height * width
        # fruits have such colors too, but not everywhere the same one
        if area > smallest * lab[..., 0].size and compact and skin[box][part].mean() > 0.7 and chroma[box][part].std() < 7:
            result.append((box[0].start, box[1].start, part))
    return result


def _bodies(lab: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Below a face there is a person, even if the shirt is plain and nothing to look at."""
    height, width = where.shape
    rows, columns = np.mgrid[0:height, 0:width]
    result = np.zeros(where.shape, dtype=bool)
    for top, left, part in faces(lab, where, 0.012):
        if top + part.shape[0] / 2 < 0.6 * height and part.sum() < 0.3 * where.size:
            below = rows - top - 0.9 * part.shape[0]
            result |= (below > 0) & (np.abs(columns - left - part.shape[1] / 2) < 0.6 * part.shape[1] + 0.8 * below)
    return result


def _with_hair(lab: np.ndarray, subject: np.ndarray) -> np.ndarray:
    """Dark hair in front of something dark gets lost.  A face which touches the outline at its top is a sign for that."""
    dark = lab[..., 0] < 42
    result = subject.copy()
    rows, columns = np.mgrid[0:subject.shape[0], 0:subject.shape[1]]
    for top, left, part in faces(lab, subject, 0.002):
        width = part.shape[1]
        middle = range(width // 4, width - width // 4)
        above = [(max(0, top + int(np.argmax(part[:, column])) - 7), left + column) for column in middle]
        if np.mean([not subject[place] and dark[place] for place in above]) > 0.5:
            hair = ((columns - left - width / 2) / (0.58 * width)) ** 2 + ((rows - top - 0.3 * width) / (0.56 * width)) ** 2 < 1
            result |= hair & dark
    return closed(result, 3) if result.sum() > subject.sum() else subject


def _step_at(lab: np.ndarray, subject: np.ndarray, points: np.ndarray, margin: int) -> np.ndarray:
    """How much the colors on both sides of the outline differ."""
    soft = cv2.GaussianBlur(subject.astype(np.float32), (0, 0), 3)
    inward = np.stack([cv2.Sobel(soft, cv2.CV_32F, axis, 1 - axis)[points[:, 1], points[:, 0]] for axis in (1, 0)], axis=1)
    inward *= (margin - 1) / np.maximum(np.hypot(inward[:, 0], inward[:, 1]), 1e-9)[:, None]
    smooth = cv2.GaussianBlur(lab, (0, 0), 1.5)
    inner, outer = (points + inward).round().astype(int), (points - inward).round().astype(int)
    return np.linalg.norm(smooth[inner[:, 1], inner[:, 0]] - smooth[outer[:, 1], outer[:, 0]], axis=1)


# -------------------------------------------------------------------------------------------------------------- frame

def _frame(interest: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """An oval around what is interesting, or a rounded rectangle if this is nearly everything."""
    height, width = interest.shape
    ranges = []
    for axis, length in ((0, width), (1, height)):
        total = np.cumsum(interest.sum(axis=axis))
        first, last = np.searchsorted(total / total[-1], (0.04, 0.96))
        # rather too much than a head without hair
        ranges.append((max(first - 0.12 * (last - first), 0) / length, min(last + 0.12 * (last - first), length) / length))
    (left, right), (top, bottom) = ranges
    y, x = np.mgrid[0:size[0], 0:size[1]].astype(np.float32)
    x, y = (x + 0.5) / size[1], (y + 0.5) / size[0]
    if (right - left) * (bottom - top) > 0.6:
        left = top = 0.0
        right = bottom = 1.0
    # between an ellipse and a rectangle
    power = 5.0 if right - left > 0.99 else 2.6
    u, v = np.abs(2 * (x - left) / (right - left) - 1), np.abs(2 * (y - top) / (bottom - top) - 1)
    return u ** power + v ** power < 1

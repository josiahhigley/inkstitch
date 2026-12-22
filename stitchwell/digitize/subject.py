# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Which part of a photo is stitched: the person, the pet or the thing it was taken of."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .. import native
from ..model import PictureSettings
from . import faces as face_finder
from .faces import Face
from .masks import closed, components, distance_inside, distance_to, grow, opened, parts_of
from .picture import Picture

# the longer side of the pictures which are used for looking around, in pixels
SMALL, MEDIUM = 96, 320
# how far a head reaches beyond the box of its face, in sizes of the box
HAIR_ABOVE, HAIR_ASIDE = 0.5, 0.35
# the background is taken for bigger or smaller at the start.  Where the results differ, the outline is a matter of luck.
ATTEMPTS = (1.0, 1.25, 0.8)


@dataclass
class Subject:
    # what is stitched
    mask: np.ndarray
    # "all": everything, "cut": without its background, "frame": an oval or a rounded rectangle around it
    kind: str
    # 0...1: how much somebody would look at this place
    interest: np.ndarray
    # of people and pets, in pixels of the mask, the biggest one first
    faces: List[Face] = field(default_factory=list)


def find(picture: Picture, path: str, settings: PictureSettings) -> Subject:
    found = face_finder.find(picture.rgb)
    view = _View(picture, found)
    whole = np.ones(picture.size, dtype=bool)
    if picture.opaque is not None:
        return Subject(picture.opaque, "cut", view.full(view.interest), found)
    if settings.background == "keep":
        return Subject(whole, "all", view.full(view.interest), found)
    mask = _of_system(picture, path, settings.crop)
    if mask is not None:
        mask = _with_heads(view, mask)
    if mask is None:
        mask = _cut_out(view, settings.background == "remove")
    if mask is not None:
        return Subject(mask, "cut", view.full(view.interest), found)
    return Subject(_frame(view), "frame", view.full(view.interest), found)


class _View:
    """A small copy of the picture, and what is known about it before anything is cut out."""

    def __init__(self, picture: Picture, found: List[Face]) -> None:
        self.size = picture.size
        self.scale = MEDIUM / max(picture.size)
        self.rgb = cv2.resize(picture.rgb, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self.lab = cv2.resize(picture.lab, (self.rgb.shape[1], self.rgb.shape[0]), interpolation=cv2.INTER_AREA)
        self.shape = self.lab.shape[0], self.lab.shape[1]
        self.heads = [face.moved(0, 0, self.scale) for face in face_finder.important(found, picture.size)]
        self.pets = [face.moved(0, 0, self.scale) for face in found if not face.person and face.height > 0.12 * max(picture.size)]
        self.head_zone, self.body_zone = np.zeros(self.shape, dtype=bool), np.zeros(self.shape, dtype=bool)
        for face in self.heads:
            self.head_zone |= _head_zone(face, self.shape)
            self.body_zone |= _body_zone(face, self.shape)
        self.people = cv2.GaussianBlur(np.maximum(self.head_zone * 1.0, self.body_zone * 0.6).astype(np.float32), (0, 0), 0.015 * MEDIUM)
        self.interest = interest_of(self.lab)
        if self.heads:
            # who is in front of a flag or a street is still more important than the flag
            self.interest = np.maximum(0.6 * self.interest, self.people)
        elif self.pets:
            # it isn't known on which side the body of an animal is
            pets = np.max([np.maximum(face.oval(self.shape, 1.3, 1.5, 1.2) * 1.0, face.oval(self.shape, 2.2, 1.0, 3.2) * 0.4)
                           for face in self.pets], axis=0)
            self.interest = np.maximum(0.6 * self.interest, cv2.GaussianBlur(pets.astype(np.float32), (0, 0), 0.015 * MEDIUM))

    def full(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image.astype(np.float32), (self.size[1], self.size[0]), interpolation=cv2.INTER_CUBIC)


def _head_zone(face: Face, size: Tuple[int, int]) -> np.ndarray:
    return face.oval(size, 1 + 2 * HAIR_ASIDE, 1 + 2 * HAIR_ABOVE, 1.12)


def _neck(face: Face, size: Tuple[int, int]) -> np.ndarray:
    """Every head is on a body, also if there is a black collar in front of a black wall."""
    rows, columns = np.mgrid[0:size[0], 0:size[1]].astype(np.float32)
    below = (rows - face.top) / face.height
    return (below > 0.8) & (below < 1.35) & (np.abs(columns - face.center[0]) < 0.25 * face.width)


def _body_zone(face: Face, size: Tuple[int, int]) -> np.ndarray:
    """Below a face there is a person, even if the shirt is plain and nothing to look at."""
    rows, columns = np.mgrid[0:size[0], 0:size[1]].astype(np.float32)
    below = (rows - face.top - 0.95 * face.height) / face.height
    return (below > 0) & (below < 7) & (np.abs(columns - face.center[0]) < face.width * np.clip(0.4 + 2.0 * below, 0.4, 1.5))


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

def interest_of(lab: np.ndarray) -> np.ndarray:
    """0...1 on a small copy: what is sharp, what differs from the edge of the picture, and what is in the middle."""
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

def _cut_out(view: _View, wanted: bool) -> Optional[np.ndarray]:
    """The mask of the subject, or None if its outline isn't sure.  wanted: the user wants to get rid of the background."""
    attempts = [mask for mask in (_attempt(view, boldness) for boldness in ATTEMPTS) if mask is not None]
    if len(attempts) < len(ATTEMPTS):
        return None
    # what most of them say changes much less from one copy of the picture to the next one than each of them
    votes = np.sum(attempts, axis=0)
    subject = _whole(votes > len(ATTEMPTS) / 2, view.shape[1])
    if not subject.any():
        return None
    if wanted or _is_convincing(view, subject, _agreement(attempts)):
        result = _with_heads(view, view.full(cv2.GaussianBlur(subject.astype(np.float32), (0, 0), 2.0)) > 0.5)
        if result is not None:
            return result
    # not good enough for scissors, but what is outside is probably less important
    likely = cv2.GaussianBlur((votes / len(ATTEMPTS)).astype(np.float32), (0, 0), 0.03 * MEDIUM)
    view.interest *= np.maximum(0.3 + 0.7 * likely, np.minimum(1.5 * view.people, 1))
    return None


def _agreement(attempts: List[np.ndarray]) -> float:
    """0...1: intersection divided by union of the two which are most alike.  They decide what the majority is."""
    pairs = [(first, second) for number, first in enumerate(attempts) for second in attempts[:number]]
    return float(max((first & second).sum() / max((first | second).sum(), 1) for first, second in pairs))


def _attempt(view: _View, boldness: float) -> Optional[np.ndarray]:
    """The mask of the subject on the small copy.  boldness: more than 1 takes less for the background at the start."""
    width = view.shape[1]
    interest = view.interest
    level = float(np.clip(_threshold(interest), 0.3, 0.6)) / boldness
    mask = np.where(interest > level, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mask[interest < 0.35 * level] = cv2.GC_BGD
    mask[(interest > level + 0.65 * (1 - level)) & ~view.head_zone] = cv2.GC_FGD
    side = max(2, round(0.015 * width))
    for border in (np.s_[:side, :], np.s_[:, :side], np.s_[:, -side:]):
        mask[border][interest[border] < level] = cv2.GC_BGD
    mask[(view.head_zone | view.body_zone) & (mask == cv2.GC_BGD)] = cv2.GC_PR_BGD
    mask[view.head_zone] = cv2.GC_PR_FGD
    for face in view.heads:
        # not everybody has hair which stands up, and above it there is nothing
        above = face.oval(view.shape, 2.2, 3.5, 0.0) & ~face.oval(view.shape, 1.5, 1.6, 1.0) & ~view.body_zone
        mask[above & (mask != cv2.GC_BGD)] = cv2.GC_PR_BGD
    sure = np.zeros(view.shape, dtype=bool)
    for face in view.heads:
        sure |= face.oval(view.shape, 0.9, 1.0, 1.0) | _neck(face, view.shape)
    mask[sure] = cv2.GC_FGD
    if not (mask == cv2.GC_BGD).any() or not np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).any():
        return None
    calm = cv2.bilateralFilter(view.rgb, 7, 30, 5)[:, :, ::-1].copy()
    subject = _grab_cut(calm, mask, 3)
    # Now it is known better what is common outside, for example the lawn between the legs of a dog
    mask = np.where(subject, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mask[distance_to(subject) > 0.06 * width] = cv2.GC_BGD
    mask[distance_inside(subject) > 0.03 * width] = cv2.GC_FGD
    mask[_like_background(view.lab, subject)] = cv2.GC_BGD
    mask[view.head_zone & (mask == cv2.GC_BGD)] = cv2.GC_PR_BGD
    mask[sure] = cv2.GC_FGD
    subject = _whole(_grab_cut(calm, mask, 1), width)
    return subject if 0.04 < subject.mean() < 0.93 else None


def _with_heads(view: _View, mask: np.ndarray) -> Optional[np.ndarray]:
    """The mask with the whole head of everybody.  None: a head can't be cut out."""
    if not view.heads:
        return mask
    small = cv2.resize(mask.astype(np.float32), (view.shape[1], view.shape[0]), interpolation=cv2.INTER_AREA) > 0.5
    if not all(_has_neck(small, face) for face in view.heads):
        return None
    result, added = mask, small.copy()
    for face in view.heads:
        if not _has_head(small, face):
            added |= _head(view, small, face)
    if (added & ~small).any():
        added = closed(added, 0.01 * MEDIUM)
        if not all(_has_head(added, face) for face in view.heads):
            return None
        result = mask | (view.full(cv2.GaussianBlur((added & ~small).astype(np.float32), (0, 0), 1.5)) > 0.4)
    wall = added & ~_without_wall(view, added)
    if wall.any():
        result = result & ~(view.full(cv2.GaussianBlur(wall.astype(np.float32), (0, 0), 1.0)) > 0.4)
    return result


def _without_wall(view: _View, mask: np.ndarray) -> np.ndarray:
    """What is above the hair of somebody and has another color is a piece of the background which was caught between head and edge."""
    result = mask
    for face in view.heads:
        skin = face_finder.skin_color(view.lab, face)
        if skin is None:
            continue
        hair, where = face_finder.hair_of(view.lab, face, skin, mask)
        columns = np.flatnonzero(where.any(axis=0))
        above = np.zeros(mask.shape, dtype=bool)
        if hair is None or len(columns) < 0.6 * face.width:
            continue
        tops = np.argmax(where, axis=0)
        for column in columns:
            above[:tops[column], column] = True
        above &= mask & face.oval(mask.shape, 1.3, 3.5, 0.0)
        different = (np.linalg.norm(view.lab - hair, axis=2) > 14) & (np.linalg.norm(view.lab - skin, axis=2) > 14)
        # a hat has a face below it and not hair with a wall
        if above.any() and different[above].mean() > 0.7 and above[:3].any():
            result = result & ~grow(above, 1)
    return result


def _has_head(mask: np.ndarray, face: Face) -> bool:
    """The face with ears and chin, and what is just above it: hair, or the top of a bald head."""
    head = face.oval(mask.shape[:2], 1.05, 1.3, 1.0)
    return float(mask[head].mean()) > 0.97 if head.any() else True


def _has_neck(mask: np.ndarray, face: Face) -> bool:
    """Nobody wants a head which floats in the air."""
    below = _body_zone(face, mask.shape[:2])
    below[min(int(face.top + 1.7 * face.height), mask.shape[0]):] = False
    return float(mask[below].mean()) > 0.6 if below.any() else True


def _head(view: _View, subject: np.ndarray, face: Face) -> np.ndarray:
    """Cuts out the head again, knowing where it is."""
    zone, near = _head_zone(face, view.shape), face.oval(view.shape, 3.2, 3.2, 2.0)
    mask = np.where(zone, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
    mask[subject & zone] = cv2.GC_PR_FGD
    mask[subject & ~zone] = cv2.GC_FGD
    mask[face.oval(view.shape, 1.05, 1.3, 1.0) | _neck(face, view.shape)] = cv2.GC_FGD
    rows, columns = np.flatnonzero(near.any(axis=1)), np.flatnonzero(near.any(axis=0))
    box = np.s_[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    result = np.zeros(view.shape, dtype=bool)
    result[box] = _grab_cut(view.rgb[box][:, :, ::-1].copy(), mask[box].copy(), 4)
    return result & (zone | _neck(face, view.shape))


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


def _is_convincing(view: _View, subject: np.ndarray, agreement: float) -> bool:
    """The outline follows real edges nearly everywhere, and what is inside is what people look at."""
    interest = view.interest
    clearly = float(interest[subject].mean() / max(interest[~subject].mean(), 1e-6))
    # shoulders often reach the sides of the picture, heads don't
    upper = subject[:round(0.55 * subject.shape[0])]
    at_border = float(np.concatenate([upper[0], upper[:, 0], upper[:, -1]]).mean())
    contours, _hierarchy = cv2.findContours(subject.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # islands of lawn and frayed edges make a long outline
    ragged = sum(cv2.arcLength(contour, True) for contour in contours) ** 2 / (4 * np.pi * subject.sum())
    points = np.concatenate(contours)[:, 0]
    margin = 6
    points = points[(points > margin).all(axis=1) & (points < (subject.shape[1] - margin, subject.shape[0] - margin)).all(axis=1)]
    if len(points) < 20:
        return False
    along_edges = float(np.clip(_step_at(view.lab, subject, points, margin) / 7 - 1.5, 0, 1).mean())
    # a face makes up for a weak edge between dark hair and a dark wall
    needed = float(np.interp(clearly, (2.0, 3.7, 6.0, 8.0), (0.92, 0.9, 0.75, 0.7))) + 0.15 * (1 - agreement)
    if view.heads or view.pets:
        needed -= 0.06
    return along_edges > needed and clearly > 1.8 and ragged < 7 and at_border < 0.3


def faces(lab: np.ndarray, where: np.ndarray, smallest: float, gap: float = 0) -> List[Tuple[int, int, np.ndarray]]:
    """The faces of people on a small copy: top, left, mask.  smallest: share of the picture.  See also faces.height_of_biggest."""
    rgb = np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2RGB) * 255, 0, 255).astype(np.uint8)
    result = []
    for face in face_finder.find(rgb):
        for box, part, area in parts_of(face.oval(where.shape[:2])):
            if face.person and area > smallest * where.size and where[box][part].mean() > 0.5:
                result.append((box[0].start, box[1].start, part))
    return result


def _step_at(lab: np.ndarray, subject: np.ndarray, points: np.ndarray, margin: int) -> np.ndarray:
    """How much the colors on both sides of the outline differ."""
    soft = cv2.GaussianBlur(subject.astype(np.float32), (0, 0), 3)
    inward = np.stack([cv2.Sobel(soft, cv2.CV_32F, axis, 1 - axis)[points[:, 1], points[:, 0]] for axis in (1, 0)], axis=1)
    inward *= (margin - 1) / np.maximum(np.hypot(inward[:, 0], inward[:, 1]), 1e-9)[:, None]
    smooth = cv2.GaussianBlur(lab, (0, 0), 1.5)
    inner, outer = (points + inward).round().astype(int), (points - inward).round().astype(int)
    return np.linalg.norm(smooth[inner[:, 1], inner[:, 0]] - smooth[outer[:, 1], outer[:, 0]], axis=1)


# -------------------------------------------------------------------------------------------------------------- frame

def _frame(view: _View) -> np.ndarray:
    """An oval around what is interesting, or a rounded rectangle if this is nearly everything."""
    height, width = view.shape
    ranges = []
    for axis, length in ((0, width), (1, height)):
        total = np.cumsum(view.interest.sum(axis=axis))
        first, last = np.searchsorted(total / total[-1], (0.04, 0.96))
        # rather too much than a head without hair
        ranges.append((max(first - 0.2 * (last - first), 0) / length, min(last + 0.2 * (last - first), length) / length))
    (left, right), (top, bottom) = ranges
    y, x = np.mgrid[0:view.size[0], 0:view.size[1]].astype(np.float32)
    x, y = (x + 0.5) / view.size[1], (y + 0.5) / view.size[0]
    # between an ellipse and a rectangle
    power = float(np.interp((right - left) * (bottom - top), (0.4, 0.8), (2.6, 5.0)))
    u, v = np.abs(2 * (x - left) / (right - left) - 1), np.abs(2 * (y - top) / (bottom - top) - 1)
    result = u ** power + v ** power < 1
    zone = np.zeros(view.shape, dtype=bool)
    for face in view.heads + view.pets:
        zone |= _head_zone(face, view.shape)
    # an oval would cut off the head of somebody at the edge
    return np.ones(view.size, dtype=bool) if zone.any() and result[view.full(zone) > 0.5].mean() < 0.99 else result

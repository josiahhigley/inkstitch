# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Which part of a photo is stitched: the person, the pet or the thing it was taken of."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from .. import native
from ..model import PictureSettings
from . import faces as face_finder
from .faces import Face
from .masks import closed, distance_inside, distance_to, opened, parts_of
from .memory import Memory
from .picture import GLANCE, Picture, smaller_copy

logger = logging.getLogger("stitchwell")

MODEL = Path(__file__).parent / "models" / "subject_u2netp.onnx"
# the network was made for square pictures of this size
LOOK_AT = 320
# It overlooks what is cut by the edge of the photo, so it also looks at copies with a border.  Shares of the size.
BORDERS = (0.0, 0.2, 0.4)
# "Everything" is no answer
TOO_MUCH = 0.8
# Outlines are found on a copy of this size (longer side in pixels)
MEDIUM = GLANCE
# A cut-out needs this part of the photo.  If more than UNSURE of the subject could also be background, nothing really stands out.
SMALLEST, LARGEST, UNSURE = 0.02, 0.95, 1.0
# how much the colors count at the edge, compared with the network
COLORS = 0.6
# how far a head reaches beyond the box of its face, in sizes of the box
HAIR_ABOVE, HAIR_ASIDE = 0.5, 0.35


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
    # the mask for Picture.close_look
    close: Optional[np.ndarray] = None


def find(picture: Picture, path: str, settings: PictureSettings) -> Subject:
    view = _View(picture)
    if picture.opaque is not None:
        return Subject(picture.opaque, "cut", view.full(view.interest(None)), view.faces, _smaller_mask(picture.opaque, picture))
    if settings.background == "keep":
        return Subject(np.ones(picture.size, dtype=bool), "all", view.full(view.interest(None)), view.faces)
    likely = None
    for look in (_look_of_system, _look):
        found = look(view, path, settings.crop)
        if found is None:
            continue
        # two halves of an answer are better than one
        likely = found if likely is None else np.maximum(likely, found)
        if settings.background != "remove" and _unsure(likely) > UNSURE:
            continue
        mask = _cut_out(view, likely)
        if SMALLEST < mask.mean() < LARGEST and (view.has_heads(likely) or look is _look):
            return Subject(view.smooth(mask, view.size), "cut", view.full(view.interest(likely)), view.faces,
                           view.smooth(mask, picture.close_look.shape[:2]))
    interest = view.interest(likely)
    mask = _frame(view, interest)
    return Subject(mask, "frame", view.full(interest), view.faces, _smaller_mask(mask, picture))


def _smaller_mask(mask: np.ndarray, picture: Picture) -> np.ndarray:
    height, width = picture.close_look.shape[:2]
    return np.asarray(cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA) > 0.5)


class _View:
    """A small copy of the picture, and where heads and bodies are."""

    def __init__(self, picture: Picture) -> None:
        self.size = picture.size
        self.faces = [face.moved(0, 0, 1 / picture.close_scale) for face in face_finder.find(picture.close_look)]
        scale = MEDIUM / max(picture.size)
        self.rgb = picture.glance if picture.glance is not None else smaller_copy(picture.rgb, MEDIUM)
        self.shape = self.rgb.shape[0], self.rgb.shape[1]
        self.heads = [face.moved(0, 0, scale) for face in face_finder.important(self.faces, picture.size)]
        self.pets = [face.moved(0, 0, scale) for face in self.faces if not face.person and face.height > 0.12 * max(picture.size)]

    def full(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image.astype(np.float32), (self.size[1], self.size[0]), interpolation=cv2.INTER_CUBIC)

    def smooth(self, mask: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        """A larger mask without stairs.  size: height, width"""
        padded = cv2.copyMakeBorder(mask.astype(np.float32), 8, 8, 8, 8, cv2.BORDER_REPLICATE)
        soft = cv2.GaussianBlur(padded, (0, 0), 1.6)[8:-8, 8:-8]
        return np.asarray(cv2.resize(soft, (size[1], size[0]), interpolation=cv2.INTER_CUBIC) > 0.5)

    def union(self, zones: Iterator[np.ndarray]) -> np.ndarray:
        result = np.zeros(self.shape, dtype=bool)
        for zone in zones:
            result |= zone
        return result

    def has_heads(self, likely: np.ndarray) -> bool:
        """Whether everybody has a face and what is just above it: hair, or the top of a bald head."""
        heads = [face.oval(self.shape, 1.0, 1.25, 1.0) for face in self.heads]
        return all(float((likely[head] > 0.5).mean()) > 0.9 for head in heads if head.any())

    def interest(self, likely: Optional[np.ndarray]) -> np.ndarray:
        """likely: 0...1, how likely it is a part of the subject"""
        if likely is None:
            y, x = np.mgrid[0:self.shape[0], 0:self.shape[1]]
            likely = np.exp(-2 * ((x / self.shape[1] - 0.5) ** 2 + (y / self.shape[0] - 0.5) ** 2) / 0.4 ** 2).astype(np.float32)
        near = np.zeros(self.shape, dtype=np.float32)
        for face in self.heads:
            near = np.maximum(near, np.maximum(_head_zone(face, self.shape) * 1.0, _body_zone(face, self.shape) * 0.6))
        for face in self.pets if not self.heads else []:
            # it isn't known on which side the body of an animal is
            near = np.maximum(near, np.maximum(face.oval(self.shape, 1.3, 1.5, 1.2) * 1.0, face.oval(self.shape, 2.2, 1.0, 3.2) * 0.4))
        if near.any():
            # who is in front of a flag or a street is still more important than the flag
            likely = np.maximum(0.6 * likely, near)
        return np.asarray(np.clip(cv2.GaussianBlur(likely.astype(np.float32), (0, 0), 0.015 * MEDIUM), 0, 1))


def _head_zone(face: Face, size: Tuple[int, int]) -> np.ndarray:
    return face.oval(size, 1 + 2 * HAIR_ASIDE, 1 + 2 * HAIR_ABOVE, 1.12)


def _body_zone(face: Face, size: Tuple[int, int], slim: float = 1.5) -> np.ndarray:
    """Below a face there is a person, even if the shirt is plain and nothing to look at.  slim: width of the shoulders in faces, from the middle"""
    rows, columns = np.mgrid[0:size[0], 0:size[1]].astype(np.float32)
    below = (rows - face.top - 0.95 * face.height) / face.height
    deep = 7 if slim > 1 else 2.5
    return (below > 0) & (below < deep) & (np.abs(columns - face.center[0]) < face.width * np.clip(0.4 + 2.0 * below, 0.4, slim))


def _neck(face: Face, size: Tuple[int, int]) -> np.ndarray:
    """Every head is on a body, also if there is a black collar in front of a black wall."""
    rows, columns = np.mgrid[0:size[0], 0:size[1]].astype(np.float32)
    below = (rows - face.top) / face.height
    return (below > 0.8) & (below < 1.35) & (np.abs(columns - face.center[0]) < 0.25 * face.width)


# ------------------------------------------------------------------------------------------------------------ look for it

_known: Memory[Optional[np.ndarray]] = Memory(12)


def _look_of_system(view: _View, path: str, crop: Optional[List[float]]) -> Optional[np.ndarray]:
    mask = _known.ask_about_file(path, "subject", lambda: native.subject_mask(path))
    if mask is None:
        return None
    if crop and len(crop) == 4:
        height, width = mask.shape[:2]
        mask = mask[round(crop[1] * height):round(crop[3] * height), round(crop[0] * width):round(crop[2] * width)]
    if not mask.size or abs(mask.shape[1] / mask.shape[0] / (view.shape[1] / view.shape[0]) - 1) > 0.05:
        logger.warning("the mask of the system doesn't have the shape of the photo")
        return None
    return cv2.resize(mask.astype(np.float32) / 255, view.shape[::-1], interpolation=cv2.INTER_AREA)


_lock = Lock()
_network: Any = None


def _look(view: _View, _path: str, _crop: Optional[List[float]]) -> Optional[np.ndarray]:
    """0...1 for each pixel: how likely it is a part of the subject.  None without the model or with an error."""
    try:
        return _known.ask(view.rgb, None, lambda: _look_at_all(view.rgb))
    except Exception as error:
        logger.warning("can't look for the subject: %s", error)
        return None


def _look_at_all(rgb: np.ndarray) -> np.ndarray:
    looks = [_look_once(rgb, border) for border in BORDERS]
    looks = [look for look in looks if float(look.mean()) < TOO_MUCH] or looks
    # what only one of them has seen can be a part of it, too
    result: np.ndarray = 0.5 * np.mean(looks, axis=0) + 0.5 * np.max(looks, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("the network has no opinion")
    return result


def _look_once(rgb: np.ndarray, border: float) -> np.ndarray:
    global _network
    height, width = rgb.shape[:2]
    down, across = round(border * height), round(border * width)
    wide = cv2.copyMakeBorder(rgb, down, down, across, across, cv2.BORDER_REPLICATE)
    values = cv2.resize(wide, (LOOK_AT, LOOK_AT), interpolation=cv2.INTER_AREA).astype(np.float32)
    values = (values / max(float(values.max()), 1.0) - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    with _lock:
        if _network is None:
            _network = cv2.dnn.readNetFromONNX(str(MODEL))
        _network.setInput(values.transpose(2, 0, 1)[None].astype(np.float32))
        answer = np.squeeze(_network.forward()).astype(np.float32)
    answer = (answer - answer.min()) / max(float(np.ptp(answer)), 1e-6)
    return cv2.resize(answer, (wide.shape[1], wide.shape[0]), interpolation=cv2.INTER_LINEAR)[down:down + height, across:across + width]


def _unsure(likely: np.ndarray) -> float:
    """How much could be a part of the subject or not, compared with the size of the subject."""
    return float(((likely > 0.15) & (likely < 0.85)).sum() / max((likely > 0.5).sum(), 1))


# ----------------------------------------------------------------------------------------------------------------- cut out

def _cut_out(view: _View, likely: np.ndarray) -> np.ndarray:
    """The outline follows the edges of the picture where the network isn't sure, and everybody keeps the head."""
    likely, sure = _with_people(view, likely)
    inside = likely > 0.5
    trimap = np.where(inside, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    trimap[(likely > 0.9) & (distance_inside(inside) > 0.012 * MEDIUM)] = cv2.GC_FGD
    trimap[(likely < 0.1) & (distance_to(inside) > 0.012 * MEDIUM)] = cv2.GC_BGD
    trimap[sure] = cv2.GC_FGD
    # colors decide where the network has no opinion
    votes = COLORS * cv2.GaussianBlur(_grab_cut(view.rgb, trimap).astype(np.float32), (0, 0), 1.0) + likely
    return _cleaned(view, (votes > 0.5 + COLORS / 2) | sure, likely)


def _with_people(view: _View, likely: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Where the head or the body of somebody was overlooked, it is open what belongs to it.  Also returns what surely does."""
    result, sure = likely.copy(), np.zeros(view.shape, dtype=bool)
    for face in view.heads:
        core = face.oval(view.shape, 1.0, 1.1, 1.0) | _neck(face, view.shape)
        head, body = face.oval(view.shape, 1.1, 1.3, 1.0), _body_zone(face, view.shape, 1.0)
        overlooked = float((likely[head] > 0.5).mean()) < 0.95
        # a turned head doesn't fill its oval, and beside the chin there is the background
        sure |= core if overlooked else core & (likely > 0.15)
        if overlooked:
            zone = _head_zone(face, view.shape)
            result[zone] = np.maximum(result[zone], 0.5)
        if body.any() and float((likely[body] > 0.5).mean()) < 0.6:
            sure |= _body_zone(face, view.shape, 0.6)
            zone = _body_zone(face, view.shape)
            result[zone] = np.maximum(result[zone], 0.5)
    return np.where(sure, 1.0, result).astype(np.float32), sure


def _grab_cut(rgb: np.ndarray, trimap: np.ndarray) -> np.ndarray:
    if not (trimap & 1).any() or (trimap & 1).all():
        return (trimap & 1).astype(bool)
    calm = cv2.bilateralFilter(rgb, 7, 30, 5)[:, :, ::-1].copy()
    cv2.setRNGSeed(1)
    cv2.grabCut(calm, trimap, (0, 0, 1, 1), np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
    return (trimap & 1).astype(bool)


def _cleaned(view: _View, mask: np.ndarray, likely: np.ndarray) -> np.ndarray:
    """Without whiskers and islands.  Further people and animals stay, and so does a ball in front of a foot."""
    calm = closed(opened(mask, 0.006 * MEDIUM), 0.008 * MEDIUM)
    parts = sorted(parts_of(calm), key=lambda part: -part[2])
    faces = view.union(face.oval(view.shape) for face in view.heads + view.pets)
    result = np.zeros(mask.shape, dtype=bool)
    for box, part, area in parts:
        close = area > 0.03 * parts[0][2] and result.any() and float(distance_to(result)[box][part].min()) < 0.05 * MEDIUM
        if area > 0.15 * parts[0][2] or faces[box][part].any() or (close and float(likely[box][part].mean()) > 0.85):
            result[box] |= part
    for box, hole, area in parts_of(~result):
        # between an arm and the body the background can be seen, everything else is a dark or bright spot of the subject
        if area < 0.004 * result.sum() or (area < 0.3 * result.sum() and float(likely[box][hole].mean()) > 0.3):
            result[box] |= hole
    return result


# ------------------------------------------------------------------------------------------------------------------- frame

def _frame(view: _View, interest: np.ndarray) -> np.ndarray:
    """An oval around what is interesting, or a rounded rectangle if this is nearly everything."""
    height, width = view.shape
    ranges = []
    for axis, length in ((0, width), (1, height)):
        total = np.cumsum(interest.sum(axis=axis))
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
    zone = view.union(_head_zone(face, view.shape) for face in view.heads + view.pets)
    # an oval would cut off the head of somebody at the edge
    return np.ones(view.size, dtype=bool) if zone.any() and result[view.full(zone) > 0.5].mean() < 0.99 else result

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Find the faces of people, and of many dogs and cats, with their eyes, nose and mouth."""

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from .color import norm
from .masks import closed, components, opened
from .memory import Memory

logger = logging.getLogger("stitchwell")

MODEL = Path(__file__).parent / "models" / "face_yunet.onnx"
# the detector was made for pictures of about this size (longer side in pixels)
LOOK_AT = 640
PERSON, ANIMAL = 0.83, 0.6
# A dog can get the score of a person, but only by chance: a little smaller or in a mirror it is a dog again.  People keep their score.
SIZES = (1.0, 0.82, 0.68, 0.55)
# what people have in most of these sizes at least, no dog or cat gets more than 0.83
SURE_PERSON = 0.855
# below this it is never a face, not even of an animal
MAYBE = 0.45
# White hair is white everywhere.  If it is so much brighter in some places than in others, it only reflects the light.
IN_THE_SUN = 40.0
# smaller faces than this share of the longer side of the picture belong to people who are there by chance
MATTERS = 0.05


@dataclass
class Face:
    """All coordinates are pixels of the picture."""
    left: float
    top: float
    width: float
    height: float
    # left and right eye as seen in the picture, tip of the nose, left and right corner of the mouth: x, y
    points: np.ndarray
    # 0...1, below PERSON for animals
    score: float

    @property
    def person(self) -> bool:
        return self.score >= PERSON

    @property
    def center(self) -> Tuple[float, float]:
        return self.left + self.width / 2, self.top + self.height / 2

    def moved(self, left: float, top: float, factor: float) -> "Face":
        """The same face in a part of the picture which starts at left, top and was made bigger."""
        return Face((self.left - left) * factor, (self.top - top) * factor, self.width * factor, self.height * factor,
                    (self.points - (left, top)) * factor, self.score)

    def is_at(self, other: "Face") -> bool:
        """The same face in another size of the picture is hardly anywhere else."""
        return bool(np.hypot(*np.subtract(other.center, self.center)) < 0.4 * self.height)

    def oval(self, size: Tuple[int, int], sideways: float = 1.0, up: float = 1.0, down: float = 1.0) -> np.ndarray:
        """A mask of the face.  The factors make it bigger, seen from the middle of the face."""
        x, y = self.center
        rows, columns = np.mgrid[0:size[0], 0:size[1]].astype(np.float32)
        high = np.where(rows < y, up, down) * self.height / 2 + 1e-6
        return ((columns - x) / (sideways * self.width / 2)) ** 2 + ((rows - y) / high) ** 2 <= 1


_lock = Lock()
_detector: Any = None
_known: Memory[List[Face]] = Memory(40)


@contextmanager
def _quiet() -> Iterator[None]:
    """OpenCV 5 warns that it only uses the processor."""
    log = cv2.utils.logging
    before = log.getLogLevel()
    log.setLogLevel(log.LOG_LEVEL_SILENT)
    try:
        yield
    finally:
        log.setLogLevel(before)


def _detect(bgr: np.ndarray) -> Optional[np.ndarray]:
    """One row for each face: left, top, width, height, five points, score."""
    global _detector
    height, width = bgr.shape[:2]
    # the detector remembers the size of the last picture, so only one thread may use it
    with _lock, _quiet():
        if _detector is None:
            _detector = cv2.FaceDetectorYN.create(str(MODEL), "", (width, height), MAYBE, 0.3, 50)
        _detector.setInputSize((width, height))
        return _detector.detect(bgr)[1]


def find(rgb: np.ndarray, look_at: int = LOOK_AT, lowest: float = ANIMAL) -> List[Face]:
    """The biggest face first.  Without the model or with an error there are none.  lowest: score"""
    try:
        return list(_known.ask(rgb, (look_at, lowest), lambda: _find(rgb, look_at, lowest)))
    except Exception as error:
        logger.warning("can't look for faces: %s", error)
        return []


def _find(rgb: np.ndarray, look_at: int, lowest: float) -> List[Face]:
    result = _find_once(rgb, look_at, lowest)
    if any(face.person for face in result):
        others = [found for factor in SIZES for found in _both_ways(rgb, round(look_at * factor), lowest)]
        for face in result:
            if np.median([_score_of(face, found) for found in others]) < SURE_PERSON:
                face.score = min(face.score, PERSON - 0.01)
    return sorted(result, key=lambda face: -face.height)


def _find_once(rgb: np.ndarray, look_at: int, lowest: float) -> List[Face]:
    scale = min(1.0, look_at / max(rgb.shape[:2]))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    rows = _detect(np.ascontiguousarray(small[..., ::-1]))
    return [Face(*(float(value) / scale for value in row[:4]), points=row[4:14].reshape(5, 2).astype(float) / scale, score=float(row[14]))
            for row in (rows if rows is not None else ()) if np.isfinite(row).all() and min(row[2:4]) > 0 and row[14] >= lowest]


def _both_ways(rgb: np.ndarray, look_at: int, lowest: float) -> Iterator[List[Face]]:
    """As it is, and what a mirror shows."""
    yield _find_once(rgb, look_at, lowest)
    mirrored = _find_once(rgb[:, ::-1], look_at, lowest)
    for face in mirrored:
        face.left = rgb.shape[1] - face.left - face.width
    yield mirrored


def _score_of(face: Face, found: List[Face]) -> float:
    """The score of the same face in another size of the picture."""
    return max((other.score for other in found if face.is_at(other)), default=0.0)


def maybe_animals(rgb: np.ndarray, mask: np.ndarray) -> List[Face]:
    """Where the face of a pet could be, without what is behind it.  Somebody has to look if there are eyes.  mask: the pet"""
    alone = np.where(mask[..., None], rgb, np.uint8(200))
    faces = [face for size in (LOOK_AT, 400, 250) for face in find(alone, size, MAYBE)]
    return [face for face in faces if not face.person and face.height > 0.1 * max(mask.shape)]


def important(found: List[Face], size: Tuple[int, int]) -> List[Face]:
    """The people somebody took the photo of, and not the ones who are far away in the background."""
    people = [face for face in found if face.person]
    smallest = max(MATTERS * max(size), 0.35 * max((face.height for face in people), default=0.0))
    return [face for face in people if face.height >= smallest]


def height_of_biggest(rgb: np.ndarray, pixels_per_mm: float, animals: bool = False) -> float:
    """mm, 0: there is no face.  A face has to be measured in the picture as it was cropped."""
    return max((face.height / pixels_per_mm for face in find(rgb) if face.person or animals), default=0.0)


def skin_color(lab: np.ndarray, face: Face) -> Optional[np.ndarray]:
    """Lab, from forehead, cheeks and nose.  None: these are gray, so it is a black and white photo or no face of a person."""
    left_eye, right_eye, nose, left_mouth, right_mouth = face.points
    eyes, mouth = (left_eye + right_eye) / 2, (left_mouth + right_mouth) / 2
    down = mouth - eyes
    size = 0.16 * float(np.hypot(*down))
    if size < 1:
        return None
    middles = [eyes - 0.45 * down, eyes + 0.25 * down, (eyes + nose) / 2]
    # the cheeks, a bit closer to the ears than the corners of the mouth
    middles += [eye + 0.55 * (corner - eye) + 0.12 * (eye - other) for eye, corner, other in
                ((left_eye, left_mouth, right_eye), (right_eye, right_mouth, left_eye))]
    mask = np.zeros(lab.shape[:2], dtype=np.uint8)
    for x, y in middles:
        cv2.circle(mask, (round(float(x)), round(float(y))), max(1, round(size)), 1, -1)
    pixels = lab[mask > 0].astype(float)
    if len(pixels) < 12:
        return None
    # without hair, spots of light and face paint
    low, high = np.percentile(pixels[:, 0], (15, 75))
    pixels = pixels[(pixels[:, 0] >= low) & (pixels[:, 0] <= high)]
    result: np.ndarray = np.median(pixels, axis=0)
    chroma = float(np.hypot(*result[1:]))
    if chroma < 5:
        return None
    # A dark room makes everybody darker, and a lamp makes brown skin bright, but not pale.  Nothing else is changed,
    # nobody wants to see somebody with another skin.
    brightest = float(np.clip(np.percentile(np.asarray(lab[::4, ::4, 0], dtype=float), 98), 40, 85))
    result[0] += min(result[0] * ((85 / brightest) ** 0.7 - 1), 10) - min(0.8 * max(chroma - 22, 0), max(float(result[0]) - 60, 0))
    return result


def hair_of(lab: np.ndarray, face: Face, skin: np.ndarray, where: np.ndarray) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """The color of the hair (None for a bald head) and where it is.  where: the pixels which can belong to the person"""
    size = where.shape[:2]
    above = face.oval(size, 1.25, 1.55, 0.2) & ~face.oval(size, 0.95, 1.0, 1.0) & where
    differs = norm(lab - skin) > 13
    if above.sum() < 20 or (above & differs).sum() < 0.3 * above.sum():
        return None, np.zeros(size, dtype=bool)
    pixels = lab[above & differs].astype(float)
    color = np.median(pixels, axis=0)
    alike = norm((lab - color) * (0.7, 1.0, 1.0)) < 16
    darkest, dark = np.percentile(pixels[:, 0], (10, 33))
    if color[0] > skin[0] + 25 and darkest < color[0] - IN_THE_SUN:
        # dark hair in bright sunlight
        color = np.median(pixels[pixels[:, 0] <= dark], axis=0)
        alike |= (norm((lab - color) * (0.7, 1.0, 1.0)) < 16) & face.oval(size, 1.7, 1.9, 0.15)
    # long hair reaches the shoulders
    around = face.oval(size, 2.0, 1.9, 2.0) & ~face.oval(size, 0.9, 0.85, 1.05)
    hair = closed(opened(around & where & alike & differs, 0.02 * face.height), 0.04 * face.height)
    count, parts, stats = components(hair)
    if count < 2:
        return None, np.zeros(size, dtype=bool)
    touching = np.unique(parts[above & hair])
    return color, np.isin(parts, touching[touching > 0]) & (parts > 0)

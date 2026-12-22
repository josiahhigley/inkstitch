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

from .masks import closed, components, opened

logger = logging.getLogger("stitchwell")

MODEL = Path(__file__).parent / "models" / "face_yunet.onnx"
# the detector was made for pictures of about this size (longer side in pixels)
LOOK_AT = 640
# people get 0.89 and more, dogs and cats 0.67 to 0.86
PERSON, ANIMAL = 0.87, 0.6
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

    def oval(self, size: Tuple[int, int], sideways: float = 1.0, up: float = 1.0, down: float = 1.0) -> np.ndarray:
        """A mask of the face.  The factors make it bigger, seen from the middle of the face."""
        x, y = self.center
        rows, columns = np.mgrid[0:size[0], 0:size[1]].astype(np.float32)
        high = np.where(rows < y, up, down) * self.height / 2 + 1e-6
        return ((columns - x) / (sideways * self.width / 2)) ** 2 + ((rows - y) / high) ** 2 <= 1


_lock = Lock()
_detector: Any = None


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
            _detector = cv2.FaceDetectorYN.create(str(MODEL), "", (width, height), ANIMAL, 0.3, 50)
        _detector.setInputSize((width, height))
        return _detector.detect(bgr)[1]


def find(rgb: np.ndarray) -> List[Face]:
    """The biggest face first.  Without the model or with an error there are none."""
    scale = min(1.0, LOOK_AT / max(rgb.shape[:2]))
    try:
        small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        rows = _detect(np.ascontiguousarray(small[..., ::-1]))
    except Exception as error:
        logger.warning("can't look for faces: %s", error)
        return []
    if rows is None:
        return []
    result = [Face(*(float(value) / scale for value in row[:4]), points=row[4:14].reshape(5, 2).astype(float) / scale, score=float(row[14]))
              for row in rows if np.isfinite(row).all() and min(row[2:4]) > 0]
    return sorted(result, key=lambda face: -face.height)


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
    differs = np.linalg.norm(lab - skin, axis=2) > 13
    if above.sum() < 20 or (above & differs).sum() < 0.3 * above.sum():
        return None, np.zeros(size, dtype=bool)
    color = np.median(lab[above & differs].astype(float), axis=0)
    alike = np.linalg.norm((lab - color) * (0.7, 1.0, 1.0), axis=2) < 16
    # long hair reaches the shoulders
    around = face.oval(size, 2.0, 1.9, 2.0) & ~face.oval(size, 0.9, 0.85, 1.05)
    hair = closed(opened(around & where & alike & differs, 0.02 * face.height), 0.04 * face.height)
    count, parts, stats = components(hair)
    if count < 2:
        return None, np.zeros(size, dtype=bool)
    touching = np.unique(parts[above & hair])
    return color, np.isin(parts, touching[touching > 0]) & (parts > 0)

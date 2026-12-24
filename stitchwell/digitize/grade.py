# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Is this good enough to be given away?  And if it isn't: what helps?

"good": stitch it.  "fair": look at it before you do, "poor": it will be a disappointment.  This only says what the design looks like.
Density, trims and time are known when there are stitches, see verdict in checks.py.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from ..machine import HOOP_MM
from ..model import PictureSettings
from . import background, features, photo, remarks
from . import faces as face_finder
from .color import norm, to_lab
from .faces import Face
from .masks import closed, convex_hull, distance_to, opened
from .picture import Picture
from .subject import Subject
from .words import is_rough

PIXELS_PER_MM = 6.0

# There has to be thread this close to everything (mm).  Somebody who draws goes over a line twice, and it is still one line.
NEAR, NEAR_DRAWN = 0.6, 1.2
# The edge of a thick line can fade as far as that from its thread (mm), and has less than this part of its contrast there
FADING, FADED = 1.3, 0.4
# another color, and not only another shade of it (Lab)
OTHER_COLOR = 40.0
# how much the color changes where an area ends (Lab on 1 mm)
EDGE = 15.0
# More pieces than that on a square centimeter are a mess
CROWDED = 4.5
# An outline looks broken if lines which are shorter than this (mm) have more than this share of its length
DASH, BROKEN = 6.0, 0.2
# Lines have to be this much darker or brighter than the fabric (lightness)
VISIBLE_LINES = 25.0
# Eyes and a mouth need this height of a face (mm).  Below the second one only somebody who fills the picture alone can be recognized.
CLEAR_FACE, SMALL_FACE = 34.0, 17.0
# Clip art has many round things.  What gets less than this from the detector isn't a face.
DRAWN_FACE = 0.88
# from one eye of an animal to the other one (mm)
EYES_APART = 10.0
# Eyes and mouth have to be this much darker than the skin around them, or nobody sees them (lightness)
VISIBLE = 15.0
# Dark patches of this size (squares with the distance of the eyes) hide the face of an animal.  In the photo these places are brighter than its
# eyes and its nose by at least this much (lightness).
PATCHES, NOT_AS_DARK = 0.08, 12.0
# The silhouette of an animal is enough if its face is smaller than this share of the design
ONLY_A_HEAD = 0.23
# How much skin can differ from the photo (Lab).  Everybody is very exact about faces.
SKIN = 13.0
# In a darker photo there is hardly anything to see (lightness of its brightest places)
DARK = 45.0
# A thing which touches the edge of the photo on so much of a side is only partly there.  How far away stitches still touch it (share of the size)
CUT, TOUCHING = 0.3, 0.025

NOTHING_LEFT = "There is nothing to stitch in this picture. Another picture with clear shapes will work better."
MISSING = "Some parts of the picture get no stitches. Choose more detail or more colors, or make the picture bigger."
MISSING_LINES = "Some lines of the picture are missing. Allow more colors, or try the style \"Filled\"."
BROKEN_LINES = "Many of these lines are only short pieces, so the outline looks broken. Make the picture bigger, or try the style \"Filled\"."
SMALL_PARTS = "Some small parts get lost in thread. Make the picture bigger, or crop it to the part you like best."
MORE_COLORS = "Some colors look quite different in thread. Allow more colors to get closer to the picture."
CROWDED_PIECES = "There are many tiny pieces close together, and thread needs some room. Make the picture bigger, or choose less detail."
PALE_LINES = "These lines are pale and hard to see on light fabric. A darker thread color shows them better."
USE_FILLED = "The style \"Sketch\" is made for photos. Drawings and clip art look best with \"Filled\" or \"Outline\"."
FACE_IS_LOST = "A face lost its eyes and mouth in thread. {advice}."
FACE_IS_SMALL = "The face is only {height:.0f} mm high, which is small for eyes and a smile. {advice}."
FACES_ARE_SMALL = "The faces are only {height:.0f} mm high, too small for eyes and a smile. {advice}."
PET_IS_SMALL = "The face is small, so the eyes are only dots. {advice}."
PET_LOOKS_AWAY = "The face of this animal is not clear in thread. A photo where it looks at the camera and both eyes can be seen works best."
MORE_ANIMALS = "Not every animal in this photo got a clear face. Crop it to the one you like best."
CROP_CLOSER = "crop closer to the face"
CROP_CLOSER_TO_SOME = "crop closer to one or two of them"
BIGGER = "make the picture {width} mm wide"
USE_SKETCH = "try the style \"Sketch\""
MORE_LIGHT = "take a photo with more light on the face"
FACE_HAS_PATCHES = "Light and shadow make patches on this face. The style \"Sketch\" shows it more clearly, or take a photo in softer light."
FUR_HAS_PATCHES = "Fur gets patches when it is filled with thread. Compare it with the style \"Sketch\", which often looks more alive."
PET_HAS_PATCHES = "Dark patches hide the face of this animal. Try the style \"Sketch\", or another number of colors."
NO_FACE = ("Without a clear face a photo is hard to recognize in thread, so look closely before you stitch. "
           "People and pets who look at the camera, drawings and clip art work best.")
FILLED_THING = ("A photo without a clear face loses a lot when it is filled with thread. "
                "Try the style \"Sketch\" or \"Outline\", or use a drawing or clip art instead.")
CUT_OFF = "Only a part of it is in the photo, so it is hard to recognize in thread. A photo which shows all of it works better."
NO_SUBJECT = "Nothing stands out clearly in this photo. Crop closer to what matters most, or take one thing in front of a plain wall."
TOO_DARK = "This photo is too dark to show much. A brighter photo, taken in daylight, will look much better."
THIN_LINES = "Thin lines sink into this fabric. They look much better on smooth fabrics like cotton."

# how bad something is: 1 makes a picture "fair", 2 makes it "poor"
Problem = Tuple[int, str]


@dataclass
class View:
    """What somebody expects and what she gets, both on her fabric.  All images have PIXELS_PER_MM and Lab colors."""
    seen: np.ndarray
    drawn: np.ndarray
    # where there is thread, and what belongs to the picture and not to its background
    thread: np.ndarray
    content: np.ndarray
    # the color of the fabric
    ground: np.ndarray

    @property
    def size(self) -> Tuple[int, int]:
        height, width = self.thread.shape
        return height, width


@dataclass
class Losses:
    """All of them are 0...1."""
    # how much of the picture has no thread, and how much of the thread has another color
    missing: float
    recolored: float
    # how much the small things look like the ones of the picture
    details: float


# Inkscape's library lets numpy raise errors for things which are harmless here
@np.errstate(invalid="ignore", divide="ignore")
def judge(picture: Picture, result: Artwork, settings: PictureSettings, fabric: Fabric) -> None:
    """Sets the grade and the advice: the worst problem, and what to do about it."""
    view = _view(picture, result, fabric)
    if not view.thread.any():
        result.grade, result.advice = "poor", result.notes[-1] if result.notes else NOTHING_LEFT
        return
    if picture.crayons and settings.style != "filled":
        # every stroke of a crayon has edges, and nobody misses them
        problems = _of_pale_lines(view)
    elif picture.kind == "photo":
        problems = _of_photo(picture, view, result, settings, fabric)
    else:
        problems = _of_words(result) + _of_flat(picture, view, result, settings)
    worst, advice = max(problems, key=lambda problem: problem[0], default=(0, ""))
    result.grade, result.advice = ("good", "fair", "poor")[worst], advice if worst else ""


def measure(picture: Picture, result: Artwork, fabric: Fabric) -> Losses:
    return _losses(_view(picture, result, fabric), NEAR_DRAWN if picture.kind == "drawing" else NEAR)


def _level(value: float, fair: float, poor: float) -> int:
    """0, 1 or 2.  Higher values are worse, use negative ones for what should be high."""
    return int(value > fair) + int(value > poor)


# ----------------------------------------------------------------------------------------------------------- the pictures

def _view(picture: Picture, result: Artwork, fabric: Fabric) -> View:
    # there can be an empty margin around the picture which isn't a part of its width
    scale = PIXELS_PER_MM / picture.pixels_per_mm
    size = max(1, round(picture.size[1] * scale)), max(1, round(picture.size[0] * scale))
    drawn = np.full((size[1], size[0], 3), _rgb(fabric.color), dtype=np.uint8)
    ground = to_lab(drawn[:1, :1])[0, 0]
    thread = np.zeros((size[1], size[0]), dtype=np.uint8)
    middle = np.array(size) / 2 - 0.5
    for shape in result.shapes:
        for part in getattr(shape.geometry, "geoms", [shape.geometry]):
            if part.geom_type == "Polygon" and not part.is_empty:
                rings = [((np.array(ring.coords) * PIXELS_PER_MM + middle) * 16).round().astype(np.int32)
                         for ring in (part.exterior, *part.interiors)]
                cv2.fillPoly(drawn, rings, _rgb(shape.color), cv2.LINE_AA, 4)
                cv2.fillPoly(thread, rings, 1, cv2.LINE_8, 4)
    seen = cv2.resize(picture.lab, size, interpolation=cv2.INTER_AREA)
    content = _content(picture, seen)
    if picture.kind != "photo":
        seen[~content & (thread == 0)] = ground
    return View(seen, to_lab(drawn), thread > 0, content, ground)


def _rgb(color: str) -> List[int]:
    return [int(color[start:start + 2], 16) for start in (1, 3, 5)]


def _content(picture: Picture, seen: np.ndarray) -> np.ndarray:
    size = seen.shape[1], seen.shape[0]
    if picture.opaque is not None:
        content = cv2.resize(picture.opaque.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    elif picture.plain is not None:
        content = cv2.resize(background.is_like(picture, picture.plain).astype(np.float32), size, interpolation=cv2.INTER_AREA) < 0.5
    elif picture.kind == "drawing":
        # what is darker than the paper around it, or has another color
        window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(size) // 25 * 2 + 1,) * 2)
        paper = cv2.morphologyEx(cv2.medianBlur(seen[..., 0], 5), cv2.MORPH_CLOSE, window)
        usual = np.median(seen[..., 1:].reshape(-1, 2), axis=0)
        content = (paper - seen[..., 0] > 10) | (norm(seen[..., 1:] - usual) > 14)
    else:
        return np.ones(seen.shape[:2], dtype=bool)
    return opened(content, 0.2 * PIXELS_PER_MM)


def _losses(view: View, near: float = NEAR) -> Losses:
    """near: how far away from thread (mm) nothing is missing yet"""
    content = max(int(view.content.sum()), 1)
    away = distance_to(view.thread)
    # there is only the fabric where something is missing
    contrast = np.where(view.content, norm(view.seen - view.ground), 0).astype(np.float32)
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(FADING * PIXELS_PER_MM) + 1,) * 2)
    fading = (away < FADING * PIXELS_PER_MM) & (contrast < FADED * cv2.dilate(contrast, window))
    missing = view.content & (away > near * PIXELS_PER_MM) & ~fading
    # nobody sees thinner things from an arm's length away
    seen, drawn = (cv2.GaussianBlur(image, (0, 0), 0.8 * PIXELS_PER_MM) for image in (view.seen, view.drawn))
    covered = view.thread & view.content
    recolored = covered & (norm(seen - drawn) > OTHER_COLOR)
    # with a little of the fabric around it, because the outline is what somebody recognizes first
    where = distance_to(closed(view.thread | view.content, 2 * PIXELS_PER_MM)) < 2 * PIXELS_PER_MM
    return Losses(float(missing.sum() / content), float(recolored.sum() / max(int(covered.sum()), 1)),
                  _alike(_small_things(view.seen[..., 0], where), _small_things(view.drawn[..., 0], where), where))


def _small_things(light: np.ndarray, where: np.ndarray) -> np.ndarray:
    """What is darker or brighter than its surroundings."""
    weight = where.astype(np.float32)
    small, wide = (cv2.GaussianBlur(light * weight, (0, 0), size * PIXELS_PER_MM) / (cv2.GaussianBlur(weight, (0, 0), size * PIXELS_PER_MM) + 1e-3)
                   for size in (0.5, 2.0))
    return np.asarray(small - wide)


def _alike(first: np.ndarray, second: np.ndarray, where: np.ndarray) -> float:
    """Correlation, 0...1."""
    if where.sum() < 50:
        return 0.0
    first, second = first[where] - first[where].mean(), second[where] - second[where].mean()
    return float(max(0.0, (first * second).mean() / max(first.std() * second.std(), 1e-6)))


# ----------------------------------------------------------------------------------------------------- clip art and drawings

def _of_words(result: Artwork) -> List[Problem]:
    """The note says from which size on the words can be read."""
    return [(1, note) for text in remarks.ABOUT_WORDS if text in result.remarks
            for note in result.notes if note.startswith(text.split("{")[0])]


def _of_flat(picture: Picture, view: View, result: Artwork, settings: PictureSettings) -> List[Problem]:
    if settings.style != "filled":
        return [*_of_lines(view, result, settings), *_of_drawn_faces(picture, view)]
    lost = _losses(view, NEAR_DRAWN if picture.kind == "drawing" else NEAR)
    problems = [(_level(lost.missing, 0.05, 0.15), MISSING), (_level(-lost.details, -0.75, -0.55), SMALL_PARTS),
                (int(_pieces_on_a_centimeter(view, result) > CROWDED), CROWDED_PIECES), *_of_drawn_faces(picture, view)]
    # paper has another color than the fabric, and that is as it should be
    return problems if picture.kind == "drawing" else [(_level(lost.recolored, 0.04, 0.4), MORE_COLORS), *problems]


def _of_drawn_faces(picture: Picture, view: View) -> List[Problem]:
    faces = [face for face in face_finder.find(picture.rgb) if face.person and face.score > DRAWN_FACE]
    height = max((face.height / picture.pixels_per_mm for face in faces), default=CLEAR_FACE)
    if height >= SMALL_FACE:
        return []
    text, closer = (FACE_IS_SMALL, CROP_CLOSER) if len(faces) == 1 else (FACES_ARE_SMALL, CROP_CLOSER_TO_SOME)
    return [(1, text.format(height=height, advice=_either(closer, _bigger(view, CLEAR_FACE / height))))]


def _of_lines(view: View, result: Artwork, settings: PictureSettings) -> List[Problem]:
    return [(_level(_lost_edges(view), 0.2, 0.4), MISSING_LINES), (int(settings.style == "sketch"), USE_FILLED), *_of_pale_lines(view),
            (int(_share_of_dashes(result) > BROKEN), BROKEN_LINES)]


def _share_of_dashes(result: Artwork) -> float:
    boxes = np.array([part.bounds for shape in result.shapes for part in getattr(shape.geometry, "geoms", [shape.geometry]) if not part.is_empty])
    lengths = (boxes[:, 2:] - boxes[:, :2]).max(axis=1)
    return float(lengths[lengths < DASH].sum() / max(lengths.sum(), 1e-6))


def _of_pale_lines(view: View) -> List[Problem]:
    light = view.drawn[..., 0]
    around, lines = light[~view.thread], light[view.thread]
    pale = len(around) > 0 and len(lines) > 0 and float(np.abs(lines - np.median(around)).mean()) < VISIBLE_LINES
    return [(int(pale), PALE_LINES)]


def _lost_edges(view: View) -> float:
    """0...1: there is no line where one color of the picture ends and another one begins"""
    seen = cv2.GaussianBlur(view.seen, (0, 0), 0.4 * PIXELS_PER_MM)
    steps = [cv2.Sobel(seen, cv2.CV_32F, x, y) * PIXELS_PER_MM / 8 for x, y in ((1, 0), (0, 1))]
    edges = np.sqrt(sum((step ** 2).sum(axis=2) for step in steps)) > EDGE
    lost = edges & (distance_to(view.thread) > 1.5 * PIXELS_PER_MM)
    return float(lost.sum() / max(int(edges.sum()), 1))


def _pieces_on_a_centimeter(view: View, result: Artwork) -> float:
    pieces = sum(len(getattr(shape.geometry, "geoms", [shape.geometry])) for shape in result.shapes)
    # the room between lines belongs to them
    used = float(closed(view.thread, 3 * PIXELS_PER_MM).sum()) / (10 * PIXELS_PER_MM) ** 2
    return pieces / max(used, 1e-6)


# ------------------------------------------------------------------------------------------------------------------- photos

def _of_photo(picture: Picture, view: View, result: Artwork, settings: PictureSettings, fabric: Fabric) -> List[Problem]:
    """Thread can show a face and not much more, so the face decides."""
    filled = settings.style == "filled"
    if picture.heads is None:
        picture.heads = [face.moved(0, 0, 1 / picture.close_scale) for face in face_finder.find(picture.close_look)]
    people = face_finder.important(picture.heads, picture.size)
    problems = _of_people(picture, view, people, filled) if people else _of_pet_or_thing(picture, view, result, filled)
    if is_rough(fabric) and not filled:
        problems.append((1, THIN_LINES))
    # the eyes of an animal are only the darkest places of its fur, so in a dark photo nobody can be sure about them
    worst = max((level for level, _advice in problems), default=0 if people else 1)
    if worst and float(np.percentile(picture.lab[..., 0].astype(float), 98)) < DARK:
        return [(worst, TOO_DARK)]
    return problems


def _of_people(picture: Picture, view: View, people: List[Face], filled: bool) -> List[Problem]:
    height = people[0].height / picture.pixels_per_mm
    alone = len(people) == 1
    fills_it = people[0].height > 0.5 * picture.size[0]
    problems: List[Problem] = []
    faces = [face.moved(0, 0, PIXELS_PER_MM / picture.pixels_per_mm) for face in people]
    if any(_strongest_feature(view, face) < VISIBLE for face in faces):
        problems.append((2, FACE_IS_LOST.format(advice=_either(None if fills_it else CROP_CLOSER, USE_SKETCH if filled else MORE_LIGHT))))
    if height < CLEAR_FACE:
        closer = None if fills_it else CROP_CLOSER if alone else CROP_CLOSER_TO_SOME
        problems.append((1 if alone or height >= SMALL_FACE else 2, (FACE_IS_SMALL if alone else FACES_ARE_SMALL).format(
            height=height, advice=_either(closer, _bigger(view, CLEAR_FACE / height)))))
    if filled and _difference_of(view, faces[0]) > SKIN:
        problems.append((1, FACE_HAS_PATCHES))
    return problems


def _bigger(view: View, factor: float) -> Optional[str]:
    """None, if it isn't possible"""
    width, height = (float(np.ptp(np.flatnonzero(view.thread.any(axis=axis)))) / PIXELS_PER_MM * factor for axis in (0, 1))
    fits = min(width, height) <= min(HOOP_MM) and max(width, height) <= max(HOOP_MM)
    return BIGGER.format(width=5 * int(np.ceil(width / 5))) if fits else None


def _either(*ways: Optional[str]) -> str:
    text = ", or ".join(way for way in ways if way) or MORE_LIGHT
    return text[0].upper() + text[1:]


def _strongest_feature(view: View, face: Face) -> float:
    """How much darker the eyes or the mouth are than what is around them."""
    places = (face.points[0], face.points[1], (face.points[3] + face.points[4]) / 2)
    return max(_darker(view.drawn[..., 0], place, 0.09 * face.height, 0.22 * face.height) for place in places)


def _darker(light: np.ndarray, place: np.ndarray, near: float, far: float) -> float:
    rows, columns = np.mgrid[0:light.shape[0], 0:light.shape[1]].astype(np.float32)
    distance = np.hypot(columns - place[0], rows - place[1])
    inside, around = light[distance < near], light[(distance > 0.55 * far) & (distance < far)]
    return float(np.median(around) - np.percentile(inside, 10)) if len(inside) and len(around) else 0.0


def _difference_of(view: View, face: Face) -> float:
    inside = face.oval(view.size)
    seen, drawn = (cv2.GaussianBlur(image, (0, 0), 0.08 * face.height) for image in (view.seen, view.drawn))
    return float(norm(seen - drawn)[inside].mean()) if inside.any() else 0.0


def _of_pet_or_thing(picture: Picture, view: View, result: Artwork, filled: bool) -> List[Problem]:
    pets, seen = _faces_of_pets(picture, view)
    clear = [pet for pet in pets if len(pet.eyes) == 2 and pet.nose is not None]
    unclear = [face for face in seen if all(np.hypot(*(pet.middle - face.center)) > 0.8 * face.height for pet in clear)]
    problems: List[Problem] = [(1, FUR_HAS_PATCHES)] if filled else []
    if filled and any(_dark_patches(view, pet) > PATCHES for pet in clear):
        problems.append((2, PET_HAS_PATCHES))
    if clear:
        apart = min(pet.size for pet in clear) / PIXELS_PER_MM
        if unclear:
            problems.append((1, MORE_ANIMALS))
        if apart < EYES_APART:
            fills_it = apart > 0.15 * max(view.size) / PIXELS_PER_MM
            problems.append((1, PET_IS_SMALL.format(advice=_either(None if fills_it else CROP_CLOSER, _bigger(view, EYES_APART / apart)))))
        return problems
    if unclear and (pets or not filled and not _is_cut_off(picture, view)):
        # nobody recognizes a pet by a tangle of lines where its face should be
        height = max(face.height for face in unclear)
        return [*problems, (1 if pets or height < ONLY_A_HEAD * max(view.size) else 2, PET_LOOKS_AWAY)]
    if photo.ROUND_FRAME in result.notes:
        return [(2, NO_SUBJECT)]
    if _is_cut_off(picture, view):
        return [(2, CUT_OFF)]
    return [(2, FILLED_THING) if filled else (1, NO_FACE)]


def _is_visible(view: View, pet: features.PetFace) -> bool:
    spots = [*pet.eyes, *([pet.nose] if pet.nose else [])]
    return all(_darker(view.drawn[..., 0], spot.middle, 0.12 * pet.size, 0.6 * pet.size) > VISIBLE for spot in spots)


def _dark_patches(view: View, pet: features.PetFace) -> float:
    """How much of the face has the thread of the eyes and the nose, although it is brighter in the photo."""
    spots = [*pet.eyes, *([pet.nose] if pet.nose else [])]
    rows, columns = np.mgrid[0:view.size[0], 0:view.size[1]].astype(np.float32)
    near = [np.hypot(columns - spot.middle[0], rows - spot.middle[1]) for spot in spots]
    seen, drawn = view.seen[..., 0], view.drawn[..., 0]
    middles = np.any([distance < 0.3 * PIXELS_PER_MM for distance in near], axis=0)
    face = np.hypot(columns - pet.middle[0], rows - pet.middle[1]) < 1.6 * pet.size
    dark = face & view.thread & (drawn < np.percentile(drawn[middles], 20) + 8) & (seen > np.percentile(seen[middles], 20) + NOT_AS_DARK)
    dark &= np.all([distance > 0.3 * pet.size for distance in near], axis=0)
    # the lines of a mouth are thinner
    return float(opened(dark, 0.8 * PIXELS_PER_MM).sum()) / pet.size ** 2


def _faces_of_pets(picture: Picture, view: View) -> Tuple[List[features.PetFace], List[Face]]:
    """The ones which can be seen in the design, and the ones in the photo.  Other lines can look like a face too, but only by chance."""
    if picture.pets is None:
        size = picture.close_look.shape[1], picture.close_look.shape[0]
        whole = convex_hull(view.thread)
        close = cv2.resize(whole.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        photo.pets_of(picture, Subject(whole, "cut", whole, picture.heads or [], close))
    scale = PIXELS_PER_MM / picture.pixels_per_mm
    heads = [face.moved(0, 0, scale) for face in picture.heads or [] if not face.person]
    # a whole horse can look like a face too, but not in several sizes of the photo
    seen = [face for face in heads if face.score >= face_finder.ANIMAL and any(face.is_at(other) for other in heads if other is not face)]
    drawn = [pet.enlarged(scale) for pet in picture.pets or []]
    return [pet for pet in drawn if _is_visible(view, pet)], seen


def _is_cut_off(picture: Picture, view: View) -> bool:
    """The thing goes on where the photo ends.  Below it there is often a table, and that is no problem."""
    whole = convex_hull(view.thread)
    edge = max(1, round(TOUCHING * max(view.size)))
    left, top, right, _bottom = picture.region
    sides = (left < 0.003, whole[:, :edge], 1), (right > 0.997, whole[:, -edge:], 1), (top < 0.003, whole[:edge], 0)
    return any(is_end and strip.any(axis=axis).mean() > CUT for is_end, strip, axis in sides)

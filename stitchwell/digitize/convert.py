# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""From a picture to shapes in stitching order."""

import logging
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import areas, background, drawing, flat, grade, lines, outline, photo, remarks, sketch, words
from .color import to_hex
from .masks import NOTHING, parts_of
from .picture import Picture, read_picture
from .shapes import NEARLY_RIGHT, Maker, box_around, place


logger = logging.getLogger("stitchwell")


# Inkscape's library lets numpy raise errors for things which are harmless here
@np.errstate(invalid="ignore", divide="ignore", over="ignore")
def digitize(path: str, width: float, settings: PictureSettings, fabric: Fabric) -> Artwork:
    """width: of the embroidery in mm, without the empty margin of the picture.  0: the natural size."""
    # the border lies around the picture, and both together have the size which was asked for
    edge = min(outline.BORDER_OUTSIDE, 0.1 * width) if settings.border else 0.0
    result = _digitize(path, width, edge, settings, fabric)
    excess = result.width - width
    if settings.border and width and result.shapes and abs(excess) > 0.02 * width:
        # small pictures: the border is a large part of the width
        result = _digitize(path, width, min(edge + excess / 2, 0.35 * width), settings, fabric)
    return result


def _digitize(path: str, width: float, edge: float, settings: PictureSettings, fabric: Fabric) -> Artwork:
    """edge: what the border needs on each side."""
    try:
        picture = read_picture(path, width - 2 * edge, settings.crop)
        if _is_empty(picture, settings):
            return Artwork(picture.width_mm, picture.height_mm, [], [*picture.notes, remarks.EMPTY], [remarks.EMPTY], "poor", remarks.EMPTY)
        # the corners of a picture which fills everything don't show the background any more
        picture.plain = _plain_color(picture, settings)
        picture, settings = _without_margin(picture, path, settings)
    except (OSError, ValueError, SyntaxError, MemoryError) as error:
        logger.warning("can't read %s: %s", path, error)
        return Artwork(width, width, [], [remarks.UNREADABLE], [remarks.UNREADABLE], "poor", remarks.UNREADABLE)
    wanted = width or picture.width_mm
    result = _convert(picture, path, settings, fabric)
    if result.shapes:
        picture, result = _with_full_width(picture, result, path, settings, fabric, wanted - 2 * edge)
    # the border is not a part of the picture
    grade.judge(picture, result, settings, fabric)
    if settings.border and result.shapes:
        result.shapes += outline.border_of(result.shapes, Maker(picture, fabric), fabric)
    place(result, wanted)
    return result


def _convert(picture: Picture, path: str, settings: PictureSettings, fabric: Fabric) -> Artwork:
    result = Artwork(picture.width_mm, picture.height_mm, [], notes=list(picture.notes))
    if settings.style == "sketch" or (picture.kind == "photo" and settings.style == "outline"):
        sketch.convert(picture, path, settings, fabric, result, hatching=settings.style == "sketch")
    elif picture.kind == "photo":
        photo.convert(picture, path, settings, fabric, _limits(settings, fabric, picture), result)
    else:
        background.add_margin(picture, picture.plain)
        _convert_flat(picture, settings, fabric, result)
    return result


def _with_full_width(picture: Picture, result: Artwork, path: str, settings: PictureSettings, fabric: Fabric,
                     width: float) -> Tuple[Picture, Artwork]:
    """Once more, if the stitches are much narrower than the picture because the background or words were left out."""
    left, top, right, bottom = box_around(result.shapes)
    if (right - left) * NEARLY_RIGHT[1] > width:
        return picture, result
    crop = settings.crop
    if picture.kind == "photo" or settings.style == "sketch":
        # the same picture, only larger: what the subject is depends on what is around it
        width *= width / (right - left)
    else:
        crop = _inside(crop, (left / picture.width_mm + 0.5, top / picture.height_mm + 0.5,
                              right / picture.width_mm + 0.5, bottom / picture.height_mm + 0.5))
    closer = read_picture(path, width, crop)
    closer.kind, closer.plain = picture.kind, picture.plain
    again = _convert(closer, path, replace(settings, crop=crop), fabric)
    if not again.shapes:
        return picture, result
    remarks.keep_words(result, again)
    return closer, again


def _is_empty(picture: Picture, settings: PictureSettings) -> bool:
    if picture.opaque is not None:
        return not picture.opaque.any()
    return bool(settings.background != "keep" and np.ptp(picture.rgb, axis=(0, 1)).max() < 6)


def _plain_color(picture: Picture, settings: PictureSettings) -> Optional[np.ndarray]:
    """The color of the background which is not stitched."""
    if picture.opaque is not None or settings.background == "keep" or picture.kind != "flat":
        return None
    return background.plain_color(picture, settings.background == "remove")


def _without_margin(picture: Picture, path: str, settings: PictureSettings) -> Tuple[Picture, PictureSettings]:
    """The picture again, but only what isn't empty, and as wide as the whole picture was.  The settings have the crop for it."""
    if settings.background == "keep":
        return picture, settings
    if picture.kind == "drawing":
        box = drawing.content_box(picture)
    else:
        box = background.content_box(picture, picture.plain)
    if box is None:
        return picture, settings
    crop = _inside(settings.crop, box)
    closer = read_picture(path, picture.width_mm, crop)
    closer.kind, closer.plain = picture.kind, picture.plain
    return closer, replace(settings, crop=crop)


def _inside(crop: Optional[List[float]], box: Tuple[float, float, float, float]) -> List[float]:
    """The crop of the whole picture for a part of what was cropped already.  All numbers are 0...1."""
    left, top, right, bottom = crop if crop and len(crop) == 4 else (0.0, 0.0, 1.0, 1.0)
    left, right, top, bottom = min(left, right), max(left, right), min(top, bottom), max(top, bottom)
    x1, y1, x2, y2 = (min(max(value, 0.0), 1.0) for value in box)
    return [left + x1 * (right - left), top + y1 * (bottom - top), left + x2 * (right - left), top + y2 * (bottom - top)]


def _limits(settings: PictureSettings, fabric: Fabric, picture: Picture) -> areas.Limits:
    factor = 4 ** (0.5 - min(max(settings.detail, 0.0), 1.0))
    if picture.kind == "photo":
        return areas.Limits(speck=9 * factor, contrast_speck=2.5 * factor, narrow=1.5 * factor ** 0.5,
                            satin_max=min(6.2, fabric.max_satin_width - 0.3), smooth=0.8, contrast=32)
    # the outline of a small picture is only known as exactly as its pixels
    return areas.Limits(speck=5 * factor, contrast_speck=(3.0 if picture.kind == "drawing" else 1.2) * factor, narrow=1.0 * factor ** 0.5,
                        hole=0.2 if picture.kind == "drawing" else 0.5,
                        line_max=min(5.0, fabric.max_satin_width - 0.5), satin_max=min(6.2, fabric.max_satin_width - 0.3),
                        smooth=float(np.clip(1.3 * picture.grain, 0.3, 1.0)), tolerance=float(np.clip(1.2 * picture.grain, 0.12, 0.4)))


@dataclass
class _ColorMap:
    """Which thread belongs to which pixel."""
    colors: np.ndarray
    labels: np.ndarray
    # for each color the pixels of its lines
    lines: Dict[int, np.ndarray]
    # number of details which are too small
    lost: int
    words: List[words.Words]
    small_words: words.SmallWords
    # white gaps which are not stitched could be a part of the subject
    unsure_gaps: bool

    def used(self) -> int:
        return len({int(label) for label in np.unique(self.labels) if label != NOTHING} | set(self.lines) | set(self.small_words.thin))


def _convert_flat(picture: Picture, settings: PictureSettings, fabric: Fabric, result: Artwork) -> None:
    ppm = picture.pixels_per_mm
    limits = _limits(settings, fabric, picture)
    hand_drawn = picture.kind == "drawing"
    thin = np.zeros(picture.size, dtype=bool) if hand_drawn else flat.thicken_hairlines(picture)
    on_paper = hand_drawn and settings.background != "keep"
    plain = picture.plain
    result.background_removed = on_paper or plain is not None or picture.opaque is not None
    # The background needs no thread, except if there is the same color inside
    found = _find_colors(picture, settings.color_count + (plain is not None), plain, on_paper, limits, fabric)
    if found.used() > max(settings.color_count, 2):
        found = _find_colors(picture, max(settings.color_count, 2), plain, on_paper, limits, fabric)
    remarks.about_words(result, found.words, thin, found.small_words.left_out, fabric, ppm)
    remarks.about_nothing(result, found.labels, plain is not None)
    if found.unsure_gaps:
        remarks.add(result, remarks.WHITE_IS_FABRIC)
    if found.lost > 2:
        remarks.add(result, remarks.DETAILS_LOST, count=found.lost)

    if settings.style == "outline":
        _only_lines(found.labels, found.colors, found.lines, fabric, ppm)
    maker = Maker(picture, fabric)
    names = [to_hex(color) for color in found.colors]
    art = {index: lines.find_line_art(mask, maker, solid=found.labels == index, hand_drawn=hand_drawn) for index, mask in reversed(found.lines.items())}
    # thin lines sink into rough fabrics
    satin_from = 0.0 if words.is_rough(fabric) else 0.65 * fabric.min_satin_width * ppm
    lines.choose_kinds([part for parts in art.values() for part in parts], satin_from, hand_drawn)
    thin_letters = {index: lines.find_line_art(mask, maker) for index, mask in found.small_words.thin.items()}
    lines.choose_kinds([part for parts in thin_letters.values() for part in parts], np.inf)
    line_shapes = [shape for group in (art, thin_letters) for index, parts in group.items() for part in parts
                   for shape in lines.stitch_lines(part, names[index], maker)]
    area_shapes = areas.shapes_of(found.labels, found.lines, names, limits, maker, maker.covered(line_shapes))
    lines.without_double_underlay(line_shapes, area_shapes)
    result.shapes = area_shapes + line_shapes


def _find_colors(picture: Picture, count: int, plain: Optional[np.ndarray], on_paper: bool, limits: areas.Limits,
                 fabric: Fabric) -> _ColorMap:
    """plain: the color of the background.  on_paper: only the lines of a drawing are wanted."""
    ppm = picture.pixels_per_mm
    if on_paper:
        colors, labels = drawing.find_colors(picture, count)
    else:
        visible = np.ones(picture.size, dtype=bool) if picture.opaque is None else picture.opaque
        colors, labels = flat.find_colors(picture, visible, count, plain)
    letters = words.find_words(labels, len(colors), ppm)
    small_words = words.take_out(labels, letters, fabric, NOTHING if plain is None else len(colors) - 1)
    labels, lost = areas.absorb_specks(labels, colors, limits, ppm)
    if plain is not None:
        labels[background.outside_of(labels == len(colors) - 1, ppm)] = NOTHING
        labels, _lost = areas.absorb_specks(labels, colors, limits, ppm, whiskers=False)
    elif picture.opaque is not None:
        areas.close_gaps(labels, colors, ppm)
    line_masks = areas.find_line_masks(labels, colors, limits, ppm, picture.kind == "drawing")
    unsure = False
    if plain is not None:
        gaps, unsure = background.gaps_between_parts(labels, len(colors) - 1, _all_pixels(line_masks, labels), ppm)
        if gaps.any():
            labels[gaps] = NOTHING
            line_masks = areas.find_line_masks(labels, colors, limits, ppm)
        _open_line_drawings(labels, len(colors) - 1, line_masks)
    return _ColorMap(colors, labels, line_masks, lost, letters, small_words, unsure)


def _all_pixels(line_masks: Dict[int, np.ndarray], labels: np.ndarray) -> np.ndarray:
    result = np.zeros(labels.shape, dtype=bool)
    for mask in line_masks.values():
        result |= mask
    return result


def _open_line_drawings(labels: np.ndarray, white: int, line_masks: Dict[int, np.ndarray]) -> None:
    """The white inside of letters and simple line drawings is the fabric.  It is only stitched where there are other colors too."""
    all_lines = _all_pixels(line_masks, labels)
    for box, part, _area in parts_of(labels != NOTHING, margin=1):
        content = labels[box][part & ~all_lines[box]]
        if not len(content) or (content == white).mean() > 0.995:
            region = labels[box]
            region[part & (region == white)] = NOTHING


def _only_lines(labels: np.ndarray, colors: np.ndarray, line_masks: Dict[int, np.ndarray], fabric: Fabric, ppm: float) -> None:
    """Lines where areas end, and no areas except for small dark ones like eyes."""
    if not (labels != NOTHING).any():
        return
    main = outline.add_edges(labels, colors, line_masks, max(0.6, 0.7 * fabric.min_satin_width), ppm)
    solid = np.zeros(labels.shape, dtype=bool)
    for box, part, area in parts_of((labels == main) & ~line_masks[main]):
        if area < 60 * ppm ** 2:
            solid[box] |= part
    labels[~solid & ~line_masks[main]] = NOTHING

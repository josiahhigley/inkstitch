# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""From a picture to shapes in stitching order."""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import areas, background, drawing, flat, grade, lines, outline, photo, remarks, sketch
from .color import to_hex
from .masks import NOTHING, parts_of
from .picture import Picture, read_picture
from .shapes import Maker


logger = logging.getLogger("stitchwell")


# Inkscape's library lets numpy raise errors for things which are harmless here
@np.errstate(invalid="ignore", divide="ignore", over="ignore")
def digitize(path: str, width: float, settings: PictureSettings, fabric: Fabric) -> Artwork:
    # the border lies around the picture, and both together have the size which was asked for
    edge = min(outline.BORDER_OUTSIDE, 0.1 * width) if settings.border else 0.0
    try:
        picture = read_picture(path, width - 2 * edge, settings.crop)
    except (OSError, ValueError, SyntaxError, MemoryError) as error:
        logger.warning("can't read %s: %s", path, error)
        return Artwork(width, width, [], [remarks.UNREADABLE], grade="poor", advice=remarks.UNREADABLE)
    result = Artwork(picture.width_mm, picture.height_mm, [], notes=picture.notes)
    if (picture.opaque is not None and not picture.opaque.any()) or (picture.opaque is None and np.ptp(picture.rgb, axis=(0, 1)).max() < 6
                                                                     and settings.background != "keep"):
        result.notes.append(remarks.EMPTY)
        result.grade, result.advice = "poor", remarks.EMPTY
        return result
    if settings.style == "sketch" or (picture.kind == "photo" and settings.style == "outline"):
        sketch.convert(picture, path, settings, fabric, result, hatching=settings.style == "sketch")
    elif picture.kind == "photo":
        photo.convert(picture, path, settings, fabric, _limits(settings, fabric, picture), result)
    else:
        _convert_flat(picture, settings, fabric, result)
    # the border is not a part of the picture
    grade.judge(picture, result, settings, fabric)
    if settings.border and result.shapes:
        borders = outline.border_of(result.shapes, Maker(picture, fabric), fabric)
        result.shapes += borders
        for left, top, right, bottom in [border.geometry.bounds for border in borders]:
            result.width = max(result.width, 2 * right, -2 * left)
            result.height = max(result.height, 2 * bottom, -2 * top)
    return result


def _limits(settings: PictureSettings, fabric: Fabric, picture: Picture) -> areas.Limits:
    factor = 4 ** (0.5 - min(max(settings.detail, 0.0), 1.0))
    if picture.kind == "photo":
        return areas.Limits(speck=9 * factor, contrast_speck=2.5 * factor, narrow=1.5 * factor ** 0.5,
                            satin_max=min(6.2, fabric.max_satin_width - 0.3), smooth=0.8, contrast=32)
    # the outline of a small picture is only known as exactly as its pixels
    return areas.Limits(speck=5 * factor, contrast_speck=(3.0 if picture.kind == "drawing" else 1.2) * factor, narrow=1.0 * factor ** 0.5,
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
    # of the smallest letters in mm
    letters: Optional[float]
    notes: List[str]

    def used(self) -> int:
        return len({int(label) for label in np.unique(self.labels) if label != NOTHING} | set(self.lines))


def _convert_flat(picture: Picture, settings: PictureSettings, fabric: Fabric, result: Artwork) -> None:
    ppm = picture.pixels_per_mm
    limits = _limits(settings, fabric, picture)
    hand_drawn = picture.kind == "drawing"
    thin = np.zeros(picture.size, dtype=bool) if hand_drawn else flat.thicken_hairlines(picture)
    on_paper = hand_drawn and settings.background != "keep"
    plain = None
    if not on_paper and picture.opaque is None and settings.background != "keep":
        plain = background.plain_color(picture, settings.background == "remove")
    result.background_removed = on_paper or plain is not None or picture.opaque is not None
    # The background needs no thread, except if there is the same color inside
    found = _find_colors(picture, settings.color_count + (plain is not None), plain, on_paper, limits)
    if found.used() > max(settings.color_count, 2):
        found = _find_colors(picture, max(settings.color_count, 2), plain, on_paper, limits)
    result.notes += remarks.about_words(found.letters, thin, fabric, ppm) + found.notes + remarks.about_details(found.lost)

    if settings.style == "outline":
        _only_lines(found.labels, found.colors, found.lines, fabric, ppm)
    maker = Maker(picture, fabric)
    names = [to_hex(color) for color in found.colors]
    line_shapes = [shape for index, mask in reversed(found.lines.items())
                   for art in lines.find_line_art(mask, maker, satin_from=0.74 if hand_drawn else 0.65, solid=found.labels == index,
                                                  hand_drawn=hand_drawn)
                   for shape in lines.stitch_lines(art, names[index], maker)]
    result.shapes = areas.shapes_of(found.labels, found.lines, names, limits, maker, maker.covered(line_shapes)) + line_shapes


def _find_colors(picture: Picture, count: int, plain: Optional[np.ndarray], on_paper: bool, limits: areas.Limits) -> _ColorMap:
    """plain: the color of the background.  on_paper: only the lines of a drawing are wanted."""
    ppm = picture.pixels_per_mm
    if on_paper:
        colors, labels = drawing.find_colors(picture, count)
    else:
        visible = np.ones(picture.size, dtype=bool) if picture.opaque is None else picture.opaque
        colors, labels = flat.find_colors(picture, visible, count, plain)
    letters = remarks.height_of_words(labels, len(colors), ppm)
    labels, lost = areas.absorb_specks(labels, colors, limits, ppm)
    if plain is not None:
        labels[background.outside_of(labels == len(colors) - 1, ppm)] = NOTHING
        labels, _lost = areas.absorb_specks(labels, colors, limits, ppm, whiskers=False)
    elif picture.opaque is not None:
        areas.close_gaps(labels, colors, ppm)
    line_masks = areas.find_line_masks(labels, colors, limits, ppm, picture.kind == "drawing")
    notes = remarks.about_nothing(labels, plain is not None)
    if plain is not None:
        _open_line_drawings(labels, len(colors) - 1, line_masks)
    return _ColorMap(colors, labels, line_masks, lost, letters, notes)


def _open_line_drawings(labels: np.ndarray, white: int, line_masks: Dict[int, np.ndarray]) -> None:
    """The white inside of letters and simple line drawings is the fabric.  It is only stitched where there are other colors too."""
    all_lines = np.zeros(labels.shape, dtype=bool)
    for mask in line_masks.values():
        all_lines |= mask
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

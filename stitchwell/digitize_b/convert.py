# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The steps from a picture to artwork."""

from typing import List, Tuple

import numpy as np
from shapely.affinity import translate

from ..artwork import ArtShape, Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import background, labels as label_maps, layers, picture as pictures
from .colors import lab_to_hex
from .labels import NOTHING
from .picture import Picture
from .shapes import area_shape, line_route, satin_route

DEFAULT_WIDTH = 100.0
# pixels of the long side while working
WORK_SIZE = 1000


def digitize(path: str, width: float, settings: PictureSettings, fabric: Fabric) -> Artwork:
    picture = pictures.load(path)
    picture = picture.cut(pictures.crop_box(picture.size, settings.crop))
    picture.kind = pictures.find_kind(picture)
    count = int(np.clip(settings.color_count, 2, 12))
    return _clipart(picture, width or DEFAULT_WIDTH, count, settings, fabric)


def _clipart(picture: Picture, width: float, count: int, settings: PictureSettings, fabric: Fabric) -> Artwork:
    if settings.background != "keep":
        picture = _cut_margins(picture)
    enlarged = WORK_SIZE / max(picture.size)
    picture = picture.limited(WORK_SIZE, enlarge=True)
    found, palette, _lab = label_maps.flat_labels(picture, count, enlarged)
    found = label_maps.smoothed(found, 1.0 + 0.4 * max(enlarged - 1, 0))
    found, removed = background.remove_plain_background(found, settings.background)
    found = _trimmed(found)
    pixels_per_mm = found.shape[1] / width
    limits = layers.Limits.for_fabric(fabric, settings.detail)
    found, lost = layers.clean(found, palette, pixels_per_mm, limits)
    stack = layers.build_layers(found, palette, pixels_per_mm, limits)
    layers.choose_angles([area for layer in stack for area in layer.areas])
    size = (width, found.shape[0] / pixels_per_mm)
    shapes = _shapes(stack, palette, fabric)
    return Artwork(size[0], size[1], _centered(shapes, size), background_removed=removed)


def _cut_margins(picture: Picture) -> Picture:
    """Leave out empty margins before the size is changed, so small subjects keep their details."""
    small = picture.limited(500)
    if small.opaque is not None:
        subject = small.opaque
    else:
        from .colors import to_lab
        lab = to_lab(small.rgb)
        edge = np.concatenate([lab[:2].reshape(-1, 3), lab[-2:].reshape(-1, 3), lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3)])
        color = np.median(edge, axis=0)
        if (np.abs(edge - color).max(axis=1) < 8).mean() < 0.9:
            return picture
        subject = np.abs(lab - color).max(axis=2) > 12
    if not subject.any():
        return picture
    rows, columns = np.flatnonzero(subject.sum(axis=1) > 1), np.flatnonzero(subject.sum(axis=0) > 1)
    if not len(rows) or not len(columns):
        return picture
    factor = picture.size[0] / small.size[0]
    margin = 0.03 * max(picture.size)
    box = (max(0, round(columns[0] * factor - margin)), max(0, round(rows[0] * factor - margin)),
           min(picture.size[1], round((columns[-1] + 1) * factor + margin)), min(picture.size[0], round((rows[-1] + 1) * factor + margin)))
    return picture.cut(box)


def _trimmed(found: np.ndarray) -> np.ndarray:
    used = found != NOTHING
    if not used.any():
        return found
    rows, columns = np.flatnonzero(used.any(axis=1)), np.flatnonzero(used.any(axis=0))
    return found[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1].copy()


def _shapes(stack: List[layers.Layer], palette: np.ndarray, fabric: Fabric) -> List[ArtShape]:
    shapes: List[ArtShape] = []
    for layer in stack:
        color = lab_to_hex(palette[layer.label])
        shapes += [area_shape(color, area.geometry, area.angle) for area in layer.areas]
        shapes += satin_route(color, layer.columns, fabric)
        shapes += line_route(color, layer.lines)
    return shapes


def _centered(shapes: List[ArtShape], size: Tuple[float, float]) -> List[ArtShape]:
    from inkex import Path, Transform
    offset = -size[0] / 2, -size[1] / 2
    for shape in shapes:
        shape.d = str(Path(shape.d).transform(Transform(translate=offset)))
        shape.geometry = translate(shape.geometry, *offset)
    return shapes

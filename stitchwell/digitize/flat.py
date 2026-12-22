# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Clip art, logos and vector art: find the few real colors, whatever scaling and JPEG have done to them."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .color import difference, norm
from .masks import NOTHING, distance_inside, distance_to, fill_from_neighbours, grow, opened, parts_of
from .picture import Picture

# Two threads which are more similar than this look like a mistake
SAME_COLOR = 8.0
# Everything which differs more from the background than this belongs to the picture, in files with exact colors and in JPEG files
LIKE_BACKGROUND, LIKE_BLURRY_BACKGROUND = 2.5, 4.0


def find_colors(picture: Picture, visible: np.ndarray, count: int, fixed: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The colors (Lab) and which one every visible pixel has.  fixed: a color which has to be in the result, it is the last one."""
    edges = _find_edges(picture)
    sure = visible & ~edges.any
    if not sure.any():
        sure = visible
    # exact colors are meant like that
    same = 0.7 * SAME_COLOR if picture.exact else SAME_COLOR
    pixels = picture.lab[sure if fixed is None else sure & ~_like_background(picture, fixed, same)]
    if len(pixels):
        colors, areas = groups(pixels, picture.pixels_per_mm ** 2, same)
        colors, areas = _drop_halos(picture, sure, colors, areas, fixed)
        colors = merge_colors(colors, areas, count - (fixed is not None), same, mix=not picture.exact)
    else:
        colors = np.zeros((0, 3))
    if fixed is not None:
        colors = np.vstack([colors, fixed])
    labels = _assign(picture, visible, sure, colors, edges)
    labels = remove_stripes(labels, colors, picture.pixels(0.35))
    return colors, _with_calm_borders(picture, labels, len(colors), edges) if picture.soft else labels


def _with_calm_borders(picture: Picture, labels: np.ndarray, count: int, edges: "Edges") -> np.ndarray:
    """Where a color fades into another one, there is no edge to follow, and every little shadow would make the border ragged."""
    result = labels.copy()
    for box, part, _area in parts_of((labels != NOTHING) & ~grow(edges.busy, picture.pixels(0.4))):
        here = [index for index in range(count) if (part & (labels[box] == index)).any()]
        if len(here) > 1:
            votes = [cv2.GaussianBlur((part & (labels[box] == index)).astype(np.float32), (0, 0), picture.pixels(1.8)) for index in here]
            result[box][part] = np.array(here)[np.argmax(votes, axis=0)][part]
    return result


def _like_background(picture: Picture, color: np.ndarray, same: float) -> np.ndarray:
    """A pale area is not a part of the background: it would be a hole."""
    off = difference(picture.lab, color)
    if picture.exact:
        return off < LIKE_BACKGROUND
    # Around everything in a JPEG file there are pale shadows
    pale = (off > LIKE_BLURRY_BACKGROUND) & (off < same)
    return off < same if not pale.any() else (off < same) & ~opened(pale, picture.pixels(max(0.8, 5 * picture.grain)))


def thicken_hairlines(picture: Picture) -> np.ndarray:
    """Lines which are thinner than thread would get lost between the colors on both sides.  Returns everything which is that thin."""
    ppm = picture.pixels_per_mm
    lightness = picture.lab[..., 0] if picture.opaque is None else np.where(picture.opaque, picture.lab[..., 0], np.float32(100))
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(0.3 * ppm) + 1,) * 2)
    depth = cv2.morphologyEx(lightness, cv2.MORPH_CLOSE, window) - lightness
    hairs = np.zeros(depth.shape, dtype=bool)
    dark = depth > 7
    # a line can end in a big dot
    for box, part, _area in parts_of(dark & ~opened(dark, max(0.33 * ppm, 2.1))):
        if depth[box][part].max() > 18 and np.hypot(*part.shape) > 2.5 * ppm:
            hairs[box] |= part
    if not hairs.any():
        return depth > 18
    # the darkest places have the best color
    around = np.ones((2 * round(2.0 * ppm) + 1,) * 2, dtype=np.uint8)
    middle = hairs & (lightness <= cv2.erode(lightness, around) + 3)
    if not middle.any():
        # every hair lies next to something darker
        return depth > 18
    _distance, nearest = cv2.distanceTransformWithLabels((~middle).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.zeros((nearest.max() + 1, 3), dtype=np.float32)
    colors[nearest[middle]] = _darkest_alike(picture.lab[middle])
    inside = distance_inside(hairs)
    center = hairs & (inside >= cv2.dilate(inside, np.ones((3, 3), dtype=np.uint8)) - 0.01)
    wide = hairs | grow(center, 0.24 * ppm)
    # colors on both sides take a part of the line away, the fabric doesn't
    ground = ~picture.opaque if picture.opaque is not None else np.zeros(dark.shape, dtype=bool)
    if picture.plain is not None:
        ground |= difference(picture.lab, picture.plain) < 12
    colored = opened(~ground & ~grow(dark, 1.0), 0.15 * ppm)
    wide |= grow(center, 0.34 * ppm) & grow(colored, 0.8 * ppm)
    # in a small face the lines would become one black patch
    wide &= cv2.blur((wide | dark).astype(np.float32), (round(2.5 * ppm),) * 2) < 0.55
    picture.lab[wide] = colors[nearest[wide]]
    if picture.opaque is not None:
        picture.opaque = picture.opaque | wide
    return depth > 18


def _darkest_alike(colors: np.ndarray) -> np.ndarray:
    """Where a hairline lies between two rows of pixels, it is brighter than elsewhere.  It is still the same line."""
    result = colors.copy()
    waiting = np.ones(len(colors), dtype=bool)
    while waiting.any():
        darkest = colors[waiting][colors[waiting, 0].argmin()]
        alike = waiting & (difference(colors, darkest) < 1.5 * SAME_COLOR)
        result[alike] = darkest
        waiting &= ~alike
    return result


@dataclass
class Edges:
    # Pixels which only have their color because they are between two other colors
    any: np.ndarray
    # Pixels which are different from the ones next to them
    busy: np.ndarray
    # direction across the edge
    x: np.ndarray
    y: np.ndarray
    # for some distances: which pixels are between two colors that far away, and whether they are closer to the second one
    levels: List[Tuple[float, np.ndarray, np.ndarray]]


def _find_edges(picture: Picture) -> Edges:
    lab = picture.lab
    window = np.ones((3, 3), dtype=np.uint8)
    busy = norm(cv2.dilate(lab, window) - cv2.erode(lab, window)) > 5
    smooth = cv2.GaussianBlur(lab, (0, 0), 1.0)
    dx, dy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    strongest = np.argmax(dx ** 2 + dy ** 2, axis=2)[..., None]
    dx, dy = np.take_along_axis(dx, strongest, 2)[..., 0], np.take_along_axis(dy, strongest, 2)[..., 0]
    length = np.maximum(np.hypot(dx, dy), 1e-3)
    edges = Edges(busy, busy, dx / length, dy / length, [])
    for radius in (2.5, 5.0, 8.0, 12.0):
        first, second = (cv2.remap(lab, *_beside(edges, side * radius), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for side in (-1, 1))
        span = second - first
        size = np.maximum(norm(span), 1e-3)
        along = ((lab - first) * span).sum(axis=2) / size ** 2
        off = norm(lab - first - along[..., None] * span) / size
        between = (size > 12) & (along > 0.1) & (along < 0.9) & (off < 0.25)
        if radius < 10:
            edges.any = edges.any | between
        # a black line between gray and pink is no mixture of them
        edges.levels.append((radius, (size > 12) & (along > -0.1) & (along < 1.1) & (off < 0.4), along > 0.5))
    return edges


def _beside(edges: Edges, distance: float) -> Tuple[np.ndarray, np.ndarray]:
    height, width = edges.x.shape
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return x + edges.x * distance, y + edges.y * distance


def _drop_halos(picture: Picture, sure: np.ndarray, colors: np.ndarray, areas: np.ndarray,
                fixed: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """JPEG files have pale shadows around everything, and thin lines are blurry.  Such a color has no solid area and is similar to colors
    which have one, or between two of them."""
    everything = colors if fixed is None else np.vstack([colors, fixed])
    labels = np.where(sure, _closest(picture.lab, everything)[0], NOTHING)
    radius = picture.pixels(max(0.3, picture.shadow_width))
    solid = np.array([opened(labels == index, radius).sum() for index in range(len(everything))]) / picture.pixels_per_mm ** 2
    keep = np.ones(len(colors), dtype=bool)
    if fixed is not None:
        keep = (np.linalg.norm(colors - fixed, axis=1) > picture.noise) | (solid[:-1] > 0.02 * solid.max())
    for index in np.flatnonzero(keep):
        others = (solid > max(3 * solid[index], 1.0)) & (np.arange(len(everything)) != index)
        if solid[index] < 0.3 * areas[index] and others.any():
            distances = difference(everything[others], colors[index])
            # lines are never solid, but they are blurry too
            common = others | (np.append(areas, [0.0] * (len(everything) - len(colors))) > 5 * areas[index])
            keep[index] = distances.min() > 18 and not _is_mixture(colors[index], everything[common], 0.15 if solid[index] else 0.25)
    return (colors[keep], areas[keep]) if keep.any() else (colors, areas)


def _is_mixture(color: np.ndarray, others: np.ndarray, tolerance: float) -> bool:
    """tolerance: how far the color can be off the straight line between two others, as a part of their distance"""
    for number, first in enumerate(others):
        for second in others[number + 1:]:
            span = second - first
            along = float((color - first) @ span) / max(float(span @ span), 1e-6)
            if 0.1 < along < 0.9 and np.linalg.norm(color - first - along * span) < tolerance * np.linalg.norm(span):
                return True
    return False


def _closest(lab: np.ndarray, colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    distances = np.stack([norm(lab - color) for color in colors.astype(np.float32)])
    return distances.argmin(axis=0).astype(np.int16), distances


def groups(colors: np.ndarray, pixels_per_mm2: float, same: float = SAME_COLOR) -> Tuple[np.ndarray, np.ndarray]:
    """The most common color, then the most common one of the remaining ones, and so on.  Areas are in mm²."""
    # lightness is 0...100, a and b are -128...127
    cells = np.round(colors / 2.5).astype(np.int32) + (0, 52, 52)
    index = (cells[:, 0] * 105 + cells[:, 1]) * 105 + cells[:, 2]
    counts = np.bincount(index)
    used = np.flatnonzero(counts)
    counts = counts[used]
    means = np.stack([np.bincount(index, weights=colors[:, channel])[used] / counts for channel in range(3)], axis=1)
    left = counts.astype(float)
    found: List[np.ndarray] = []
    areas: List[float] = []
    while left.sum() > 0 and len(found) < 40:
        # the center of a cloud of similar colors, not the biggest single cell
        best = int(left.argmax())
        near = (np.linalg.norm(means - means[best], axis=1) < 5) & (left > 0)
        center = np.average(means[near], axis=0, weights=left[near])
        members = (difference(means, center) < same) & (left > 0)
        members[best] = True
        area = left[members].sum() / pixels_per_mm2
        if area < 0.4:
            break
        found.append(center)
        areas.append(area)
        left[members] = 0
    if not found:
        found, areas = [colors.mean(axis=0)], [len(colors) / pixels_per_mm2]
    return np.array(found), np.array(areas)


def merge_colors(colors: np.ndarray, areas: np.ndarray, count: int, same: float = SAME_COLOR, lightness: float = 1.0,
                 mix: bool = True) -> np.ndarray:
    """Merge the pair which is missed least until there are few enough.  Small but striking colors survive.

    lightness: how much differences between dark and bright count.  mix: False if the colors which stay must not change.
    """
    colors, areas = np.array(colors, dtype=float), np.array(areas, dtype=float)
    while len(colors) > 1:
        distances = difference(colors[:, None], colors[None], lightness)
        np.fill_diagonal(distances, np.inf)
        weights = np.sqrt(areas)
        costs = distances ** 2 * weights[:, None] * weights[None] / (weights[:, None] + weights[None])
        too_similar = distances < same
        if len(colors) <= max(count, 1) and not too_similar.any():
            break
        if too_similar.any():
            costs = np.where(too_similar, costs, np.inf)
        first, second = np.unravel_index(int(np.argmin(costs)), costs.shape)
        keep, drop = (first, second) if areas[first] >= areas[second] else (second, first)
        if mix and areas[drop] > 0.25 * areas[keep]:
            colors[keep] = np.average(colors[[keep, drop]], axis=0, weights=areas[[keep, drop]])
        areas[keep] += areas[drop]
        rest = np.arange(len(colors)) != drop
        colors, areas = colors[rest], areas[rest]
    return colors[np.argsort(-areas)]


def _assign(picture: Picture, visible: np.ndarray, sure: np.ndarray, colors: np.ndarray, edges: Edges) -> np.ndarray:
    labels, distances = _closest(picture.lab, colors)
    # tiny islands in the middle of a blurry edge don't count
    known = np.zeros(sure.shape, dtype=bool)
    reach = max(3.0, picture.pixels(0.45))
    for index in range(len(colors)):
        area = sure & (labels == index)
        solid = opened(area, 1.5)
        known |= solid | (area & ~grow(solid, reach))
    certain = np.where(known & visible, labels, NOTHING).astype(np.float32)
    unknown = visible & ~known

    # An edge pixel gets the color of the side which it resembles more.  This is exact to a fraction of a pixel.
    for radius, between, is_second in edges.levels:
        first, second = (cv2.remap(certain, *_beside(edges, side * radius), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) for side in (-1, 1))
        # the background is a side too
        outside = [np.where(cv2.remap(visible.astype(np.uint8), *_beside(edges, side * radius), cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_REPLICATE) == 0, True, False) for side in (-1, 1)]
        found = unknown & between & ((first != NOTHING) | outside[0]) & ((second != NOTHING) | outside[1]) & (first != second)
        side = np.where(is_second, second, first)
        found &= side != NOTHING
        labels[found] = side[found]
        unknown &= ~found
    if unknown.any():
        for index in range(len(colors)):
            distances[index][distance_to(certain == index) > reach] += 1e3
        labels[unknown] = distances[:, unknown].argmin(axis=0)
    labels[~visible] = NOTHING
    return labels


def remove_stripes(labels: np.ndarray, colors: np.ndarray, radius: float) -> np.ndarray:
    """Blurry edges look like a thin stripe of a color in between.  They become a part of their neighbours."""
    result = labels.copy()
    for index, color in enumerate(colors):
        mask = result == index
        if not mask.any():
            continue
        thin = mask & ~opened(mask, radius)
        for box, part, area in parts_of(thin, margin=4):
            around = grow(part, 2.5) & ~part & (result[box] != index) & (result[box] != NOTHING)
            shares = np.bincount(result[box][around].astype(int), minlength=len(colors))
            first, second = (int(label) for label in np.argsort(-shares)[:2]) if len(colors) > 1 else (0, 0)
            if shares[first] == 0 or shares[second] < 0.15 * shares[first]:
                continue
            span = colors[second] - colors[first]
            size = max(float(np.linalg.norm(span)), 1e-3)
            along = float((color - colors[first]) @ span) / size ** 2
            off = float(np.linalg.norm(color - colors[first] - along * span)) / size
            if 0.08 < along < 0.92 and off < 0.3:
                piece = result[box]
                result[box] = fill_from_neighbours(piece, part, piece != index)
    return result

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Photos: turn them into a calm poster with a few colors."""

from typing import Tuple

import cv2
import numpy as np

from .color import difference
from .flat import merge_colors, remove_stripes
from .masks import NOTHING, distance_inside, fill_from_neighbours
from .picture import Picture

# Everything smaller than some of these pixels is lost in a poster anyway
PIXELS_PER_MM = 4.0


def find_colors(picture: Picture, visible: np.ndarray, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """The colors (Lab) of the poster and which one every visible pixel has."""
    scale = min(1.0, PIXELS_PER_MM / picture.pixels_per_mm)
    calm = smoothed(picture, visible, scale)
    seen = cv2.resize(visible.astype(np.uint8), (calm.shape[1], calm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    colors = _palette(calm, seen, count)
    height, width = picture.size
    costs = []
    for color in colors:
        cost = difference(calm, color[None, None]).astype(np.float32)
        # Neighbours decide together, so there are no frayed edges and no single pixels
        cost = cv2.GaussianBlur(np.minimum(cost, 40), (0, 0), 0.45 * PIXELS_PER_MM)
        costs.append(cv2.resize(cost, (width, height), interpolation=cv2.INTER_CUBIC))
    labels = np.argmin(costs, axis=0).astype(np.int16)
    labels[~visible] = NOTHING
    labels = remove_stripes(labels, colors, picture.pixels(0.7))
    return _clear_colors(colors, calm, cv2.resize(labels, (calm.shape[1], calm.shape[0]), interpolation=cv2.INTER_NEAREST)), labels


def _clear_colors(colors: np.ndarray, lab: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The average of a white dog is gray.  Light threads get as light as the lighter half of their area, dark ones the other way."""
    result = colors.copy()
    for index, color in enumerate(colors):
        pixels = lab[labels == index]
        if len(pixels) > 20:
            side = np.clip((color[0] - 50) / 30, -1, 1)
            result[index, 0] = np.percentile(pixels[:, 0], 50 + 35 * side)
    return result


def smoothed(picture: Picture, visible: np.ndarray, scale: float) -> np.ndarray:
    """The picture (Lab) without texture, but with all of its edges."""
    size = (round(picture.size[1] * scale), round(picture.size[0] * scale))
    rgb = cv2.resize(picture.rgb, size, interpolation=cv2.INTER_AREA)
    seen = cv2.resize(visible.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    if not seen.all() and seen.any():
        # the color of the background must not leak into the subject
        inner = seen & (distance_inside(seen) > 1.1 * scale * picture.pixels_per_mm)
        index = np.arange(seen.size, dtype=np.int32).reshape(seen.shape)
        rgb = rgb.reshape(-1, 3)[fill_from_neighbours(index, ~(inner if inner.any() else seen))]
    rgb = cv2.pyrMeanShiftFiltering(cv2.medianBlur(rgb, 5), 7, 16, maxLevel=1)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    return brightened(cv2.bilateralFilter(lab, 9, 10, 4), seen)


def brightened(lab: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Thread has no light of its own: use the whole range from dark to bright and clear colors."""
    result = lab.copy()
    lightness = lab[..., 0]
    low, middle, high = np.percentile(lightness[seen] if seen.any() else lightness, (1, 50, 99))
    stretch = min(max(78.0 / max(high - low, 20.0), 1.0), 1.6)
    top = min(max(high, 88.0), 97.0)
    lighter = np.clip(top - (high - lightness) * stretch, 0, 100)
    # dark pictures get more light in the middle
    center = np.clip((top - (high - middle) * stretch) / 100, 0.05, 0.95)
    gamma = float(np.clip(np.log(0.5) / np.log(center), 0.65, 1.0))
    result[..., 0] = 100 * (lighter / 100) ** gamma
    result[..., 1:] *= 1.0 + 0.25 * np.clip(np.hypot(lab[..., 1], lab[..., 2]) / 15, 0, 1)[..., None]
    return result


def _palette(lab: np.ndarray, seen: np.ndarray, count: int) -> np.ndarray:
    """Clusters of the colors, small striking ones count more than big dull ones."""
    pixels = lab[seen].astype(np.float32)
    if len(pixels) < 30:
        return pixels[:1].astype(float)
    # Colors which are found in only a few places would be outvoted by every shade of a big area
    cells = np.round(pixels / (8, 6, 6)).astype(np.int64) + 64
    _cells, index, counts = np.unique((cells[:, 0] * 256 + cells[:, 1]) * 256 + cells[:, 2], return_inverse=True, return_counts=True)
    rare = np.sqrt(np.maximum(counts, 0.002 * len(pixels)))
    share = (rare / counts)[index.ravel()]
    random = np.random.default_rng(1)
    sample = pixels[random.choice(len(pixels), min(len(pixels), 9000), p=share / share.sum())]
    cv2.setRNGSeed(1)
    _error, _index, centers = cv2.kmeans(sample, min(24, len(sample)), np.empty(0, dtype=np.int32),
                                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.3), 2, cv2.KMEANS_PP_CENTERS)
    nearest = np.argmin([np.linalg.norm(pixels - center, axis=1) for center in centers], axis=0)
    areas = np.bincount(nearest, minlength=len(centers)).astype(float)
    means = np.stack([np.bincount(nearest, weights=pixels[:, channel], minlength=len(centers)) for channel in range(3)], axis=1)
    used = areas > 0
    return merge_colors(means[used] / areas[used, None], areas[used], count, same=10.0, lightness=0.7)

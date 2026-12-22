# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Give every pixel one of the few threads.  0 is what is not stitched, 1 is the first color of the palette."""

from typing import Optional

import cv2
import numpy as np

from .colors import distances_to_palette


def color_range(lab: np.ndarray, size: int = 3) -> np.ndarray:
    """How much the color changes around each pixel."""
    kernel = np.ones((size, size), np.uint8)
    channels = [np.ascontiguousarray(lab[..., channel]) for channel in range(3)]
    result = np.zeros(lab.shape[:2], dtype=np.float32)
    for channel in channels:
        result += cv2.dilate(channel, kernel) - cv2.erode(channel, kernel)
    return result


def segment_flat(lab: np.ndarray, flat: np.ndarray, outside: np.ndarray, palette: np.ndarray, background: Optional[np.ndarray],
                 reach: float, softness: float = 0.0) -> np.ndarray:
    """Labels for artwork with flat colors.

    The soft pixels at edges get the more similar one of the colors which really meet there, never a color in between.
    outside: what is certainly not stitched, background: its color, reach: how wide soft edges are (pixels),
    softness: size of the noise at edges (pixels), 0 for clean pictures
    """
    gaps = distances_to_palette(lab, palette)
    best = gaps.argmin(axis=-1).astype(np.uint8)
    first = gaps.min(axis=-1)
    second = np.partition(gaps, 1, axis=-1)[..., 1] if len(palette) > 1 else first + 100
    certain = flat & ~outside & (first < np.maximum(14, second * 0.6))
    if softness:
        # compressed pictures have exact edges in their brightness, but not in their colors
        weights = np.array([1, 0.4, 0.4], dtype=np.float32)
        gaps = np.stack([np.linalg.norm((lab - color.astype(np.float32)) * weights, axis=-1) for color in palette], axis=-1)

    costs = []
    for index in range(-1, len(palette)):
        seeds = outside if index < 0 else certain & (best == index)
        if not seeds.any():
            costs.append(np.full(flat.shape, 1e6, dtype=np.float32))
            continue
        steps = cv2.distanceTransform((~seeds).astype(np.uint8), cv2.DIST_L2, 5)
        if index >= 0:
            difference = gaps[..., index]
        elif background is None:
            difference = np.full(flat.shape, 8.0, dtype=np.float32)
        elif softness:
            difference = np.linalg.norm((lab - background.astype(np.float32)) * weights, axis=-1)
        else:
            difference = distances_to_palette(lab, background[None])[..., 0]
        # a color which is not close can only be right if nothing else is near
        cost = np.where(seeds, -1, difference + (0.25 if softness else 0.6) * steps + np.where(steps > reach, 60 + 4 * steps, 0)).astype(np.float32)
        costs.append(cv2.GaussianBlur(cost, (0, 0), softness) if softness else cost)
    return np.argmin(np.stack(costs), axis=0).astype(np.uint8)

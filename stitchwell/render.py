# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Draw stitches as they look on the fabric: for thumbnails, the printed color sheet and for checking results."""

from typing import Any, Dict, Optional, Sequence

import cv2
import numpy as np

THREAD_WIDTH_MM = 0.4
SUPERSAMPLING = 3
# where the light comes from
LIGHT = np.array([-0.6, -0.8])
# the cosine of the angle between two threads which lie beside each other
PARALLEL = 0.95
# With this much light a row which nothing hides is hardly lighter or darker than the area, in small and in large pictures
LIGHT_OF_LAST_ROW = 0.55
# how exact threads are compared with their neighbors: pixels for the width of a thread, and for a very large design
NEIGHBOR_PIXELS, MAX_NEIGHBOR_PIXELS = 8, 4000


def _bgr(color: str) -> np.ndarray:
    return np.array([int(color[5:7], 16), int(color[3:5], 16), int(color[1:3], 16)], dtype=float)


def render_stitches(blocks: Sequence[Dict[str, Any]], bounds: Sequence[float], pixels_per_mm: float = 8.0,
                    fabric_color: str = "#e6e2d9", margin_mm: float = 3.0, last_stitch: Optional[int] = None) -> np.ndarray:
    """An image (BGR) of the blocks of a preview.  bounds: left, top, right, bottom in mm."""
    scale = pixels_per_mm * SUPERSAMPLING
    left, top, right, bottom = bounds[0] - margin_mm, bounds[1] - margin_mm, bounds[2] + margin_mm, bounds[3] + margin_mm
    size = (max(1, round((bottom - top) * pixels_per_mm)) * SUPERSAMPLING, max(1, round((right - left) * pixels_per_mm)) * SUPERSAMPLING)
    image = np.empty((*size, 3), dtype=np.uint8)
    image[:] = _bgr(fabric_color)
    _weave(image, scale)

    for block in blocks:
        runs = [(np.array(run["points"], dtype=float).reshape(-1, 2) - (left, top)) * scale for run in block["runs"]]
        starts, ends = (np.concatenate([run[part] for run in runs]) for part in (slice(None, -1), slice(1, None)))
        if last_stitch is not None:
            starts, ends = starts[:last_stitch], ends[:last_stitch]
            last_stitch -= len(starts)
        _draw_threads(image, starts, ends, _bgr(block["color"]), THREAD_WIDTH_MM * scale)
    return cv2.resize(image, (size[1] // SUPERSAMPLING, size[0] // SUPERSAMPLING), interpolation=cv2.INTER_AREA)


def _draw_threads(image: np.ndarray, starts: np.ndarray, ends: np.ndarray, color: np.ndarray, width: float) -> None:
    steps = ends - starts
    across = np.stack([-steps[:, 1], steps[:, 0]], axis=1) / np.maximum(np.hypot(*steps.T), 1e-6)[:, None]
    # threads shine if they are across the light
    shine = np.abs(across @ LIGHT)
    shadows, lights = _shades(color, 0.62 + 0.13 * shine), _shades(color, 0.86 + 0.22 * shine)
    # Each row of an area hides half of the one before.  Where two parts of an area meet nothing hides the last one: with all of its
    # light it would look like a scratch, although the rows are as close together as everywhere.
    last = _lies_on_both_neighbors(starts / width, ends / width, across)
    lights[last] = shadows[last] + LIGHT_OF_LAST_ROW * (lights[last] - shadows[last])
    shadow_width = max(1, round(width))
    light_width = max(1, round(0.4 * shadow_width))
    starts, ends = np.round(starts * 16).astype(int), np.round(ends * 16).astype(int)
    for start, end, shadow, light in zip(starts.tolist(), ends.tolist(), shadows.tolist(), lights.tolist()):
        cv2.line(image, start, end, shadow, shadow_width, cv2.LINE_AA, 4)
        cv2.line(image, start, end, light, light_width, cv2.LINE_AA, 4)


def _lies_on_both_neighbors(starts: np.ndarray, ends: np.ndarray, across: np.ndarray) -> np.ndarray:
    """Whether the stitches beside a stitch are older, on both sides.  The unit is the width of a thread."""
    if not len(starts):
        return np.zeros(0, dtype=bool)
    low = np.minimum(starts, ends).min(axis=0)
    width, height = np.maximum(starts, ends).max(axis=0) - low
    scale = min(NEIGHBOR_PIXELS, MAX_NEIGHBOR_PIXELS / max(width, height, 1))
    starts, ends = (starts - low) * scale, (ends - low) * scale
    size = (int(height * scale) + 2, int(width * scale) + 2)
    # The number of the stitch in the middle of each thread.  Lines of this type have no gaps for somebody who comes across.
    owners = np.full(size, -1, dtype=np.int32)
    for number, (start, end) in enumerate(zip(np.round(starts).astype(int).tolist(), np.round(ends).astype(int).tolist())):
        cv2.line(owners, start, end, number, 1, cv2.LINE_4)
    numbers = np.arange(len(starts))
    votes = np.zeros(len(starts), dtype=int)
    for part in (0.25, 0.5, 0.75):
        middle = starts + (ends - starts) * part
        neighbors = np.full((2, len(starts)), -1)
        # from far to near, because the closest one counts
        for distance in np.arange(round(0.8 * scale), 1, -1):
            for neighbor, side in zip(neighbors, (-distance, distance)):
                x, y = np.round(middle + side * across).astype(int).T
                inside = (x >= 0) & (y >= 0) & (x < size[1]) & (y < size[0])
                other = np.where(inside, owners[np.where(inside, y, 0), np.where(inside, x, 0)], -1)
                beside = (other >= 0) & (other != numbers) & (np.abs(np.sum(across * across[other], axis=1)) > PARALLEL)
                neighbor[beside] = other[beside]
        votes += ((neighbors >= 0) & (neighbors < numbers)).all(axis=0)
    return votes >= 2


def _shades(color: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """The color of each stitch.  factors: 1 for the color itself, less in the shadow, more in the light"""
    # Shadows on light threads are weak, otherwise white looks gray
    depth = 1 - 0.6 * (float(color.mean()) / 255) ** 2
    factors = factors[:, None]
    shaded = np.where(factors <= 1, color * (1 - (1 - factors) * depth), color + (255 - color) * (factors - 1) * 1.6)
    # black thread is never completely black
    return np.clip(shaded + 14 * factors, 0, 255)


def _weave(image: np.ndarray, scale: float) -> None:
    height, width = image.shape[:2]
    period = 0.5 * scale
    y, x = np.arange(height)[:, None], np.arange(width)[None, :]
    pattern = np.sin(2 * np.pi * x / period) * np.sin(2 * np.pi * y / period)
    image[:] = np.clip(image + (pattern * 4)[..., None], 0, 255).astype(np.uint8)

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Draw stitches as they look on the fabric: for thumbnails, the printed color sheet and for checking results."""

from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

THREAD_WIDTH_MM = 0.4
SUPERSAMPLING = 3
# where the light comes from
LIGHT = np.array([-0.6, -0.8])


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

    width = max(1, round(THREAD_WIDTH_MM * scale))
    highlight = max(1, round(width * 0.4))
    count = 0
    for block in blocks:
        base = _bgr(block["color"])
        for run in block["runs"]:
            points = (np.array(run["points"], dtype=float).reshape(-1, 2) - (left, top)) * scale
            steps = np.diff(points, axis=0)
            lengths = np.hypot(steps[:, 0], steps[:, 1])
            # threads shine if they are across the light
            shine = np.abs(steps @ np.array([-LIGHT[1], LIGHT[0]])) / np.maximum(lengths, 1e-6)
            fixed = np.round(points * 16).astype(int)
            for start, end, light in zip(fixed[:-1], fixed[1:], shine):
                count += 1
                if last_stitch is not None and count > last_stitch:
                    break
                p, q = (int(start[0]), int(start[1])), (int(end[0]), int(end[1]))
                cv2.line(image, p, q, _shade(base, 0.62 + 0.13 * light), width, cv2.LINE_AA, 4)
                cv2.line(image, p, q, _shade(base, 0.86 + 0.22 * light), highlight, cv2.LINE_AA, 4)
    return cv2.resize(image, (size[1] // SUPERSAMPLING, size[0] // SUPERSAMPLING), interpolation=cv2.INTER_AREA)


def _shade(color: np.ndarray, factor: float) -> Tuple[float, ...]:
    # Shadows on light threads are weak, otherwise white looks gray
    depth = 1 - 0.6 * (float(color.mean()) / 255) ** 2
    shaded = color * (1 - (1 - factor) * depth) if factor <= 1 else color + (255 - color) * (factor - 1) * 1.6
    # black thread is never completely black
    return tuple(float(value) for value in np.clip(shaded + 14 * factor, 0, 255))


def _weave(image: np.ndarray, scale: float) -> None:
    height, width = image.shape[:2]
    period = 0.5 * scale
    y, x = np.arange(height)[:, None], np.arange(width)[None, :]
    pattern = np.sin(2 * np.pi * x / period) * np.sin(2 * np.pi * y / period)
    image[:] = np.clip(image + (pattern * 4)[..., None], 0, 255).astype(np.uint8)

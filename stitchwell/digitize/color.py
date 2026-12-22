# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Colors as people see them."""

from typing import Any, Sequence, Tuple, Union

import cv2
import numpy as np

TURN = 2 * np.pi


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """RGB (0...255) to CIE Lab, for pictures and for lists of colors."""
    colors = np.asarray(rgb, dtype=np.float32) / 255
    return cv2.cvtColor(colors.reshape(-1, 1, 3) if colors.ndim == 2 else colors, cv2.COLOR_RGB2Lab).reshape(colors.shape)


def to_rgb(lab: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    rgb = cv2.cvtColor(np.asarray(lab, dtype=np.float32).reshape(1, 1, 3), cv2.COLOR_Lab2RGB).reshape(3)
    return np.clip(np.round(rgb * 255), 0, 255).astype(int)


def to_hex(lab: Union[Sequence[float], np.ndarray]) -> str:
    return "#%02x%02x%02x" % tuple(to_rgb(lab))


def difference(first: np.ndarray, second: np.ndarray, lightness: float = 1.0) -> np.ndarray:
    """CIEDE2000.  About 2 can just be seen, 10 are clearly different colors of the same kind.

    lightness: how much differences between dark and bright count.
    """
    # half of the digits are enough for a whole picture, and it is ready in a third of the time
    kind: Any = np.float32 if max(np.size(first), np.size(second)) > 3000 else np.float64
    l1, a1, b1 = _without_faint_tints(np.asarray(first, dtype=kind))
    l2, a2, b2 = _without_faint_tints(np.asarray(second, dtype=kind))
    g = 1.5 - 0.5 * _strong_colors((np.sqrt(a1 * a1 + b1 * b1) + np.sqrt(a2 * a2 + b2 * b2)) / 2)
    a1, a2 = a1 * g, a2 * g
    c1, c2 = np.sqrt(a1 * a1 + b1 * b1), np.sqrt(a2 * a2 + b2 * b2)
    h1, h2 = np.arctan2(b1, a1) % TURN, np.arctan2(b2, a2) % TURN
    gray = c1 * c2 < 1e-9
    turn = np.where(gray, 0, (h2 - h1 + np.pi) % TURN - np.pi).astype(kind)
    hue_step = 2 * np.sqrt(c1 * c2) * np.sin(turn / 2)
    middle_hue = np.where(gray, h1 + h2, (h1 + turn / 2) % TURN).astype(kind)
    middle_l, middle_c = (l1 + l2) / 2, (c1 + c2) / 2
    t = (1 - 0.17 * np.cos(middle_hue - np.pi / 6) + 0.24 * np.cos(2 * middle_hue)
         + 0.32 * np.cos(3 * middle_hue + np.pi / 30) - 0.20 * np.cos(4 * middle_hue - 0.35 * np.pi))
    off_middle = (middle_l - 50) * (middle_l - 50)
    s_l = 1 + 0.015 * off_middle / np.sqrt(20 + off_middle)
    s_c = 1 + 0.045 * middle_c
    s_h = 1 + 0.015 * middle_c * t
    blue = (np.degrees(middle_hue) - 275) / 25
    r_t = -2 * _strong_colors(middle_c) * np.sin(np.pi / 3 * np.exp(-blue * blue))
    d_l, d_c, d_h = lightness * (l2 - l1) / s_l, (c2 - c1) / s_c, hue_step / s_h
    return np.asarray(np.sqrt(np.maximum(d_l * d_l + d_c * d_c + d_h * d_h + r_t * d_c * d_h, 0)))


def norm(vectors: np.ndarray) -> np.ndarray:
    """np.linalg.norm along the last axis, but much faster for pictures"""
    return np.asarray(np.sqrt(np.einsum("...i,...i->...", vectors, vectors)))


def _strong_colors(chroma: np.ndarray) -> np.ndarray:
    """0...1"""
    square = chroma * chroma
    power = square * square * square * chroma
    return np.asarray(np.sqrt(power / (power + 25.0 ** 7)))


def _without_faint_tints(lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A trace of color can't be seen in nearly black or white thread.  Returns the three channels."""
    light = lab[..., 0]
    clear = np.clip(np.minimum(light / 18, (100 - light) / 3), 0.2, 1)
    return light, lab[..., 1] * clear, lab[..., 2] * clear

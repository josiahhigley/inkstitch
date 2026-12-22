# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Colors as people see them."""

from typing import Sequence, Union

import cv2
import numpy as np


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
    first, second = np.broadcast_arrays(np.asarray(first, dtype=float), np.asarray(second, dtype=float))
    first, second = _without_faint_tints(first), _without_faint_tints(second)
    l1, a1, b1 = first[..., 0], first[..., 1], first[..., 2]
    l2, a2, b2 = second[..., 0], second[..., 1], second[..., 2]
    chroma = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(chroma ** 7 / (chroma ** 7 + 25.0 ** 7)))
    a1, a2 = a1 * (1 + g), a2 * (1 + g)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    gray = c1 * c2 < 1e-9
    turn = (h2 - h1 + 180) % 360 - 180
    turn = np.where(gray, 0, turn)
    hue_step = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(turn / 2))
    middle_hue = np.where(gray, h1 + h2, (h1 + turn / 2) % 360)
    middle_l, middle_c = (l1 + l2) / 2, (c1 + c2) / 2
    t = (1 - 0.17 * np.cos(np.radians(middle_hue - 30)) + 0.24 * np.cos(np.radians(2 * middle_hue))
         + 0.32 * np.cos(np.radians(3 * middle_hue + 6)) - 0.20 * np.cos(np.radians(4 * middle_hue - 63)))
    s_l = 1 + 0.015 * (middle_l - 50) ** 2 / np.sqrt(20 + (middle_l - 50) ** 2)
    s_c = 1 + 0.045 * middle_c
    s_h = 1 + 0.015 * middle_c * t
    r_t = (-2 * np.sqrt(middle_c ** 7 / (middle_c ** 7 + 25.0 ** 7))
           * np.sin(np.radians(60 * np.exp(-((middle_hue - 275) / 25) ** 2))))
    d_l, d_c, d_h = lightness * (l2 - l1) / s_l, (c2 - c1) / s_c, hue_step / s_h
    return np.sqrt(np.maximum(d_l ** 2 + d_c ** 2 + d_h ** 2 + r_t * d_c * d_h, 0))


def _without_faint_tints(lab: np.ndarray) -> np.ndarray:
    """A trace of color can't be seen in nearly black or white thread."""
    result = lab.copy()
    result[..., 1:] *= np.clip(np.minimum(lab[..., :1] / 18, (100 - lab[..., :1]) / 3), 0.2, 1)
    return result

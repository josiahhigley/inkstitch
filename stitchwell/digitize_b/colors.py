# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Colors as people see them, and the choice of the threads for a picture."""

from typing import List, Tuple

import cv2
import numpy as np

# Two threads which are closer together than this (CIEDE2000) look like a mistake
SAME_THREAD = 9.0


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """L 0...100, a and b about -100...100, for an image with 8 bits per channel."""
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def to_rgb(lab: np.ndarray) -> np.ndarray:
    """One color, 0...255"""
    return np.clip(cv2.cvtColor(np.asarray(lab, dtype=np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0], 0, 1) * 255


def lab_to_hex(lab: np.ndarray) -> str:
    return "#%02x%02x%02x" % tuple(int(round(float(channel))) for channel in to_rgb(lab))


def hex_to_lab(color: str) -> np.ndarray:
    rgb = np.array([[[int(color[index:index + 2], 16) for index in (1, 3, 5)]]], dtype=np.uint8)
    return to_lab(rgb)[0, 0]


def difference(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 for arrays of colors."""
    l1, a1, b1 = (np.asarray(lab1, dtype=np.float64)[..., channel] for channel in range(3))
    l2, a2, b2 = (np.asarray(lab2, dtype=np.float64)[..., channel] for channel in range(3))
    chroma = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(chroma ** 7 / (chroma ** 7 + 25.0 ** 7)))
    a1, a2 = a1 * (1 + g), a2 * (1 + g)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    delta_h = (h2 - h1 + 180) % 360 - 180
    delta_h = np.where(c1 * c2 == 0, 0, delta_h)
    delta_hue = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(delta_h / 2))
    l_mean, c_mean = (l1 + l2) / 2, (c1 + c2) / 2
    h_mean = np.where(c1 * c2 == 0, h1 + h2, (h1 + delta_h / 2) % 360)
    t = (1 - 0.17 * np.cos(np.radians(h_mean - 30)) + 0.24 * np.cos(np.radians(2 * h_mean))
         + 0.32 * np.cos(np.radians(3 * h_mean + 6)) - 0.20 * np.cos(np.radians(4 * h_mean - 63)))
    s_l = 1 + 0.015 * (l_mean - 50) ** 2 / np.sqrt(20 + (l_mean - 50) ** 2)
    s_c = 1 + 0.045 * c_mean
    s_h = 1 + 0.015 * c_mean * t
    rotation = (-np.sin(np.radians(60 * np.exp(-((h_mean - 275) / 25) ** 2)))
                * 2 * np.sqrt(c_mean ** 7 / (c_mean ** 7 + 25.0 ** 7)))
    dl, dc, dh = (l2 - l1) / s_l, (c2 - c1) / s_c, delta_hue / s_h
    return np.sqrt(np.maximum(dl ** 2 + dc ** 2 + dh ** 2 + rotation * dc * dh, 0))


def color_bins(lab: np.ndarray, weights: np.ndarray, size: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    """Mean colors and total weights of small cells of the color space."""
    cells = np.floor(lab / size).astype(np.int64)
    keys = (cells[:, 0] + 64) * 65536 + (cells[:, 1] + 128) * 256 + cells[:, 2] + 128
    _keys, index = np.unique(keys, return_inverse=True)
    totals = np.bincount(index, weights=weights)
    means = np.stack([np.bincount(index, weights=weights * lab[:, channel]) / np.maximum(totals, 1e-9) for channel in range(3)], axis=1)
    return means, totals


def choose_threads(lab: np.ndarray, weights: np.ndarray, count: int, same: float = SAME_THREAD, accent: float = 0.25) -> np.ndarray:
    """At most count colors, no two of them nearly the same.

    Colors are merged step by step.  Small areas are cheap to give up, but only with the fourth root of their size, so a red
    bow survives while a gradient ends up in one thread.
    """
    means, totals = color_bins(lab, weights)
    if len(means) > 400:
        keep = np.argsort(-totals)[:400]
        means, totals = means[keep], totals[keep]
    share = totals / totals.sum()
    # the color which is shown is the one in the middle of the cluster, not blends at its edge
    colors: List[np.ndarray] = list(means)
    distances = difference(means[:, None], means[None, :])
    np.fill_diagonal(distances, np.inf)
    alive = np.ones(len(means), dtype=bool)
    peaks = share.copy()
    while alive.sum() > 1:
        joint = share[:, None] * share[None, :] / (share[:, None] + share[None, :])
        cost = np.where(alive[:, None] & alive[None, :], distances * joint ** accent, np.inf)
        closest = np.where(alive[:, None] & alive[None, :], distances, np.inf)
        if alive.sum() <= count and closest.min() >= same:
            break
        # above the limit give up what is noticed least, below it only merge what looks the same
        i, j = np.unravel_index(np.argmin(cost if alive.sum() > count else closest), cost.shape)
        if share[j] > share[i]:
            i, j = j, i
        weight = share[i] + share[j]
        pull = share[j] / weight
        if distances[i, j] > 14:
            # a different color which has to go should not make the one which stays muddy
            pull *= 0.3
        colors[i] = colors[i] * (1 - pull) + colors[j] * pull
        share[i], peaks[i] = weight, max(peaks[i], peaks[j])
        alive[j] = False
        distances[i, :] = distances[:, i] = difference(np.array(colors), colors[i][None, :])
        distances[i, i] = np.inf
    chosen = np.flatnonzero(alive)
    return np.array([colors[index] for index in chosen[np.argsort(-share[chosen])]], dtype=np.float32).reshape(-1, 3)


def nearest(lab: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """The index of the closest color for each pixel."""
    flat = lab.reshape(-1, 3)
    # exact for each color which appears, which are far fewer than pixels
    cells = np.round(flat).astype(np.int32)
    keys = (cells[:, 0] + 8) * 1048576 + (cells[:, 1] + 200) * 1024 + cells[:, 2] + 200
    _keys, first, index = np.unique(keys, return_index=True, return_inverse=True)
    best = np.argmin(difference(flat[first][:, None], palette[None]), axis=1)
    return best[index.ravel()].reshape(lab.shape[:-1])

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Colors as people see them: distances, and the few threads which describe a picture best."""

from typing import List, Optional, Tuple

import cv2
import numpy as np

# Threads which are closer than this (CIEDE2000) look the same on fabric
SAME_COLOR = 7.5


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """Lab colors (L 0 to 100) of an array of RGB colors (0 to 255) with any shape (..., 3)."""
    pixels = np.asarray(rgb, dtype=np.float32).reshape(-1, 1, 3) / 255
    lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2Lab)
    return np.asarray(lab, dtype=np.float32).reshape(np.shape(rgb))


def to_hex(lab: np.ndarray) -> str:
    rgb = cv2.cvtColor(np.asarray(lab, dtype=np.float32).reshape(1, 1, 3), cv2.COLOR_Lab2RGB).ravel()
    return "#%02x%02x%02x" % tuple(int(round(float(channel) * 255)) for channel in np.clip(rgb, 0, 1))


def distance(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 color difference of two arrays (..., 3), with broadcasting."""
    lab1, lab2 = np.asarray(lab1, dtype=np.float64), np.asarray(lab2, dtype=np.float64)
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    mean_c7 = ((np.hypot(a1, b1) + np.hypot(a2, b2)) / 2) ** 7
    g = 1.5 - 0.5 * np.sqrt(mean_c7 / (mean_c7 + 25.0 ** 7))
    c1, c2 = np.hypot(a1 * g, b1), np.hypot(a2 * g, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1 * g)) % 360, np.degrees(np.arctan2(b2, a2 * g)) % 360
    gray = c1 * c2 == 0
    dh = np.where(gray, 0, (h2 - h1 + 180) % 360 - 180)
    mean_h = np.where(gray, h1 + h2, (h1 + dh / 2) % 360)
    dh_chroma = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh / 2))
    mean_l, mean_c = (l1 + l2) / 2, (c1 + c2) / 2
    t = (1 - 0.17 * np.cos(np.radians(mean_h - 30)) + 0.24 * np.cos(np.radians(2 * mean_h))
         + 0.32 * np.cos(np.radians(3 * mean_h + 6)) - 0.20 * np.cos(np.radians(4 * mean_h - 63)))
    s_l = 1 + 0.015 * (mean_l - 50) ** 2 / np.sqrt(20 + (mean_l - 50) ** 2)
    s_c, s_h = 1 + 0.045 * mean_c, 1 + 0.015 * mean_c * t
    rotation = (-2 * np.sqrt(mean_c ** 7 / (mean_c ** 7 + 25.0 ** 7))
                * np.sin(np.radians(60 * np.exp(-((mean_h - 275) / 25) ** 2))))
    dc = (c2 - c1) / s_c
    dh_scaled = dh_chroma / s_h
    return np.sqrt(np.maximum(((l2 - l1) / s_l) ** 2 + dc ** 2 + dh_scaled ** 2 + rotation * dc * dh_scaled, 0))


def distances_to_palette(lab: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Distances of all pixels (height, width, 3) to all colors: (height, width, colors).  Similar pixels are only calculated once."""
    codes = np.round((lab - (0, -128, -128)) / 2).astype(np.int64)
    keys = (codes[..., 0] << 16) | (codes[..., 1] << 8) | codes[..., 2]
    used = np.zeros(1 << 22, dtype=bool)
    used[keys.ravel()] = True
    found = np.flatnonzero(used)
    table = np.zeros(1 << 22, dtype=np.int32)
    table[found] = np.arange(len(found))
    centers = np.stack([found >> 16, (found >> 8) & 255, found & 255], axis=-1) * 2.0 + (0, -128, -128)
    return distance(centers[:, None], palette[None]).astype(np.float32)[table[keys]]


def _histogram(lab: np.ndarray, weights: np.ndarray, size: float) -> Tuple[np.ndarray, np.ndarray]:
    """The colors which are used, with the mean color and total weight for each small cube of the color space."""
    cells = np.round((lab - (0, -128, -128)) / size).astype(np.int64)
    keys = cells[:, 0] * 1_000_000 + cells[:, 1] * 1000 + cells[:, 2]
    _keys, index = np.unique(keys, return_inverse=True)
    index = index.ravel()
    total = np.bincount(index, weights=weights)
    colors = np.stack([np.bincount(index, weights=weights * lab[:, channel]) / total for channel in range(3)], axis=-1)
    return colors, total


def find_palette(lab: np.ndarray, weights: np.ndarray, count: int, fixed: Optional[np.ndarray] = None,
                 same_color: float = SAME_COLOR, rare_color: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """At most `count` colors for pixels (n, 3), and their share of the total weight.

    Colors are merged until there are few enough.  Merging two colors costs more if they look different, and only a bit more if
    they are used a lot: so a tiny red bow survives while the shades of a large area become one thread.
    fixed: colors which are used anyway and don't count.  Similar colors are not needed any more.
    same_color: what is more similar is always merged, rare_color: the same for colors which are hardly used
    """
    colors, total = _histogram(lab, weights, 5.0)
    keep = total > total.sum() * 2e-5
    colors, total = colors[keep], total[keep] / total.sum()
    if len(colors) > 700:
        order = np.argsort(-total)[:700]
        colors, total = colors[order], total[order]
    if not len(colors):
        return np.empty((0, 3)), np.empty(0)

    far = np.inf
    gaps = distance(colors[:, None], colors[None])
    np.fill_diagonal(gaps, far)
    alive = np.ones(len(colors), dtype=bool)

    def costs(index: int) -> np.ndarray:
        smaller = np.minimum(total[index], total)
        return gaps[index] ** 2 * smaller ** 0.45

    cost = np.stack([costs(index) for index in range(len(colors))])
    while alive.sum() > 1:
        first, second = np.unravel_index(np.argmin(cost), cost.shape)
        if alive.sum() <= count:
            # there are few enough, only remove what looks the same
            smaller = np.minimum(total[:, None], total[None])
            limit = np.where(smaller < 0.01, max(same_color, rare_color), same_color)
            first, second = np.unravel_index(np.argmin(gaps / limit), gaps.shape)
            if gaps[first, second] >= limit[first, second]:
                break
        weight = total[first] + total[second]
        colors[first] = (colors[first] * total[first] + colors[second] * total[second]) / weight
        total[first] = weight
        alive[second] = False
        for matrix in (gaps, cost):
            matrix[second] = far
            matrix[:, second] = far
        gaps[first] = np.where(alive, distance(colors[first], colors), far)
        gaps[first, first] = far
        gaps[:, first] = gaps[first]
        cost[first] = np.where(alive, costs(int(first)), far)
        cost[first, first] = far
        cost[:, first] = cost[first]

    colors, total = colors[alive], total[alive]
    if fixed is not None and len(fixed) and len(colors):
        needed = distance(colors[:, None], fixed[None]).min(axis=1) >= same_color
        colors, total = colors[needed], total[needed]
    order = np.argsort(-total)
    return colors[order], total[order]


def typical_color(lab: np.ndarray, near: np.ndarray, radius: float = 12.0) -> np.ndarray:
    """The most typical color close to `near`: mixed colors at edges don't change it."""
    result = np.asarray(near, dtype=np.float64)
    for _step in range(3):
        close = np.linalg.norm(lab - result, axis=-1) < radius
        if close.sum() < 5:
            break
        result = np.median(lab[close], axis=0)
        radius = max(radius * 0.7, 4.0)
    return result


def names_of(palette: np.ndarray) -> List[str]:
    """Hex colors, never the same one twice."""
    names: List[str] = []
    for lab in palette:
        name = to_hex(lab)
        while name in names:
            value = int(name[1:], 16)
            name = f"#{value - 1 if value else 1:06x}"
        names.append(name)
    return names

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Photos: find the subject, and turn it into a poster with a few smooth areas of color."""

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .. import native
from .colors import distance, distances_to_palette, find_palette, to_lab
from .loading import crop_box
from .regions import HOLE, components, fill_holes

# The photo is analyzed at this size
SMALL = 360


def find_subject(path: str, rgb: np.ndarray, crop: Optional[List[float]]) -> Optional[np.ndarray]:
    """Where the subject of a photo is.  None: there is no clear subject."""
    mask = native.subject_mask(path)
    if mask is not None:
        box = crop_box((mask.shape[1], mask.shape[0]), crop)
        if box:
            mask = mask[box[1]:box[3], box[0]:box[2]]
        found = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR) > 127
        if 0.02 < found.mean() < 0.97:
            return found
        return None
    return _cut_out(rgb)


def _cut_out(rgb: np.ndarray) -> Optional[np.ndarray]:
    """The subject is in the middle and has other colors than the left, right and upper edge."""
    factor = SMALL / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    small = cv2.bilateralFilter(small, 7, 30, 5)
    height, width = small.shape[:2]
    lab = to_lab(small)
    side = max(3, round(width * 0.05))
    top = max(3, round(height * 0.05))
    edge = np.zeros((height, width), dtype=bool)
    edge[:top] = edge[:, :side] = edge[:, -side:] = True
    edge[-top:, :width // 6] = edge[-top:, -width // 6:] = True

    # colors which are used more in the middle than at the edge
    rows, columns = np.mgrid[0:height, 0:width]
    across, down = np.abs(columns / width - 0.5), rows / height - 0.55
    middle = np.exp(-((across / 0.24) ** 2 + (down / 0.30) ** 2))
    palette, _share = find_palette(lab.reshape(-1, 3), np.ones(height * width), 24)
    nearest = distances_to_palette(lab, palette).argmin(axis=-1)
    in_middle = np.bincount(nearest.ravel(), weights=middle.ravel(), minlength=len(palette)) / middle.sum()
    at_edge = np.bincount(nearest[edge], minlength=len(palette)) / edge.sum()
    likely = cv2.GaussianBlur((in_middle / (in_middle + at_edge + 1e-6))[nearest].astype(np.float32), (0, 0), 2)

    mask = np.full((height, width), cv2.GC_PR_BGD, dtype=np.uint8)
    large = (across / 0.33) ** 2 + (down / 0.47) ** 2 < 1
    mask[(large & (likely > 0.25)) | (likely > 0.8)] = cv2.GC_PR_FGD
    mask[(across / 0.10) ** 2 + (down / 0.22) ** 2 < 1] = cv2.GC_FGD
    mask[edge & (likely < 0.8)] = cv2.GC_BGD
    if not (mask == cv2.GC_BGD).any():
        return None
    cv2.setRNGSeed(1)
    background, foreground = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(small[..., ::-1].copy(), mask, None, background, foreground, 6, cv2.GC_INIT_WITH_MASK)
    found = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    found = cv2.morphologyEx(found.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    count, parts, stats = components(found, 4)
    if count < 2:
        return None
    # the main thing, and what is nearly as important
    weights = np.bincount(parts.ravel(), weights=(middle + 0.15).ravel(), minlength=count)
    weights[0] = 0
    found = (weights > 0.35 * weights.max())[parts]
    # eyes and mouths have other colors, but they are surrounded
    closing = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    padded = np.pad(found, 20, mode="edge").astype(np.uint8)
    found = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, closing)[20:-20, 20:-20] > 0
    count, holes, stats = components(~found, 4)
    found |= (stats[:, cv2.CC_STAT_AREA] < 0.02 * found.size)[holes]
    # A clear subject is not everything, and there is hardly anything of it at the edge
    share = float(found.mean())
    if not 0.06 < share < 0.8 or float(found[:top].mean()) > 0.35 or float(found[:, [0, -1]].mean()) > 0.45:
        return None
    big = cv2.resize(found.astype(np.float32), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(big, (0, 0), 2 / factor) > 0.5


def flattened(rgb: np.ndarray) -> np.ndarray:
    """The photo without fur, grass and noise, but with its edges (Lab)."""
    factor = SMALL / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    small = cv2.pyrMeanShiftFiltering(small, 7, 16, maxLevel=1)
    lab = to_lab(cv2.bilateralFilter(small, 7, 24, 4))
    return cv2.resize(lab, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)


def poster(lab: np.ndarray, subject: np.ndarray, scale: float, count: int, smoothing: float) -> Tuple[np.ndarray, np.ndarray]:
    """Labels and palette with few and smooth areas."""
    pixels = lab[subject]
    pixels = pixels[::max(1, len(pixels) // 60000)]
    # shades of the same color are less important than different colors
    palette, _share = find_palette(pixels, np.ones(len(pixels)), count, same_color=11.0, rare_color=16.0)
    gaps = distances_to_palette(lab, palette)
    weight = subject.astype(np.float32)
    sigma = smoothing * scale
    near = cv2.GaussianBlur(weight, (0, 0), sigma) + 1e-3
    costs = np.stack([cv2.GaussianBlur(gaps[..., index] * weight, (0, 0), sigma) / near for index in range(len(palette))])
    labels = np.where(subject, costs.argmin(axis=0) + 1, 0).astype(np.uint8)
    # better colors for the areas as they are now
    for label in range(1, len(palette) + 1):
        area = labels == label
        if area.sum() > 50:
            middle = np.median(lab[area], axis=0)
            if distance(np.delete(palette, label - 1, axis=0), middle).min(initial=99.0) > 9:
                palette[label - 1] = middle
    return labels, palette


def without_narrow_parts(labels: np.ndarray, count: int, width: float) -> np.ndarray:
    """Everything narrower than width (pixels) goes to its neighbors."""
    size = max(3, int(round(width)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    result = np.full_like(labels, HOLE)
    for label in range(count + 1):
        mask = cv2.copyMakeBorder((labels == label).astype(np.uint8), size, size, size, size, cv2.BORDER_REPLICATE)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)[size:-size, size:-size] > 0
        result[opened] = label
    filled = fill_holes(result)
    return np.where(labels == 0, 0, np.where(filled == 0, labels, filled)).astype(np.uint8)


def has_skin(lab: np.ndarray, subject: np.ndarray) -> bool:
    """Is a good part of the subject skin (or fur with the color of skin)?"""
    lightness, red, yellow = lab[subject].T
    skin = (lightness > 35) & (lightness < 90) & (red > 6) & (red < 30) & (yellow > 8) & (yellow < 36)
    return float(skin.mean()) > 0.10

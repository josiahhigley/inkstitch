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
    mask[(large & (likely > 0.34)) | (likely > 0.8)] = cv2.GC_PR_FGD
    mask[((across / 0.10) ** 2 + (down / 0.22) ** 2 < 1) & (likely > 0.5)] = cv2.GC_FGD
    mask[edge & (likely < 0.8)] = cv2.GC_BGD
    if not (mask == cv2.GC_BGD).any() or not (mask == cv2.GC_FGD).any():
        return None
    cv2.setRNGSeed(1)
    background, foreground = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(small[..., ::-1].copy(), mask, None, background, foreground, 6, cv2.GC_INIT_WITH_MASK)
    found = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    found = _without_leaks(lab, found, nearest)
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
    added = (cv2.morphologyEx(padded, cv2.MORPH_CLOSE, closing)[20:-20, 20:-20] > 0) & ~found
    for gaps, limit in ((added, 0.004), (~(found | added), 0.02)):
        count, parts, stats = components(gaps, 4)
        small_parts = stats[:, cv2.CC_STAT_AREA] < limit * found.size
        small_parts[0] = False
        found |= small_parts[parts]
    # A clear subject is not everything, and there is hardly anything of it at the edge
    share = float(found.mean())
    if not 0.06 < share < 0.8 or float(found[:top].mean()) > 0.35 or float(found[:, [0, -1]].mean()) > 0.45:
        return None
    big = cv2.resize(found.astype(np.float32), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(big, (0, 0), 2 / factor) > 0.5


def _without_leaks(lab: np.ndarray, found: np.ndarray, nearest: np.ndarray) -> np.ndarray:
    """Remove parts of the background: they look the same on both sides of the edge of the subject."""
    found = found.copy()
    kernel = np.ones((5, 5), np.uint8)
    for _round in range(3):
        changed = False
        for color in np.unique(nearest[found]):
            count, parts, stats = components(found & (nearest == color), 4)
            for part in range(1, count):
                left, top, width, height, area = stats[part]
                if area > 0.12 * found.sum() or area < 12:
                    continue
                window = (slice(max(0, top - 3), top + height + 3), slice(max(0, left - 3), left + width + 3))
                here = parts[window] == part
                ring = (cv2.dilate(here.astype(np.uint8), kernel) > 0) & ~here
                outside = ring & ~found[window]
                if outside.sum() < 0.15 * ring.sum():
                    continue
                gap = distance(lab[window][outside], lab[window][here].mean(axis=0))
                if np.median(gap) < 11:
                    found[window] &= ~here
                    changed = True
        if not changed:
            break
    return found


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
    shades = np.array([0.75, 1.1, 1.1])
    palette, _share = find_palette(pixels * shades, np.ones(len(pixels)), count, same_color=9.0, rare_color=13.0)
    gaps = distances_to_palette((lab * shades).astype(np.float32), palette)
    weight = subject.astype(np.float32)
    sigma = smoothing * scale
    near = cv2.GaussianBlur(weight, (0, 0), sigma) + 1e-3
    costs = np.stack([cv2.GaussianBlur(gaps[..., index] * weight, (0, 0), sigma) / near for index in range(len(palette))])
    labels = np.where(subject, costs.argmin(axis=0) + 1, 0).astype(np.uint8)
    palette = palette / shades
    # better colors for the areas as they are now
    for label in range(1, len(palette) + 1):
        area = labels == label
        if area.sum() > 50:
            middle = np.median(lab[area], axis=0)
            if distance(np.delete(palette, label - 1, axis=0), middle).min(initial=99.0) > 9:
                palette[label - 1] = middle
    return labels, palette


def dark_details(rgb: np.ndarray, subject: np.ndarray, scale: float, most: int = 10) -> np.ndarray:
    """Eyes, noses and mouths: small, much darker than what is around them, and a picture is nothing without them."""
    lightness = cv2.GaussianBlur(to_lab(rgb)[..., 0], (0, 0), max(0.8, 0.14 * scale))
    size = int(round(4.5 * scale)) | 1
    # outside of the subject everything is light, so its dark edge is no detail
    inner = cv2.erode(subject.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, int(0.7 * scale))) > 0
    lightness = np.where(inner, lightness, 0).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    contrast = cv2.morphologyEx(lightness, cv2.MORPH_CLOSE, kernel) - lightness
    contrast[~inner] = 0
    count, parts, stats = components((contrast > 24) & (lightness < 58))
    strongest = np.zeros(count)
    np.maximum.at(strongest, parts.ravel(), contrast.ravel())
    darkest = np.full(count, 100.0)
    np.minimum.at(darkest, parts.ravel(), lightness.ravel())
    area = stats[:, cv2.CC_STAT_AREA] / scale ** 2
    # long and thin ones are strands of hair and folds
    extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) / scale
    score = np.where((area > 0.7) & (area < 30) & (extent < 9) & (area / np.maximum(extent, 0.1) > 0.55) & (strongest > 38) & (darkest < 34), strongest, 0)
    score[0] = 0
    for part in np.flatnonzero(score):
        # eyes are compact, shiny spots and the shadows between hair are not
        outline = cv2.convexHull(np.argwhere(parts == part)[:, ::-1].astype(np.int32))
        if stats[part, cv2.CC_STAT_AREA] < 0.45 * cv2.contourArea(outline):
            score[part] = 0
    keep = np.zeros(count, dtype=bool)
    keep[np.argsort(-score)[:most]] = True
    keep &= score > 0
    found = keep[parts].astype(np.uint8)
    # wide enough for a few stitches
    smallest = max(3, int(round(0.9 * scale)) | 1)
    round_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (smallest, smallest))
    thick = cv2.morphologyEx(found, cv2.MORPH_OPEN, round_)
    thin_part = found & ~cv2.dilate(thick, round_)
    grown = cv2.dilate(thin_part, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (smallest // 2 | 1, smallest // 2 | 1)))
    return ((found | grown) > 0) & subject


def add_details(labels: np.ndarray, palette: np.ndarray, lab: np.ndarray, details: np.ndarray, most: int) -> Tuple[np.ndarray, np.ndarray]:
    """Give small dark details the darkest color.  If there is no dark color yet it is added, or replaces the least important one."""
    color = np.percentile(lab[details], 30, axis=0)
    color[0] = min(color[0], 26)
    color[1:] *= 0.6
    labels = labels.copy()
    darkest = int(np.argmin(palette[:, 0]))
    if palette[darkest, 0] < 34:
        labels[details] = darkest + 1
        return labels, palette
    if len(palette) >= max(2, most):
        # the most similar pair becomes one color
        gaps = distance(palette[:, None], palette[None]) + np.eye(len(palette)) * 1000
        one, two = sorted(int(value) for value in np.unravel_index(np.argmin(gaps), gaps.shape))
        sizes = [int((labels == label + 1).sum()) for label in (one, two)]
        palette = palette.copy()
        palette[one] = (palette[one] * sizes[0] + palette[two] * sizes[1]) / max(1, sum(sizes))
        labels[labels == two + 1] = one + 1
        labels[labels > two + 1] -= 1
        palette = np.delete(palette, two, axis=0)
    labels[details] = len(palette) + 1
    return labels, np.concatenate([palette, color[None]])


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

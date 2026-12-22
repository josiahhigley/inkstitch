# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What somebody who draws from a photo looks at: where edges run, dark lines, and calm areas without texture."""

from typing import Tuple, Union

import cv2
import numpy as np


def _sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(image, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _grid(size: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
    x, y = np.meshgrid(np.arange(size[1], dtype=np.float32), np.arange(size[0], dtype=np.float32))
    return x, y


def directions(lab: np.ndarray, sigma: float, wide: float = 0.0, slant: Union[float, np.ndarray] = 0.0) -> np.ndarray:
    """Along the edges, one direction (x, y) for each pixel.

    wide: calm places take over the direction of what is this far away.
    slant: how much everything leans towards the direction of a pen in the right hand.  Without it plain areas have no common direction.
    One number, or one for each pixel.
    """
    smooth = cv2.GaussianBlur(lab, (0, 0), max(0.6, 0.35 * sigma))
    dx, dy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    tensor = np.stack([(dx * dx).sum(axis=2), (dy * dy).sum(axis=2), (dx * dy).sum(axis=2)], axis=2)
    # strong edges must not decide everything around them
    tensor /= np.sqrt(tensor[..., :1] + tensor[..., 1:2] + 1e-2)
    total = cv2.GaussianBlur(tensor, (0, 0), sigma)
    if wide:
        for factor, weight in ((0.35, 0.3), (1.0, 0.1)):
            total += weight * cv2.GaussianBlur(tensor, (0, 0), wide * factor)
    if np.any(slant):
        # from the lower left to the upper right
        total += np.asarray(slant, dtype=np.float32)[..., None] * np.array([0.8, 0.2, 0.4], dtype=np.float32)
    angle = 0.5 * np.arctan2(2 * total[..., 2], total[..., 0] - total[..., 1]) + np.pi / 2
    return np.stack([np.cos(angle), np.sin(angle)], axis=2).astype(np.float32)


def along(image: np.ndarray, flow: np.ndarray, sigma: float) -> np.ndarray:
    """The average along the lines of the flow."""
    x, y = _grid(image.shape)
    total, weights = image.copy(), 1.0
    for side in (1, -1):
        px, py, step = x, y, flow * side
        for number in range(1, round(2.2 * sigma) + 1):
            px, py = px + step[..., 0], py + step[..., 1]
            weight = float(np.exp(-0.5 * (number / sigma) ** 2))
            total += weight * _sample(image, px, py)
            weights += weight
            following = _sample(flow, px, py)
            step = following * np.where((following * step).sum(axis=2) < 0, -1, 1)[..., None]
    return total / weights


def across(image: np.ndarray, flow: np.ndarray, sigmas: Tuple[float, ...]) -> Tuple[np.ndarray, ...]:
    """Blurred only across the flow, once for each sigma."""
    x, y = _grid(image.shape)
    totals = [np.zeros_like(image) for _sigma in sigmas]
    weights = [0.0] * len(sigmas)
    reach = int(np.ceil(2.4 * max(sigmas)))
    for offset in range(-reach, reach + 1):
        sample = _sample(image, x - flow[..., 1] * offset, y + flow[..., 0] * offset)
        for number, sigma in enumerate(sigmas):
            weight = float(np.exp(-0.5 * (offset / sigma) ** 2))
            if weight > 0.01:
                totals[number] += weight * sample
                weights[number] += weight
    return tuple(total / weight for total, weight in zip(totals, weights))


def calm(lab: np.ndarray, sigma: float, rounds: int = 3, sharp: float = 9.0) -> np.ndarray:
    """Without texture, but with clear and flowing edges: blurred along the edges, and only similar colors are mixed across them."""
    result: np.ndarray = lab.astype(np.float32)
    x, y = _grid(result.shape)
    for number in range(rounds):
        flow = directions(result, 1.4 * sigma)
        result = along(result, flow, 1.6 * sigma)
        total, weights = result.copy(), np.ones(result.shape[:2], dtype=np.float32)
        reach = int(np.ceil(2.0 * sigma))
        for offset in [*range(-reach, 0), *range(1, reach + 1)]:
            sample = _sample(result, x - flow[..., 1] * offset, y + flow[..., 0] * offset)
            weight = np.exp(-0.5 * (offset / sigma) ** 2 - ((sample - result) ** 2).sum(axis=2) / (2 * sharp ** 2))
            total += weight[..., None] * sample
            weights += weight
        result = total / weights[..., None]
    return result


def guided(values: np.ndarray, guide: np.ndarray, radius: float, noise: float = 0.25) -> np.ndarray:
    """Blurs the values, but not across the edges of the guide.  Both have several channels, noise is the variance of what is no edge."""
    size = (2 * round(radius) + 1,) * 2

    def mean(image: np.ndarray) -> np.ndarray:
        blurred = cv2.blur(image, size)
        return blurred.reshape(image.shape)

    channels = guide.shape[2]
    middle, average = mean(guide), mean(values)
    covariance = np.empty((*guide.shape[:2], channels, channels), dtype=np.float32)
    for first in range(channels):
        covariance[..., first, :] = mean(guide[..., first:first + 1] * guide) - middle[..., first:first + 1] * middle
        covariance[..., first, first] += noise
    inverse = np.linalg.inv(covariance)
    result = np.empty_like(values)
    for number in range(values.shape[2]):
        shared = mean(guide * values[..., number:number + 1]) - middle * average[..., number:number + 1]
        slope = np.einsum("...ij,...j->...i", inverse, shared)
        offset = average[..., number] - (slope * middle).sum(axis=2)
        result[..., number] = (mean(slope) * guide).sum(axis=2) + cv2.blur(offset, size)
    return result

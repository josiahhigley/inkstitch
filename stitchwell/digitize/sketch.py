# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Draw a photo with thread: lines along the edges, and hatching which follows the shapes and is closer where it is dark."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .curves import lengths, smooth_open_line
from .masks import components, distance_inside, grow
from .photo import smoothed
from .picture import Picture

# the drawing is made on a picture of this resolution
PIXELS_PER_MM = 5.0
# distance between the lines of the hatching where it is dark and where it is nearly white (mm)
CLOSE, WIDE = 0.8, 2.6
# lighter than this (0...1) stays empty
EMPTY = 0.8
STEP = 1.5


@dataclass
class Sheet:
    """A small copy of the picture and what the drawing needs to know about it."""
    lab: np.ndarray
    seen: np.ndarray
    ppm: float
    # 0: dark ... 1: light, with clear local contrast
    tone: np.ndarray
    # direction along the edges
    flow: np.ndarray


def prepare(picture: Picture, visible: np.ndarray) -> Sheet:
    scale = min(1.0, PIXELS_PER_MM / picture.pixels_per_mm)
    lab = smoothed(picture, visible, scale)
    ppm = picture.pixels_per_mm * scale
    seen = cv2.resize(visible.astype(np.uint8), (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    lightness = lab[..., 0]
    # Faces have little contrast compared with hair and clothes
    local = cv2.createCLAHE(2.0, (6, 6)).apply(np.clip(lightness * 2.55, 0, 255).astype(np.uint8)).astype(np.float32) / 2.55
    tone = np.clip((0.55 * lightness + 0.45 * local) / 100, 0, 1)
    return Sheet(lab, seen, ppm, tone, _flow(lightness, ppm))


def _flow(lightness: np.ndarray, ppm: float) -> np.ndarray:
    """The direction along the edges.  Places without any edge get the direction of the edges around them."""
    smooth = cv2.GaussianBlur(lightness, (0, 0), 0.3 * ppm)
    dx, dy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    strength = np.hypot(dx, dy) + 1e-3
    # strong edges must not decide everything around them
    dx, dy = dx / np.sqrt(strength), dy / np.sqrt(strength)
    tensor = np.stack([dx * dx, dy * dy, dx * dy], axis=2)
    total = np.zeros_like(tensor)
    for sigma, weight in ((0.8, 1.0), (2.0, 0.35), (6.0, 0.12)):
        total += weight * cv2.GaussianBlur(tensor, (0, 0), sigma * ppm)
    angle = 0.5 * np.arctan2(2 * total[..., 2], total[..., 0] - total[..., 1]) + np.pi / 2
    return np.stack([np.cos(angle), np.sin(angle)], axis=2).astype(np.float32)


# ------------------------------------------------------------------------------------------------------- contour lines

def contour_mask(sheet: Sheet, amount: float) -> np.ndarray:
    """Dark lines and edges, long and calm ones only.  amount: 0.5 is normal, more finds weaker ones."""
    height, width = sheet.tone.shape
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    normal = np.stack([-sheet.flow[..., 1], sheet.flow[..., 0]], axis=2)
    tone = sheet.tone.astype(np.float32) * 100

    # difference of two blurs across the line...
    fine, coarse = 0.28 * sheet.ppm, 0.28 * 1.6 * sheet.ppm
    reach = int(np.ceil(2.5 * coarse))
    response = np.zeros_like(tone)
    offsets = np.arange(-reach, reach + 1)
    first, second = (np.exp(-0.5 * (offsets / sigma) ** 2) for sigma in (fine, coarse))
    for offset, a, b in zip(offsets, first / first.sum(), second / second.sum()):
        sample = cv2.remap(tone, x + normal[..., 0] * offset, y + normal[..., 1] * offset, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        response += float(a - 0.985 * b) * sample
    response -= 0.015 * tone

    # ... and the average of it along the line
    total, weights = response.copy(), 1.0
    for direction in (1, -1):
        px, py = x.copy(), y.copy()
        previous = sheet.flow * direction
        for number in range(1, round(1.6 * sheet.ppm) + 1):
            px, py = px + previous[..., 0], py + previous[..., 1]
            weight = float(np.exp(-0.5 * (number / (0.8 * sheet.ppm)) ** 2))
            total += weight * cv2.remap(response, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            weights += weight / 2
            step = cv2.remap(sheet.flow, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            previous = step * np.where((step * previous).sum(axis=2) < 0, -1, 1)[..., None]
    line = -total / (2 * weights - 1)
    inner = distance_inside(sheet.seen) > 0.8 * sheet.ppm if not sheet.seen.all() else sheet.seen
    strong, weak = 2.4 - 1.6 * amount, 1.3 - 0.9 * amount
    # weak lines count where they continue a strong one
    count, parts, _stats = components((line > weak) & inner)
    if count < 2:
        return np.zeros(line.shape, dtype=bool)
    best = np.zeros(count)
    np.maximum.at(best, parts.ravel(), line.ravel())
    best[0] = 0
    return (best > strong)[parts]


def frame_of(seen: np.ndarray, ppm: float) -> np.ndarray:
    """The outline of the subject as a thin line."""
    if seen.all():
        return np.zeros(seen.shape, dtype=bool)
    calm = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 0.8 * ppm) > 0.5
    distance = distance_inside(np.pad(calm, 1, mode='edge'))[1:-1, 1:-1]
    return calm & (distance < 0.5 * ppm + 1) & grow(~calm, 0.5 * ppm + 1)


# ------------------------------------------------------------------------------------------------------------ hatching

def hatch(sheet: Sheet, where: np.ndarray, amount: float) -> List[np.ndarray]:
    """Lines (pixels of the sheet) along the flow.  The darker the picture, the closer they are."""
    ppm = sheet.ppm
    tone = cv2.GaussianBlur(sheet.tone, (0, 0), 0.5 * ppm)
    share = np.clip((tone - 0.12) / (EMPTY - 0.12), 0, 1)
    gap = (CLOSE + (WIDE - CLOSE) * share ** 1.3) * (1.35 - 0.7 * amount) * ppm
    free = where & (tone < EMPTY)
    height, width = free.shape
    # where no line can start, and where a line has to end
    no_start, no_line = np.zeros(free.shape, dtype=np.uint8), np.zeros(free.shape, dtype=np.uint8)
    stride = max(1, round(0.4 * ppm))
    rows, columns = np.nonzero(free[::stride, ::stride])
    order = np.argsort(gap[rows * stride, columns * stride], kind='stable')
    result = []
    for row, column in zip(rows[order] * stride, columns[order] * stride):
        if no_start[row, column]:
            continue
        halves = []
        for direction in (1.0, -1.0):
            halves.append(_follow(sheet.flow, free, no_line, float(column), float(row), direction, (width, height), 60 * ppm))
        line = np.array(halves[1][::-1] + [(float(column), float(row))] + halves[0])
        if len(line) * STEP < 3.5 * ppm:
            cv2.circle(no_start, (int(column), int(row)), max(1, int(0.4 * gap[row, column])), 1, -1)
            continue
        for x, y in line[::2]:
            space = gap[int(y), int(x)]
            cv2.circle(no_start, (int(x), int(y)), int(round(space)), 1, -1)
            cv2.circle(no_line, (int(x), int(y)), int(round(0.62 * space)), 1, -1)
        result.append(smooth_open_line(line, 1.5))
    return result


def _follow(flow: np.ndarray, free: np.ndarray, taken: np.ndarray, x: float, y: float, direction: float, size: Tuple[int, int],
            longest: float) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    dx, dy = flow[int(y), int(x)] * direction
    while len(points) * STEP < longest:
        x, y = x + dx * STEP, y + dy * STEP
        if not (0 <= x < size[0] and 0 <= y < size[1]) or taken[int(y), int(x)] or not free[int(y), int(x)]:
            break
        points.append((x, y))
        next_x, next_y = flow[int(y), int(x)]
        cosine = next_x * dx + next_y * dy
        if cosine < 0:
            next_x, next_y, cosine = -next_x, -next_y, -cosine
        if cosine < 0.6:
            break
        dx, dy = next_x, next_y
    return points


def chain(pieces: List[np.ndarray], allowed: np.ndarray, longest_step: float) -> List[np.ndarray]:
    """Connect the ends of lines which are close to each other, so that the thread doesn't have to be cut."""
    left = list(pieces)
    result: List[np.ndarray] = []
    here = np.zeros(2)
    current: List[np.ndarray] = []
    while left:
        starts, ends = np.array([line[0] for line in left]), np.array([line[-1] for line in left])
        to_start, to_end = np.hypot(*(starts - here).T), np.hypot(*(ends - here).T)
        index = int(np.argmin(np.minimum(to_start, to_end)))
        line = left.pop(index)
        if to_end[index] < to_start[index]:
            line = line[::-1]
        distance = min(to_start[index], to_end[index])
        if current and distance <= longest_step and _is_inside(here, line[0], allowed):
            current.append(line)
        else:
            if current:
                result.append(np.vstack(current))
            current = [line]
        here = line[-1]
    if current:
        result.append(np.vstack(current))
    return result


def _is_inside(start: np.ndarray, end: np.ndarray, allowed: np.ndarray) -> bool:
    points = np.linspace(start, end, 6).round().astype(int)
    height, width = allowed.shape
    points = np.clip(points, 0, (width - 1, height - 1))
    return bool(allowed[points[:, 1], points[:, 0]].mean() > 0.7)


def total_length(pieces: List[np.ndarray]) -> float:
    return sum(float(lengths(line)[-1]) for line in pieces)

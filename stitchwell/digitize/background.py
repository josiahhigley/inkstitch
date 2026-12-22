# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Find what is behind the subject.  Things inside of the subject stay, even if they have the color of the background."""

from typing import Optional, Tuple

import cv2
import numpy as np

from .masks import Slices, components, distance_inside, grow, opened, parts_of, shrink
from .picture import Picture

# this much of the edge of the picture has to look the same to be a plain background
PLAIN_SHARE = 0.6
PLAIN_TOLERANCE = 9.0


def plain_color(picture: Picture, wanted: bool = False) -> Optional[np.ndarray]:
    """The color (Lab) of the background, if it has only one."""
    lab = cv2.GaussianBlur(picture.lab, (0, 0), 1.0)
    margin = 3
    edge = np.concatenate([lab[margin], lab[-1 - margin], lab[:, margin], lab[:, -1 - margin]])
    color = _most_common(edge)
    share = (np.linalg.norm(edge - color, axis=1) < PLAIN_TOLERANCE).mean()
    return color if share > (0.3 if wanted else PLAIN_SHARE) else None


def _most_common(colors: np.ndarray) -> np.ndarray:
    cells, index, counts = np.unique(np.round(colors / 6), axis=0, return_inverse=True, return_counts=True)
    start = colors[index.ravel() == counts.argmax()].mean(axis=0)
    return np.median(colors[np.linalg.norm(colors - start, axis=1) < PLAIN_TOLERANCE], axis=0)


def outside_of(same: np.ndarray, pixels_per_mm: float) -> np.ndarray:
    """The part of the background color which can be reached from the edge.

    Outlines of drawings have gaps.  What lies behind a gap is inside of the subject, if it is clearly wider than the gap or has
    something around it in nearly all directions.
    """
    outside = _reachable(same)
    if not outside.any():
        return outside
    inside = _rooms(outside, pixels_per_mm) | _bays(outside)
    if not inside.any():
        return outside
    inside = _with_straight_gaps(inside, outside, pixels_per_mm)
    # corners of a room can only be reached through the room
    return _reachable(outside & ~inside)


def _rooms(outside: np.ndarray, pixels_per_mm: float) -> np.ndarray:
    """What is wider than its entrance."""
    # What is outside of the picture is background too
    margin = round(0.07 * max(outside.shape))
    distance = distance_inside(np.pad(outside, margin, constant_values=True))
    distance[:margin] = distance[-margin:] = distance[:, :margin] = distance[:, -margin:] = margin
    inside = np.zeros(distance.shape, dtype=bool)
    radius = 0.4 * pixels_per_mm
    while radius < 0.06 * max(outside.shape):
        _count, rooms, _stats = components(distance > radius)
        for box, part, _area in parts_of((rooms > 0) & (rooms != rooms[0, 0]), margin=int(1.05 * radius) + 2):
            widest = float((distance[box] * part).max())
            if widest < max(1.2 * radius, 1.2 * pixels_per_mm):
                continue
            room = grow(part, radius * 1.05)
            if widest > 1.9 * radius or 2 * radius < 0.12 * _length_around(room):
                inside[box] |= room
        radius *= 1.25
    return inside[margin:-margin, margin:-margin]


def _bays(outside: np.ndarray) -> np.ndarray:
    """What has the subject on nearly all sides, like a neck between a line and the hair."""
    size = max(outside.shape)
    share = _surrounded(~outside)
    radius = 0.012 * size
    bays = opened(outside & (share >= 0.78), radius)
    result = np.zeros(outside.shape, dtype=bool)
    for box, part, area in parts_of(bays, margin=round(3 * radius)):
        # where it is open, without the corners which have become round
        rest = opened(outside[box] & ~part, 0.7 * radius)
        open_length = float((grow(part, 1.5) & ~part & grow(rest, 2.5)).sum())
        if share[box][part].max() >= 0.9 and area > max(1.4 * open_length ** 2, 0.0005 * size ** 2):
            result[box] |= part
    # back into the corners which the opening has made round
    return result | (grow(result, radius) & outside & (share >= 0.82))


def _surrounded(blocked: np.ndarray) -> np.ndarray:
    """For each pixel the part of all directions (0 to 1) in which something is not far away."""
    height, width = blocked.shape
    factor = min(1.0, 260 / max(height, width))
    # thin lines have to stay closed
    small = cv2.resize(blocked.astype(np.float32), None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    small = cv2.dilate((small > 0.2).astype(np.uint8), np.ones((2, 2), np.uint8))
    side = int(np.ceil(np.hypot(*small.shape))) + 2
    columns = np.broadcast_to(np.arange(side, dtype=np.float32), (side, side))
    total = np.zeros(small.shape, dtype=np.float32)
    count = 24
    for number in range(count):
        turn = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), 180.0 * number / count, 1.0)
        turn[:, 2] += (side / 2 - small.shape[1] / 2, side / 2 - small.shape[0] / 2)
        turned = cv2.warpAffine(small, turn, (side, side), flags=cv2.INTER_NEAREST) > 0
        last = np.maximum.accumulate(np.where(turned, columns, -np.inf), axis=1)
        following = np.minimum.accumulate(np.where(turned, columns, np.inf)[:, ::-1], axis=1)[:, ::-1]
        hits = (columns - last < 0.42 * max(small.shape)).astype(np.float32) + (following - columns < 0.42 * max(small.shape))
        total += np.asarray(cv2.warpAffine(hits, turn, small.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), dtype=np.float32)
    return cv2.resize(cv2.GaussianBlur(total / (2 * count), (0, 0), 3.0), (width, height), interpolation=cv2.INTER_LINEAR)


def _with_straight_gaps(inside: np.ndarray, outside: np.ndarray, pixels_per_mm: float) -> np.ndarray:
    """Where the outline has a gap, the area ends with a straight edge from one side to the other."""
    result = np.zeros(inside.shape, dtype=bool)
    near = outside & grow(inside, 3 * pixels_per_mm)
    for box, part, area in parts_of(inside, margin=round(3 * pixels_per_mm)):
        for look_for_shorter in (True, False):
            walls = _walls(part, outside & ~(inside & ~_placed(part, box, inside.shape)), box, look_for_shorter)
            closed_part = near & ~_reachable(outside & ~walls)
            closed_part = opened(closed_part[box], 0.4 * pixels_per_mm)
            if (closed_part & part).sum() > 0.88 * area:
                break
        else:
            closed_part = part
        result[box] |= closed_part
    return result


def _placed(part: np.ndarray, box: Slices, size: Tuple[int, ...]) -> np.ndarray:
    whole = np.zeros(size, dtype=bool)
    whole[box] = part
    return whole


def _walls(part: np.ndarray, outside: np.ndarray, box: Slices, look_for_shorter: bool) -> np.ndarray:
    """Lines across the gaps of an area."""
    walls = np.zeros(outside.shape, dtype=np.uint8)
    free = outside[box]
    for gap_box, gap, _area in parts_of(grow(part, 1.5) & free & ~part, margin=3):
        next_to_subject = gap & grow(~free[gap_box], 2.5)
        points = np.argwhere(next_to_subject if next_to_subject.sum() > 1 else gap)[:, ::-1]
        hull = cv2.convexHull(points.astype(np.float32))[:, 0]
        distances = np.hypot(*(hull[:, None] - hull[None]).transpose(2, 0, 1))
        first, second = np.unravel_index(int(distances.argmax()), distances.shape)
        offset = (box[1].start + gap_box[1].start, box[0].start + gap_box[0].start)
        start, end = hull[first] + offset, hull[second] + offset
        if look_for_shorter:
            start, end = _narrowest(~outside, start, end)
        # a little too long, so that there is no hole next to the subject
        ahead = 3 * (end - start) / max(float(np.hypot(*(end - start))), 1.0)
        start, end = start - ahead, end + ahead
        cv2.line(walls, start.round().astype(int).tolist(), end.round().astype(int).tolist(), 1, 3)
    return walls > 0


def _narrowest(subject: np.ndarray, start: np.ndarray, end: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A much shorter way between the two sides of a gap, if there is one close to it."""
    reach = float(np.hypot(*(end - start)))
    left, top = np.maximum(np.minimum(start, end) - reach, 0).astype(int)
    right, bottom = (np.maximum(start, end) + reach + 1).astype(int)
    window = subject[top:bottom, left:right]
    edge = np.argwhere(window & ~shrink(window, 1))
    edge = edge[::max(1, len(edge) // 800)]
    part = components(window)[1][edge[:, 0], edge[:, 1]]
    points = edge[:, ::-1] + np.array([left, top], dtype=np.float32)
    near = [np.hypot(*(points - point).T) < 1.1 * reach for point in (start, end)]
    if not near[0].any() or not near[1].any():
        return start, end
    distances = np.hypot(*(points[near[0]][:, None] - points[near[1]][None]).transpose(2, 0, 1))
    distances[part[near[0]][:, None] == part[near[1]][None]] = np.inf
    first, second = np.unravel_index(int(distances.argmin()), distances.shape)
    if not 2 < distances[first, second] < 0.5 * reach:
        return start, end
    return points[near[0]][first], points[near[1]][second]


def _reachable(mask: np.ndarray) -> np.ndarray:
    _count, parts, _stats = components(mask, diagonal=False)
    return np.isin(parts, _touching_edge(parts))


def _length_around(mask: np.ndarray) -> float:
    contours, _hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cv2.arcLength(contour, True) for contour in contours)


def _touching_edge(parts: np.ndarray) -> np.ndarray:
    found = np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))
    return found[found > 0]

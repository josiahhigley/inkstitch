# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Find what is behind the subject.  Things inside of the subject stay, even if they have the color of the background."""

from typing import Optional, Tuple

import cv2
import numpy as np

from .color import norm, to_rgb
from .masks import NOTHING, Slices, components, convex_hull, distance_inside, grow, opened, parts_of, shrink
from .picture import Picture

# this much of the edge of the picture has to look the same to be a plain background
PLAIN_SHARE = 0.6
PLAIN_TOLERANCE = 9.0
# Everything which differs more from the background than this belongs to the picture
EMPTY_TOLERANCE, EMPTY_TOLERANCE_JPEG = 4.0, 6.5
# A bay is open on this part of its edge.  Outlines have smaller gaps.
OPEN_SHARE = 0.05
# the same between two parts of it
OPEN_SHARE_BETWEEN = 0.03


def plain_color(picture: Picture, wanted: bool = False) -> Optional[np.ndarray]:
    """The color (Lab) of the background, if it has only one."""
    lab = cv2.GaussianBlur(picture.lab, (0, 0), 1.0)
    margin = 3
    edge = np.concatenate([lab[margin], lab[-1 - margin], lab[:, margin], lab[:, -1 - margin]])
    color = _most_common(edge)
    corners = lab[[margin, margin, -1 - margin, -1 - margin], [margin, -1 - margin, margin, -1 - margin]]
    if picture.exact and np.ptp(corners, axis=0).max() < 1 and np.linalg.norm(corners[0] - color) > PLAIN_TOLERANCE:
        # a button with round corners fills the whole picture
        return corners[0]
    share = (np.linalg.norm(edge - color, axis=1) < PLAIN_TOLERANCE).mean()
    return color if share > (0.3 if wanted else PLAIN_SHARE) else None


def is_like(picture: Picture, plain: np.ndarray) -> np.ndarray:
    """Which pixels have the color of the background."""
    off = norm(picture.lab - plain.astype(np.float32))
    like = off < (EMPTY_TOLERANCE if picture.exact else EMPTY_TOLERANCE_JPEG)
    shadow = ~like & (off < 2 * picture.noise)
    like |= shadow & ~opened(shadow, picture.pixels(picture.shadow_width))
    return like if picture.exact else like & ~_pale_subject(picture, plain, like)


def _pale_subject(picture: Picture, plain: np.ndarray, like: np.ndarray) -> np.ndarray:
    """A snowman on white paper: his edge is only a little darker than the paper, but it is there."""
    grain = min(max(picture.pixels(picture.grain), 1.0), 20.0)
    # the noise of JPEG files is mostly alone, an edge isn't
    window = 2 * round(2.5 * grain) + 1
    offsets = cv2.split(np.clip(4 * (picture.lab - plain) + 128, 0, 255).round().astype(np.uint8))
    calm = np.dstack([cv2.medianBlur(channel, window) for channel in offsets]).astype(np.float32)
    off = norm(calm - 128) / 4
    # not through the smallest gaps
    first, second = (grow(_reachable(np.pad(opened(off < limit, 1.2 * grain), window, constant_values=True)), 1.2 * grain + 1)
                     for limit in (EMPTY_TOLERANCE_JPEG, picture.noise))
    first, second = (mask[window:-window, window:-window] for mask in (first, second))
    behind = first & ~second & like
    radius = picture.pixels(max(0.8, 4 * picture.grain))
    result = grow(opened(behind, radius), radius) & behind
    near_empty = grow(second, 6 * grain)
    for box, part, _area in parts_of(result, margin=2):
        # a long edge, not the ends of two lines
        if near_empty[box][grow(part, 1.5) & ~part].mean() < 0.3:
            result[box] &= ~part
    return result


def content_box(picture: Picture, plain: Optional[np.ndarray]) -> Optional[Tuple[float, float, float, float]]:
    """Left, top, right and bottom (0...1) of what isn't empty.  plain: the color of the background.  None if nothing is empty or all of it."""
    if picture.opaque is not None:
        content = picture.opaque
    elif plain is not None:
        content = ~is_like(picture, plain)
        # Specks and the shadows of JPEG files.  What is there may be tiny as long as the margin is around it.
        areas = components(content)[2][1:, cv2.CC_STAT_AREA]
        speck = min(0.5 * picture.pixels_per_mm ** 2, 0.2 * areas.max(initial=0))
        content = opened(content, 0.6) & np.isin(components(content)[1], _large(content, speck))
    else:
        return None
    rows, columns = np.flatnonzero(content.any(axis=1)), np.flatnonzero(content.any(axis=0))
    height, width = picture.size
    if not len(rows) or (len(rows) == height and len(columns) == width):
        return None
    return columns[0] / width, rows[0] / height, (columns[-1] + 1) / width, (rows[-1] + 1) / height


def cuts_through(picture: Picture, box: Tuple[float, float, float, float]) -> bool:
    """Whether something would be cut into halves if only this part (0...1) of the picture is left."""
    if picture.opaque is not None:
        content = picture.opaque
    elif picture.plain is not None:
        content = ~is_like(picture, picture.plain)
    else:
        return False
    height, width = picture.size
    left, top, right, bottom = (int(np.clip(value * size, 0, size)) for value, size in zip(box, (width, height, width, height)))
    # some pixels away from the edge, because stitches are never quite where the picture ends
    away = round(picture.pixels(1.5))
    sides = [content[top:bottom, column] for column in (left - away, right + away) if 0 <= column < width]
    sides += [content[row, left:right] for row in (top - away, bottom + away) if 0 <= row < height]
    return any(bool(side.any()) for side in sides)


def add_margin(picture: Picture, plain: Optional[np.ndarray]) -> None:
    """Some empty background around the picture, so that it isn't taken for a part of what touches the edge."""
    margin = max(8, round(0.02 * max(picture.size)))
    height, width = picture.size
    if picture.opaque is not None:
        picture.opaque = np.pad(picture.opaque, margin)
        around = ((margin, margin), (margin, margin), (0, 0))
        picture.rgb, picture.lab = (np.pad(values, around, mode="edge") for values in (picture.rgb, picture.lab))
    elif plain is not None:
        picture.rgb, picture.lab = (cv2.copyMakeBorder(values, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=color.tolist())
                                    for values, color in ((picture.rgb, to_rgb(plain).astype(float)), (picture.lab, plain.astype(float))))
    else:
        return
    if picture.look is not None:
        side = round(margin * picture.look.shape[1] / width)
        picture.look = cv2.copyMakeBorder(picture.look, side, side, side, side, cv2.BORDER_REPLICATE)
    # the grain stays the same
    picture.original_size = round(picture.original_size * (1 + 2 * margin / (max(picture.size) - 2 * margin)))
    picture.width_mm += 2 * margin / picture.pixels_per_mm
    picture.height_mm += 2 * margin / picture.pixels_per_mm
    left, top, right, bottom = picture.region
    x, y = margin / width * (right - left), margin / height * (bottom - top)
    picture.region = [left - x, top - y, right + x, bottom + y]


def _large(mask: np.ndarray, area: float) -> np.ndarray:
    stats = components(mask)[2]
    return np.flatnonzero(np.append(-1, stats[1:, cv2.CC_STAT_AREA]) > area)


def _most_common(colors: np.ndarray) -> np.ndarray:
    cells, index, counts = np.unique(np.round(colors / 6), axis=0, return_inverse=True, return_counts=True)
    start = colors[index.ravel() == counts.argmax()].mean(axis=0)
    return np.median(colors[np.linalg.norm(colors - start, axis=1) < PLAIN_TOLERANCE], axis=0)


def outside_of(same: np.ndarray, pixels_per_mm: float, labels: Optional[np.ndarray] = None) -> np.ndarray:
    """The part of the background color which can be reached from the edge.

    Outlines of drawings have gaps.  What lies behind a gap is inside of the subject, if it is clearly wider than the gap or has
    something around it in nearly all directions.  labels: the color of every pixel, without them nothing is known about outlines.
    """
    if not _reachable(same).any():
        return np.zeros(same.shape, dtype=bool)
    # what is large or far away is compared with the size of the picture, and most pictures have an empty margin
    margin = round(0.12 * max(same.shape))
    outside = _reachable(np.pad(same, margin, constant_values=True))
    if labels is None:
        return outside[margin:-margin, margin:-margin]
    inside = _behind_outlines(_rooms(outside, pixels_per_mm) | _bays(outside), outside, np.pad(labels, margin, constant_values=NOTHING))
    if inside.any():
        inside = _with_straight_gaps(inside, outside, pixels_per_mm)
        # corners of a room can only be reached through the room
        outside = _reachable(outside & ~inside)
    return outside[margin:-margin, margin:-margin]


def gaps_between_parts(labels: np.ndarray, white: int, lines: np.ndarray, pixels_per_mm: float) -> Tuple[np.ndarray, bool]:
    """What has the color of the background and is no part of the subject, although there is something on nearly all sides of it.

    lines: the pixels of all lines.  Also returns whether it could just as well be a part of the subject.
    """
    result = np.zeros(labels.shape, dtype=bool)
    outside = labels == NOTHING
    edge = grow(outside, 1.5) & ~outside
    outlined = edge.any() and lines[edge].mean() > 0.3
    parts, along_outside = _parts_at_the_outside(np.where(labels == white, NOTHING, labels), edge)
    for box, area, size in parts_of(labels == white, margin=3):
        if (~area & ~_reachable(~area)).any():
            # there is an eye or something else on it
            continue
        around = grow(area, 1.5) & ~area
        colors = labels[box][around]
        open_share = (colors == NOTHING).mean()
        colors = colors[colors != NOTHING]
        if not len(colors):
            continue
        touching = np.bincount(parts[box][around & (labels[box] != NOTHING)], minlength=len(along_outside))
        # between several parts which have the background on their other side
        neighbours = ((touching > 0.08 * len(colors)) & (along_outside > 0.027 * max(labels.shape))).sum()
        is_open = open_share >= 0.01
        if outlined:
            # Bays like the one between an arm and the body.  An area with a gap in its outline has more colors around it.
            only_line = (np.bincount(colors) > 0.045 * len(colors)).sum() == 1
            if is_open:
                is_gap = only_line and open_share >= (OPEN_SHARE_BETWEEN if neighbours > 1 else OPEN_SHARE)
            else:
                # a face below a hat has its own outline nearly everywhere
                is_gap = neighbours > 1 and touching.max() < 0.75 * len(colors)
        else:
            # a white part of the subject would have no edge where it is open
            is_gap = is_open or neighbours > 2 or neighbours > 1 and size > 0.7 * convex_hull(area).sum()
        if is_gap:
            result[box] |= area
    return result, bool(result.any() and not outlined)


def _parts_at_the_outside(labels: np.ndarray, edge: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A number for each connected part of a color, and for each number how many pixels of it are at the edge of the subject."""
    parts = np.zeros(labels.shape, dtype=np.int32)
    count = 0
    for index in np.unique(labels[labels != NOTHING]):
        number, found, _stats = components(labels == index)
        parts[found > 0] = found[found > 0] + count
        count += number - 1
    return parts, np.bincount(parts[edge], minlength=count + 1)


def _behind_outlines(inside: np.ndarray, outside: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """What is behind a gap in an outline.  In a logo without outlines, or between an arm and the body, there is background."""
    result = np.zeros(inside.shape, dtype=bool)
    sure = outside & ~inside
    size = max(labels.shape)
    colors = labels.max() + 1
    contact = np.bincount(labels[grow(sure, 1.5) & ~outside & (labels != NOTHING)], minlength=colors)
    if not inside.any() or not contact.any():
        return result
    outline = int(contact.argmax())
    shares = contact / contact.sum()
    if shares[outline] < 0.55 or opened(labels == outline, 0.02 * size).sum() > 0.5 * (labels == outline).sum():
        return result
    for box, part, area in parts_of(inside, margin=2):
        around = labels[box][grow(part, 1.5) & ~outside[box] & (labels[box] != NOTHING)]
        gap = (grow(part, 1.5) & sure[box]).sum()
        here = np.bincount(around, minlength=colors) / max(len(around), 1)
        only_outline = here[outline] > 0.95
        here[outline] = 0
        # A colored area which has an outline everywhere else ends here without one.  Or the gap is tiny, or this is most of a white animal.
        if ((here > np.maximum(0.15, 3 * shares)).any() or gap < 0.025 * size and area > 8 * gap ** 2
                or only_outline and area > max(0.08 * labels.size, 0.7 * gap ** 2)):
            result[box] |= part
    return result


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

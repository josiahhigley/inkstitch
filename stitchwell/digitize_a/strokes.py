# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Lines and stripes: from the center lines of a shape to satin columns and lines of single stitches.

Everything here is in mm.
"""

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from ..artwork import ArtShape
from ..fabrics import Fabric
from .skeleton import Branch, Graph

# distance between the points of a center line
STEP = 0.25
# how far a line reaches into the one it ends at
JOIN_OVERLAP = 0.6
# Satin can't turn sharper than this, there it is made of two columns (degrees)
CORNER = 62.0


@dataclass
class Stroke:
    # (n, 2)
    points: np.ndarray
    # width at each point
    width: np.ndarray
    closed: bool = False
    # Are the ends of the line round and nothing else is there?  Or do they end at something else?
    free: Tuple[bool, bool] = (True, True)
    # nodes of the graph at both ends and along the line
    nodes: List[Tuple[int, float]] = field(default_factory=list)

    @property
    def length(self) -> float:
        return path_length(self.points)

    @property
    def typical_width(self) -> float:
        return float(np.median(self.width))

    def reversed(self) -> 'Stroke':
        length = self.length
        return Stroke(self.points[::-1], self.width[::-1], self.closed, (self.free[1], self.free[0]),
                      [(node, length - position) for node, position in reversed(self.nodes)])

    def area(self) -> BaseGeometry:
        left, right = rails(self)
        polygon = Polygon(np.concatenate([left, right[::-1]]))
        return polygon if polygon.is_valid else polygon.buffer(0).union(LineString(self.points).buffer(self.typical_width / 2 * 0.9))


def path_length(points: np.ndarray) -> float:
    return float(np.hypot(*np.diff(points, axis=0).T).sum())


def positions(points: np.ndarray) -> np.ndarray:
    """The distance of each point from the start."""
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])


def resample(points: np.ndarray, *values: np.ndarray, step: float = STEP) -> Tuple[np.ndarray, ...]:
    at = positions(points)
    count = max(3, int(round(at[-1] / step)) + 1)
    new = np.linspace(0, at[-1], count)
    result = [np.stack([np.interp(new, at, points[:, 0]), np.interp(new, at, points[:, 1])], axis=-1)]
    return tuple(result + [np.interp(new, at, value) for value in values])


def smooth(values: np.ndarray, sigma: float, closed: bool = False) -> np.ndarray:
    """Gaussian smoothing (sigma in points) which keeps the first and the last value."""
    if sigma < 0.3 or len(values) < 3:
        return values
    values = np.asarray(values, dtype=float)
    size = min(int(np.ceil(3 * sigma)), len(values) - 1)
    kernel = np.exp(-0.5 * (np.arange(-size, size + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    columns = values if values.ndim > 1 else values[:, None]
    if closed:
        # the first point is repeated at the end
        padded = np.concatenate([columns[-size - 1:-1], columns, columns[1:size + 1]])
    else:
        padded = np.concatenate([2 * columns[0] - columns[size:0:-1], columns, 2 * columns[-1] - columns[-2:-size - 2:-1]])
    result = np.stack([np.convolve(column, kernel, mode="valid") for column in padded.T], axis=-1)
    if not closed:
        result[0], result[-1] = columns[0], columns[-1]
    return result if values.ndim > 1 else result[:, 0]


def tangents(points: np.ndarray, closed: bool = False) -> np.ndarray:
    if closed:
        around = np.concatenate([points[-2:-1], points, points[1:2]])
        steps = around[2:] - around[:-2]
    else:
        steps = np.gradient(points, axis=0)
    return steps / np.maximum(np.hypot(steps[:, 0], steps[:, 1]), 1e-9)[:, None]


# -------------------------------------------------------------------------------------------- from a graph to strokes

def strokes_from_graph(graph: Graph, scale: float, size: Tuple[float, float], wide: Optional[np.ndarray] = None) -> List[Stroke]:
    """Long lines which cross each other instead of many short pieces between crossings.

    scale: pixels per mm, size: of the picture in mm, wide: parts of the shape (pixels) which are too wide for lines
    """
    contract(graph)
    # branches inside of wide parts are not lines
    pieces: List[Branch] = []
    next_node = max(graph.nodes, default=0) + 1
    for branch in graph.branches:
        if wide is None:
            pieces.append(branch)
            continue
        cells = np.round(branch.points).astype(int)
        inside = wide[np.clip(cells[:, 1], 0, wide.shape[0] - 1), np.clip(cells[:, 0], 0, wide.shape[1] - 1)]
        for start, end in _runs(~inside):
            # the end lies a bit inside of the wide part
            reach = int(round(JOIN_OVERLAP * scale))
            first, last = (start if start == 0 else max(0, start - reach)), (end if end == len(inside) else min(len(inside), end + reach))
            if end - start < 3:
                continue
            piece = Branch(branch.points[first:last], branch.radius[first:last],
                           branch.start if first == 0 else next_node, branch.end if last == len(inside) else next_node + 1)
            next_node += 2
            for node, point in ((piece.start, piece.points[0]), (piece.end, piece.points[-1])):
                graph.nodes.setdefault(node, point)
            pieces.append(piece)
    graph.branches = pieces

    pairs = _continuations(graph)
    degree = graph.degree()
    if wide is not None:
        for node, point in graph.nodes.items():
            x, y = int(round(point[0])), int(round(point[1]))
            if 0 <= y < wide.shape[0] and 0 <= x < wide.shape[1] and wide[y, x]:
                degree[node] = max(degree.get(node, 0), 2)
    strokes = []
    used = set()
    for index, branch in enumerate(graph.branches):
        if index in used:
            continue
        used.add(index)
        chain = [branch]
        for forward in (True, False):
            current, end = index, forward
            while (current, end) in pairs:
                current, entry = pairs[current, end]
                if current in used:
                    break
                used.add(current)
                following = graph.branches[current]
                # entered at its start: carry on to its end
                end = not entry
                if forward:
                    chain.append(following if not entry else following.reversed())
                else:
                    chain.insert(0, following if entry else following.reversed())
        strokes.append(_to_stroke(chain, degree, scale, size))
    return strokes


def _runs(values: np.ndarray) -> List[Tuple[int, int]]:
    """Start and end of all parts which are True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], values.astype(np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def contract(graph: Graph) -> None:
    """Where two lines cross at a small angle there are two nodes close together: make it one."""
    while True:
        degree = graph.degree()
        short = [branch for branch in graph.branches if branch.start != branch.end and degree[branch.start] > 2 and degree[branch.end] > 2
                 and branch.length < 0.9 * min(branch.radius.max(), np.median(branch.radius) * 1.3)]
        if not short:
            return
        branch = min(short, key=lambda b: b.length)
        middle = (graph.nodes[branch.start] + graph.nodes[branch.end]) / 2
        graph.branches = [other for other in graph.branches if other is not branch]
        for other in graph.branches:
            if branch.end in (other.start, other.end) or branch.start in (other.start, other.end):
                if other.start in (branch.start, branch.end):
                    other.start = branch.start
                    other.points = np.concatenate([[middle], other.points[1:]])
                if other.end in (branch.start, branch.end):
                    other.end = branch.start
                    other.points = np.concatenate([other.points[:-1], [middle]])
        graph.nodes[branch.start] = middle
        del graph.nodes[branch.end]


def _direction(branch: Branch, at_end: bool) -> np.ndarray:
    """Where the line goes when it leaves the node.  Close to a node center lines are not reliable."""
    points = branch.points[::-1] if at_end else branch.points
    radius = float(np.median(branch.radius))
    at = positions(points)
    first, second = np.interp([1.1 * radius, 3.2 * radius], at, np.arange(len(at)))
    first, second = (0, len(at) - 1) if second - first < 2 else (first, second)
    step = points[int(second)] - points[int(first)]
    return step / max(float(np.hypot(*step)), 1e-9)


def _continuations(graph: Graph) -> Dict[Tuple[int, bool], Tuple[int, bool]]:
    """Which branch carries on after a node: (branch, leaves at its end) -> (next branch, is entered at its end)"""
    ends: Dict[int, List[Tuple[int, bool]]] = {node: [] for node in graph.nodes}
    for index, branch in enumerate(graph.branches):
        ends[branch.start].append((index, False))
        ends[branch.end].append((index, True))
    pairs = {}
    for found in ends.values():
        options = []
        for number, (first, first_end) in enumerate(found):
            for second, second_end in found[number + 1:]:
                if first == second:
                    continue
                one, two = graph.branches[first], graph.branches[second]
                bend = float(np.dot(_direction(one, first_end), _direction(two, second_end)))
                widths = np.median(one.radius), np.median(two.radius)
                options.append((bend + 0.6 * abs(float(np.log(widths[0] / max(widths[1], 0.1)))), (first, first_end), (second, second_end)))
        taken = set()
        for bend, one_end, two_end in sorted(options, key=lambda option: option[0]):
            limit = -0.35 if len(found) > 2 else 2.0
            if bend < limit and one_end not in taken and two_end not in taken:
                pairs[one_end], pairs[two_end] = two_end, one_end
                taken |= {one_end, two_end}
    return pairs


def _to_stroke(chain: List[Branch], degree: Dict[int, int], scale: float, size: Tuple[float, float]) -> Stroke:
    points, widths, nodes = [], [], []
    length = 0.0
    for number, branch in enumerate(chain):
        radius = _steady_radius(branch, degree[branch.start] > 1, degree[branch.end] > 1)
        nodes.append((branch.start, length / scale))
        length += branch.length
        points.append(branch.points if number == 0 else branch.points[1:])
        widths.append(radius if number == 0 else radius[1:])
    nodes.append((chain[-1].end, length / scale))
    line = (np.concatenate(points) + 0.5) / scale - np.array(size) / 2
    width = 2 * np.concatenate(widths) / scale
    closed = chain[0].start == chain[-1].end and len(line) > 8
    if len(line) == 1:
        line, width = np.repeat(line, 2, axis=0) + [[0, 0], [0.02, 0]], np.repeat(width, 2)
    return Stroke(line, width, closed, (degree[chain[0].start] <= 1, degree[chain[-1].end] <= 1), nodes)


def _steady_radius(branch: Branch, start_is_node: bool, end_is_node: bool) -> np.ndarray:
    """Where lines meet, the shape is wider than each of them."""
    at = positions(branch.points)
    good = np.ones(len(at), dtype=bool)
    typical = float(np.median(branch.radius))
    if start_is_node:
        good &= at > min(1.6 * typical, 0.4 * at[-1])
    if end_is_node:
        good &= at < at[-1] - min(1.6 * typical, 0.4 * at[-1])
    if not good.any():
        return np.full(len(at), float(branch.radius.min()))
    return np.interp(at, at[good], branch.radius[good])


# ------------------------------------------------------------------------------------------------------- nice strokes

def beautify(stroke: Stroke) -> Stroke:
    """Smooth curves, crisp corners and a steady width, if the line was drawn like that."""
    points, width = resample(stroke.points, stroke.width)
    typical = float(np.median(width))
    if stroke.closed:
        points[-1] = points[0]
    keep_width = np.percentile(width, 90) - np.percentile(width, 10) < 0.3 * typical
    width = np.full(len(width), typical) if keep_width else np.maximum(smooth(width, 1.2 / STEP, stroke.closed), 0.3)

    corners = find_corners(points, typical, stroke.closed)
    sigma = np.clip(0.28 * typical, 0.3, 0.8) / STEP
    tolerance = 0.06 + 0.09 * typical
    if stroke.closed and not corners:
        ellipse = fit_ellipse(points, tolerance)
        return replace(stroke, points=smooth(points, sigma, True) if ellipse is None else ellipse, width=width)
    if stroke.closed:
        # start at a corner
        first = corners[0][0]
        points = np.concatenate([points[first:], points[1:first + 1]])
        width = np.concatenate([width[first:], width[1:first + 1]])
        shift = positions(stroke.points)[-1] * first / (len(points) - 1)
        length = stroke.length
        stroke = replace(stroke, nodes=sorted(((node, (position - shift) % length) for node, position in stroke.nodes), key=lambda n: n[1]))
        corners = [(index - first, corner) for index, corner in corners] + [(len(points) - 1, corners[0][1])]
        places = corners
    else:
        places = [(0, points[0]), *corners, (len(points) - 1, points[-1])]

    # center lines take a shortcut close to a corner
    cut = max(1, int(round(0.45 * typical / STEP)))
    middles = []
    for (start, _place), (end, _next) in zip(places, places[1:]):
        first = start + (cut if start or stroke.closed else 1)
        last = end - (cut if end < len(points) - 1 or stroke.closed else 0)
        middles.append(points[first:last] if last > first else points[:0])
    lines = [fit_line(middle, tolerance) for middle in middles]
    knots = [place for _index, place in places]
    for index, knot in enumerate(knots):
        before = lines[index - 1] if index or stroke.closed else None
        after = lines[index if index < len(lines) else 0] if index < len(lines) or stroke.closed else None
        knots[index] = _meet(knot, before, after, typical)
    result = []
    for begin, corner, middle, line in zip(knots, knots[1:], middles, lines):
        part = resample(np.concatenate([[begin], middle, [corner]] if line is None else [[begin], [corner]]))[0]
        result.append(smooth(part, min(sigma, len(part) / 5)) if len(part) > 4 and line is None else part)
    curve = np.concatenate([result[0]] + [part[1:] for part in result[1:]])
    return replace(stroke, points=curve, width=np.interp(np.linspace(0, 1, len(curve)), np.linspace(0, 1, len(width)), width))


def fit_line(points: np.ndarray, tolerance: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """A point and the direction of the straight line, if the points are on one."""
    if len(points) < 4:
        return None
    middle = points.mean(axis=0)
    direction = np.linalg.svd(points - middle, full_matrices=False)[2][0]
    offsets = np.abs((points - middle) @ np.array([-direction[1], direction[0]]))
    # short lines are nearly always straight, so look closer
    limit = min(tolerance, 0.03 * path_length(points))
    return (middle, direction) if offsets.max() < limit else None


def _meet(point: np.ndarray, before: Optional[Tuple[np.ndarray, np.ndarray]], after: Optional[Tuple[np.ndarray, np.ndarray]],
          width: float) -> np.ndarray:
    """Put the end of a line on the straight lines it belongs to."""
    if before is not None and after is not None:
        matrix = np.stack([before[1], -after[1]], axis=-1)
        if abs(np.linalg.det(matrix)) > 0.25:
            crossing = before[0] + np.linalg.solve(matrix, after[0] - before[0])[0] * before[1]
            if np.hypot(*(crossing - point)) < width:
                return crossing
    for line in (before, after):
        if line is not None:
            point = line[0] + np.dot(point - line[0], line[1]) * line[1]
    return point


def fit_ellipse(points: np.ndarray, tolerance: float) -> Optional[np.ndarray]:
    """The circle or ellipse which a closed line was meant to be, with the same number of points."""
    if len(points) < 12:
        return None
    (x, y), axes, angle = cv2.fitEllipse(points[:-1].astype(np.float32))
    if min(axes) < 0.3 or max(axes) > 3 * min(axes) or not np.isfinite([x, y, *axes, angle]).all():
        return None
    if max(axes) < 1.06 * min(axes):
        axes = (sum(axes) / 2, sum(axes) / 2)
    turn = np.radians(angle)
    matrix = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    local = (points - (x, y)) @ matrix / (np.array(axes) / 2)
    distances = np.abs(np.hypot(local[:, 0], local[:, 1]) - 1) * min(axes) / 2
    if distances.max() > max(tolerance, 0.015 * max(axes)) or np.percentile(distances, 80) > 0.6 * tolerance:
        return None
    angles = np.unwrap(np.arctan2(local[:, 1], local[:, 0]))
    angles = np.linspace(angles[0], angles[0] + np.sign(angles[-1] - angles[0]) * 2 * np.pi, len(points))
    result = np.stack([np.cos(angles) * axes[0] / 2, np.sin(angles) * axes[1] / 2], axis=-1) @ matrix.T + (x, y)
    result[-1] = result[0]
    return result


def find_corners(points: np.ndarray, width: float, closed: bool = False) -> List[Tuple[int, np.ndarray]]:
    """Sharp corners of a center line (evenly spaced points) and where the corner really is."""
    count = len(points)
    near, far = max(1, int(round(0.45 * width / STEP))), max(3, int(round((0.45 * width + max(1.0 * width, 0.9)) / STEP)))
    if count < 2 * near + 4:
        return []
    found = []
    angles = np.zeros(count)
    lines: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for index in range(0 if closed else near + 2, count - 1 if closed else count - near - 2):
        if closed:
            before = points[(index - np.arange(near, far + 1)) % (count - 1)]
            after = points[(index + np.arange(near, far + 1)) % (count - 1)]
        else:
            before = points[max(0, index - far):index - near + 1][::-1]
            after = points[index + near:index + far + 1]
        if len(before) < 3 or len(after) < 3:
            continue
        incoming, outgoing = before[0] - before[-1], after[-1] - after[0]
        size = np.hypot(*incoming) * np.hypot(*outgoing)
        if size > 0:
            angles[index] = np.degrees(np.arccos(np.clip(np.dot(incoming, outgoing) / size, -1, 1)))
            lines[index] = before[0], incoming, after[0], outgoing
    while angles.max() > CORNER:
        index = int(angles.argmax())
        point, incoming, other, outgoing = lines[index]
        for offset in range(-far, far + 1):
            if closed or 0 <= index + offset < count:
                angles[(index + offset) % (count - 1 if closed else count)] = 0
        # where both lines meet if they carry on
        matrix = np.stack([incoming, -outgoing], axis=-1)
        corner = points[index]
        if abs(np.linalg.det(matrix)) > 1e-9:
            crossing = point + np.linalg.solve(matrix, other - point)[0] * incoming
            if np.hypot(*(crossing - points[index])) < 0.75 * width:
                corner = crossing
        found.append((index, corner))
    return sorted(found, key=lambda item: item[0])


def split_at_corners(stroke: Stroke) -> List[Stroke]:
    """Satin can't turn around a sharp corner: there are two columns, and the end of the first one is below the second one."""
    points = stroke.points
    length = positions(points)
    corners = [index for index, _corner in find_corners(points, stroke.typical_width, stroke.closed)]
    # find_corners works with steps, the exact corner is the point with the sharpest turn around it
    exact = set()
    for index in corners:
        nearby = range(max(1, index - 4), min(len(points) - 1, index + 5))
        exact.add(max(nearby, key=lambda i: _turn(points[i - 1], points[i], points[i + 1]), default=index))
    cuts = sorted(index for index in exact if 2 < index < len(points) - 3)
    if not cuts:
        return [stroke]
    parts = []
    for number, (start, end) in enumerate(zip([0, *cuts], [*cuts, len(points) - 1])):
        nodes = [(node, position - length[start]) for node, position in stroke.nodes if length[start] - 1e-6 <= position <= length[end] + 1e-6]
        # the first column has a round end, the second one starts at the corner
        free = (stroke.free[0] if start == 0 else False, stroke.free[1] if end == len(points) - 1 else True)
        parts.append(Stroke(points[start:end + 1], stroke.width[start:end + 1], False, free, nodes))
    if stroke.closed:
        parts[-1].free = (parts[-1].free[0], True)
    return parts


def _turn(before: np.ndarray, point: np.ndarray, after: np.ndarray) -> float:
    first, second = point - before, after - point
    return abs(float(np.arctan2(first[0] * second[1] - first[1] * second[0], np.dot(first, second))))


# ------------------------------------------------------------------------------------------------------------ stitches

def with_caps(stroke: Stroke) -> Stroke:
    """Lines were drawn with a round pen, so they are longer than their center line."""
    points, width = stroke.points, stroke.width
    if stroke.closed:
        return stroke
    for at_end in (False, True):
        if not stroke.free[at_end]:
            continue
        if at_end:
            points, width = points[::-1], width[::-1]
        radius = float(width[0]) / 2
        direction = points[0] - points[min(len(points) - 1, max(1, int(round(radius / STEP))))]
        direction /= max(float(np.hypot(*direction)), 1e-9)
        steps = np.array([0.86, 0.72, 0.5, 0.25])
        points = np.concatenate([points[0] + direction * radius * steps[:, None], points])
        width = np.concatenate([2 * radius * np.sqrt(1 - steps ** 2), width])
        if at_end:
            points, width = points[::-1], width[::-1]
    return replace(stroke, points=points, width=width)


def rails(stroke: Stroke) -> Tuple[np.ndarray, np.ndarray]:
    """Both edges of a line, with the same number of points."""
    direction = tangents(stroke.points, stroke.closed)
    normal = np.stack([-direction[:, 1], direction[:, 0]], axis=-1)
    half = stroke.width[:, None] / 2
    return _without_loops(stroke.points - normal * half, direction), _without_loops(stroke.points + normal * half, direction)


def _without_loops(rail: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """The inner edge of a tight curve runs backwards: let the needle turn around a single point there."""
    rail = rail.copy()
    for _round in range(len(rail)):
        backwards = np.sum(np.diff(rail, axis=0) * direction[:-1], axis=1) < -1e-6
        if not backwards.any():
            break
        start, end = _runs(backwards)[0]
        best = None
        # find where the part before crosses the part after
        for reach in range(0, 40):
            first, last = max(0, start - reach), min(len(rail) - 1, end + reach)
            crossing = _crossing(rail[first:start + 1], rail[end:last + 1])
            if crossing is not None:
                best = first + crossing[0], end + crossing[1], crossing[2]
                break
        if best is None:
            best = max(0, start - 1), min(len(rail) - 1, end + 1), rail[max(0, start - 1):end + 2].mean(axis=0)
            rail[best[0]:best[1] + 1] = best[2]
        else:
            rail[best[0] + 1:best[1] + 1] = best[2]
    return rail


def _crossing(one: np.ndarray, two: np.ndarray) -> Optional[Tuple[int, int, np.ndarray]]:
    if len(one) < 2 or len(two) < 2:
        return None
    start1, step1 = one[:-1, None], np.diff(one, axis=0)[:, None]
    start2, step2 = two[None, :-1], np.diff(two, axis=0)[None]
    cross = step1[..., 0] * step2[..., 1] - step1[..., 1] * step2[..., 0]
    delta = start2 - start1
    with np.errstate(divide="ignore", invalid="ignore"):
        at1 = (delta[..., 0] * step2[..., 1] - delta[..., 1] * step2[..., 0]) / cross
        at2 = (delta[..., 0] * step1[..., 1] - delta[..., 1] * step1[..., 0]) / cross
        hit = (np.abs(cross) > 1e-12) & (at1 >= 0) & (at1 <= 1) & (at2 >= 0) & (at2 <= 1)
    if not hit.any():
        return None
    row, column = (int(value) for value in np.argwhere(hit)[-1])
    return row, column, one[row] + at1[row, column] * step1[row, 0]


def path_data(points: np.ndarray, closed: bool = False) -> str:
    return "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in points) + (" Z" if closed else "")


def simplify(points: np.ndarray, tolerance: float) -> np.ndarray:
    return np.array(LineString(points).simplify(tolerance).coords)


def satin_shape(stroke: Stroke, color: str, params: Optional[Dict[str, str]] = None,
                edges: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Optional[ArtShape]:
    """A satin column with two rails and rungs."""
    left, right = edges or rails(stroke)
    if min(path_length(left), path_length(right)) < 0.3 or max(path_length(left), path_length(right)) < 0.5:
        return None
    spacing = max(1.5, 0.6 * stroke.typical_width)
    at_left, at_right = positions(left), positions(right)
    # rungs only where both sides have moved on
    rungs: List[int] = []
    last = 0
    for index in range(1, len(left) - 1):
        moved = min(at_left[index] - at_left[last], at_right[index] - at_right[last])
        rest = min(at_left[-1] - at_left[index], at_right[-1] - at_right[index])
        if moved > 0.15 and rest > 0.15 and (at_left[index] - at_left[last] + at_right[index] - at_right[last]) / 2 >= spacing:
            rungs.append(index)
            last = index
    if len(rungs) < 3:
        ready = [index for index in range(1, len(left) - 1) if min(at_left[index], at_right[index]) > 0.05
                 and min(at_left[-1] - at_left[index], at_right[-1] - at_right[index]) > 0.05]
        if len(ready) < 3:
            return None
        rungs = [ready[round(part * (len(ready) - 1))] for part in (0.2, 0.5, 0.8)]
        if len(set(rungs)) < 3:
            return None
    lines = [_unique(simplify(left, 0.02)), _unique(simplify(right, 0.02))]
    for index in rungs:
        across = right[index] - left[index]
        margin = 0.12 * across / max(float(np.hypot(*across)), 1e-9)
        lines.append(np.array([left[index] - margin, right[index] + margin]))
    outline = Polygon(np.concatenate([left, right[::-1]]))
    geometry = outline if edges and outline.is_valid else stroke.area()
    return ArtShape(color, " ".join(path_data(line) for line in lines), "satin", geometry, stroke.typical_width,
                    {"satin_column": "true", **(params or {})})


def _unique(points: np.ndarray) -> np.ndarray:
    keep = np.concatenate([[True], np.hypot(*np.diff(points, axis=0).T) > 0.005])
    return points[keep]


def run_shape(points: np.ndarray, color: str, repeats: int = 0, stitch_length: float = 2.2) -> Optional[ArtShape]:
    """repeats: how often each stitch is repeated, 2 makes a bold line of three threads"""
    if path_length(points) < 0.4:
        return None
    points = simplify(points, 0.04)
    params = {"running_stitch_length_mm": f"{stitch_length:g}", "running_stitch_tolerance_mm": "0.1"}
    if repeats:
        params["bean_stitch_repeats"] = str(repeats)
    return ArtShape(color, path_data(points), "run", LineString(points).buffer(0.2), 0.4, params)


# ------------------------------------------------------------------------------------------------- one way through all

@dataclass
class Line:
    """A stroke which is ready to be stitched, with everything that starts at it."""
    stroke: Stroke
    satin: bool
    # (position on this line, other line, does it touch with its end?)
    links: List[Tuple[float, int, bool]] = field(default_factory=list)


def part_of(points: np.ndarray, start: float, end: float) -> np.ndarray:
    """The part of a line between two positions, also backwards."""
    line = LineString(points)
    if abs(end - start) < 1e-6:
        return np.array(line.interpolate(start).coords)
    return np.array(substring(line, start, end).coords)


def trim_ends(strokes: List[Stroke]) -> List[Stroke]:
    """Lines which end at another line only overlap its edge, and not its whole width."""
    through: Dict[int, List[Tuple[int, float]]] = {}
    for index, stroke in enumerate(strokes):
        for node, position in stroke.nodes:
            if stroke.closed or 0.05 < position < stroke.length - 0.05:
                through.setdefault(node, []).append((index, stroke.typical_width))
    result = []
    for index, stroke in enumerate(strokes):
        points, width, nodes = stroke.points, stroke.width, list(stroke.nodes)
        for at_end in (False, True):
            if stroke.closed or not nodes:
                continue
            node = nodes[-1 if at_end else 0][0]
            crossed = [(other, other_width) for other, other_width in through.get(node, []) if other != index]
            if not crossed:
                continue
            other, other_width = max(crossed, key=lambda item: item[1])
            target = LineString(strokes[other].points)
            distances = np.array([target.distance(Point(point)) for point in points])
            if at_end:
                distances = distances[::-1]
            enter = int(np.argmax(distances > max(0.05, other_width / 2 - JOIN_OVERLAP)))
            if 0 < enter < len(points) - 4:
                if at_end:
                    points, width = points[:-enter], width[:-enter]
                else:
                    points, width = points[enter:], width[enter:]
        result.append(replace(stroke, points=points, width=width))
    return result


def stitch_lines(strokes: List[Stroke], color: str, fabric: Fabric, bold: bool = True) -> List[ArtShape]:  # noqa: C901
    """Stitch connected lines in one go.

    The needle walks along a line and visits everything which starts at it.  On the way back it covers the walked
    stitches with satin, so there is nothing to trim.
    """
    strokes = trim_ends(strokes)
    lines: List[Line] = []
    for stroke in strokes:
        is_satin = stroke.typical_width >= narrowest_satin(fabric)
        if is_satin:
            stroke = replace(stroke, width=np.maximum(stroke.width, fabric.min_satin_width * np.minimum(1, stroke.width / stroke.typical_width)))
            lines += [Line(with_caps(part), True) for part in split_at_corners(stroke)]
        else:
            lines.append(Line(stroke, False))
    _link(lines)

    shapes: List[ArtShape] = []
    waiting = set(range(len(lines)))

    def add(shape: Optional[ArtShape]) -> None:
        if shape is not None:
            shapes.append(shape)

    def visit(index: int, from_end: bool, entry: float, depth: int) -> None:
        """Start at one end and come back to it."""
        waiting.discard(index)
        line = lines[index]
        stroke, links = line.stroke, line.links
        if stroke.closed and entry > 0.1:
            stroke = _rotated(stroke, entry)
            links = [((position - entry) % stroke.length, other, end) for position, other, end in links]
        elif from_end:
            stroke = stroke.reversed()
            links = [(stroke.length - position, other, end) for position, other, end in links]
        length = stroke.length
        walked = 0.0
        # what starts at the far end comes first there
        for position, other, other_end in sorted(links, key=lambda link: link[0]):
            if other not in waiting or depth > 60:
                continue
            if position - walked > 0.4:
                add(run_shape(part_of(stroke.points, walked, position), color))
                walked = position
            visit(other, other_end, _entry(lines[other], stroke.points, position), depth + 1)
        has_walked = walked > 0.4
        if has_walked or depth > 0 or not line.satin:
            if length - walked > 0.4:
                add(run_shape(part_of(stroke.points, walked, length), color))
            has_walked = True
        back = stroke.reversed()
        if line.satin:
            shape = satin_shape(back, color, {"center_walk_underlay": "false"} if has_walked and fabric.satin_underlay == "center" else None)
            add(shape or run_shape(back.points, color, 2))
        else:
            add(run_shape(back.points, color, 2 if bold and stroke.typical_width > 0.55 else 0))

    while waiting:
        # start with the longest line which nothing else has reached
        index = max(waiting, key=lambda i: (lines[i].stroke.length * (1 + sum(end for _p, _o, end in lines[i].links) * 0), -i))
        visit(index, _better_start(lines[index]), 0.0, 0)
    return shapes


def narrowest_satin(fabric: Fabric) -> float:
    return max(0.6 * fabric.min_satin_width, 0.7)


def _better_start(line: Line) -> bool:
    """Start at the end where nothing else is."""
    length = line.stroke.length
    at_start = sum(position < 1 for position, _other, _end in line.links)
    at_end = sum(position > length - 1 for position, _other, _end in line.links)
    return at_end < at_start


def _entry(line: Line, points: np.ndarray, position: float) -> float:
    if not line.stroke.closed:
        return 0.0
    return float(LineString(line.stroke.points).project(LineString(points).interpolate(position)))


def _rotated(stroke: Stroke, start: float) -> Stroke:
    index = int(np.argmin(np.abs(positions(stroke.points) - start)))
    index = min(index, len(stroke.points) - 2)
    return replace(stroke, points=np.concatenate([stroke.points[index:], stroke.points[1:index + 1]]),
                   width=np.concatenate([stroke.width[index:], stroke.width[1:index + 1]]))


def _link(lines: List[Line]) -> None:
    """Which line starts or ends at which other line, and where."""
    curves = [LineString(line.stroke.points) for line in lines]
    for index, line in enumerate(lines):
        for other, other_line in enumerate(lines):
            if other == index or other_line.stroke.closed and line.stroke.closed:
                continue
            reach = (line.stroke.typical_width + other_line.stroke.typical_width) / 2 + 0.6
            if other_line.stroke.closed:
                ends = []
                if curves[index].distance(curves[other]) < reach:
                    # a ring can be entered everywhere, but only where it is really touched
                    for point in (line.stroke.points[0], line.stroke.points[-1]):
                        if curves[other].distance(Point(point)) < reach:
                            ends.append((Point(point), False))
            else:
                ends = [(Point(other_line.stroke.points[0]), False), (Point(other_line.stroke.points[-1]), True)]
            for point, is_end in ends:
                if curves[index].distance(point) < reach:
                    line.links.append((float(curves[index].project(point)), other, is_end))
                    break

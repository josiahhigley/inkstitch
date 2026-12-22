# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Find the lines of a drawing: the pen strokes a shape is made of, with their widths.

The middle line of a shape (medial axis) is the set of centers of the largest circles which fit in.  It comes from the
Voronoi diagram of points on the outline.  Where lines meet, those which go on straight are joined to one stroke and the
others end there, like someone would have drawn them.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import shapely
from shapely.geometry import MultiPoint, Polygon

from .trace import corners, gaussian, resample, turning

# distance of the points of a center line (mm)
STEP = 0.2

FREE = "free"
JOINT = "joint"


@dataclass
class Stroke:
    # center line with a point every STEP mm, and half of the width there
    points: np.ndarray
    radius: np.ndarray
    closed: bool = False
    # FREE: the line ends there, JOINT: it runs into an other line or into an area
    start: str = FREE
    end: str = FREE

    @property
    def length(self) -> float:
        points = np.concatenate([self.points, self.points[:1]]) if self.closed else self.points
        return float(np.hypot(*np.diff(points, axis=0).T).sum())

    @property
    def width(self) -> float:
        return float(np.median(self.radius)) * 2


@dataclass
class Axis:
    """The middle line as a graph."""
    points: np.ndarray
    radius: np.ndarray
    neighbours: Dict[int, Set[int]] = field(default_factory=dict)
    # where the line went on into a part which has been cut off
    cut: Set[int] = field(default_factory=set)

    def distance(self, first: int, second: int) -> float:
        return float(np.hypot(*(self.points[first] - self.points[second])))

    def remove(self, vertex: int) -> None:
        for other in self.neighbours.pop(vertex, set()):
            self.neighbours[other].discard(vertex)

    def chain(self, start: int, following: int) -> List[int]:
        """All vertices from a node over a neighbour to the next node (a vertex without exactly two neighbours)."""
        chain = [start, following]
        while len(self.neighbours[chain[-1]]) == 2 and chain[-1] != start:
            chain.append(next(vertex for vertex in self.neighbours[chain[-1]] if vertex != chain[-2]))
        return chain

    def chains(self) -> List[List[int]]:
        result = []
        seen: Set[Tuple[int, int]] = set()
        nodes = [vertex for vertex, others in self.neighbours.items() if len(others) != 2]
        for node in nodes:
            for following in self.neighbours[node]:
                if (node, following) not in seen:
                    chain = self.chain(node, following)
                    seen.add((chain[0], chain[1]))
                    seen.add((chain[-1], chain[-2]))
                    result.append(chain)
        visited = {vertex for chain in result for vertex in chain}
        for vertex, others in self.neighbours.items():
            if len(others) == 2 and vertex not in visited:
                chain = self.chain(vertex, next(iter(others)))
                visited.update(chain)
                result.append(chain)
        return result

    def length(self, chain: List[int]) -> float:
        return float(np.hypot(*np.diff(self.points[chain], axis=0).T).sum())


def medial_axis(polygon: Polygon, spacing: float) -> Axis:
    samples, rings, positions, lengths = [], [], [], []
    for number, ring in enumerate([polygon.exterior, *polygon.interiors]):
        points = resample(np.array(ring.coords)[:-1], spacing, True)
        samples.append(points)
        rings.append(np.full(len(points), number))
        positions.append(np.arange(len(points)) * ring.length / len(points))
        lengths.append(np.full(len(points), ring.length))
    sites, ring_of, position, length = (np.concatenate(values) for values in (samples, rings, positions, lengths))
    cells = shapely.get_parts(shapely.voronoi_polygons(MultiPoint(sites), ordered=True))
    coordinates, cell = shapely.get_coordinates(cells, return_index=True)
    vertices, index = np.unique(np.round(coordinates, 7), axis=0, return_inverse=True)
    index = index.ravel()
    same_cell = cell[:-1] == cell[1:]
    first, second, site = index[:-1][same_cell], index[1:][same_cell], cell[:-1][same_cell]
    low, high = np.minimum(first, second), np.maximum(first, second)
    order = np.lexsort((high, low))
    low, high, site = low[order], high[order], site[order]
    pairs = np.flatnonzero((low[:-1] == low[1:]) & (high[:-1] == high[1:]) & (low[:-1] != high[:-1]))
    low, high, site1, site2 = low[pairs], high[pairs], site[pairs], site[pairs + 1]

    shapely.prepare(polygon)
    inside = shapely.contains_xy(polygon, vertices[:, 0], vertices[:, 1])
    # an edge between two points which are close to each other on the outline only shows how bumpy the outline is
    along = np.abs(position[site1] - position[site2])
    along = np.minimum(along, length[site1] - along)
    chord = np.hypot(*(sites[site1] - sites[site2]).T)
    keep = inside[low] & inside[high] & ((ring_of[site1] != ring_of[site2]) | (along - chord > 0.35))
    low, high, site1 = low[keep], high[keep], site1[keep]
    radius = np.zeros(len(vertices))
    radius[low] = np.hypot(*(vertices[low] - sites[site1]).T)
    radius[high] = np.hypot(*(vertices[high] - sites[site1]).T)
    axis = Axis(vertices, radius)
    for start, end in zip(low.tolist(), high.tolist()):
        axis.neighbours.setdefault(start, set()).add(end)
        axis.neighbours.setdefault(end, set()).add(start)
    return axis


def prune(axis: Axis, share: float = 0.5, least: float = 0.3) -> None:
    """Remove the branches which only lead into corners and bumps."""
    while True:
        candidates: Dict[int, List[Tuple[float, List[int]]]] = {}
        for leaf in [vertex for vertex, others in axis.neighbours.items() if len(others) == 1]:
            chain = axis.chain(leaf, next(iter(axis.neighbours[leaf])))
            node = chain[-1]
            if len(axis.neighbours[node]) < 3:
                continue
            sticks_out = axis.length(chain) + axis.radius[leaf] - axis.radius[node]
            if sticks_out < max(share * axis.radius[node], least):
                candidates.setdefault(node, []).append((sticks_out, chain))
        if not candidates:
            return
        for node, branches in candidates.items():
            branches.sort(key=lambda branch: branch[0])
            # something has to stay
            for _length, chain in branches[:max(len(axis.neighbours[node]) - 1, 1)]:
                for vertex in chain[:-1]:
                    axis.remove(vertex)


def cut_areas(axis: Axis, max_width: float) -> np.ndarray:
    """Take the parts which are wider than max_width off the graph.  Returns their circles: x, y, radius."""
    thick = {vertex for vertex in axis.neighbours if axis.radius[vertex] > max_width / 2}
    circles: List[int] = []
    waiting = set(thick)
    while waiting:
        group = {waiting.pop()}
        frontier = list(group)
        while frontier:
            for other in axis.neighbours[frontier.pop()] & waiting:
                waiting.discard(other)
                group.add(other)
                frontier.append(other)
        length = sum(axis.distance(vertex, other) for vertex in group for other in axis.neighbours[vertex] & group) / 2
        # lines are a bit wider where they meet, that doesn't make them an area
        if length > 0.9 * max_width or max(axis.radius[vertex] for vertex in group) > 0.75 * max_width:
            circles += group
    if not circles:
        return np.empty((0, 3))
    centers, radius = axis.points[circles], axis.radius[circles]
    for vertex in list(axis.neighbours):
        if (np.hypot(*(centers - axis.points[vertex]).T) < radius).any():
            axis.cut.update(axis.neighbours[vertex])
            axis.remove(vertex)
            axis.cut.discard(vertex)
    axis.cut &= axis.neighbours.keys()
    for vertex in [vertex for vertex, others in axis.neighbours.items() if not others]:
        axis.remove(vertex)
    return np.column_stack([centers, radius])


@dataclass
class _End:
    chain: int
    # 0: the chain starts here, -1: it ends here
    side: int
    direction: np.ndarray
    width: float
    partner: Optional['_End'] = None
    # nothing goes on here, but this line is drawn through to the edge of the shape
    leads: bool = False


@dataclass
class _Junction:
    center: np.ndarray
    radius: float
    ends: List[_End] = field(default_factory=list)


def find_strokes(axis: Axis) -> List[Stroke]:
    chains = axis.chains()
    junctions = _junctions(axis, chains)
    used = {(end.chain, end.side): (junction, end) for junction in junctions for end in junction.ends}
    inner = {id(chain) for number, chain in enumerate(chains)
             if (number, 0) not in used and (number, -1) not in used and _is_link(axis, chain, junctions)}
    done: Set[int] = {number for number, chain in enumerate(chains) if id(chain) in inner}
    strokes: List[Stroke] = []
    starts = [(number, side) for number in range(len(chains)) for side in (0, -1)
              if number not in done and ((number, side) not in used or used[number, side][1].partner is None)]
    for number, side in starts + [(number, 0) for number in range(len(chains))]:
        if number in done:
            continue
        strokes += _follow(axis, chains, used, number, side, done)
    return strokes


def _is_link(axis: Axis, chain: List[int], junctions: List[_Junction]) -> bool:
    return len(axis.neighbours[chain[0]]) >= 3 and len(axis.neighbours[chain[-1]]) >= 3


def _junctions(axis: Axis, chains: List[List[int]]) -> List[_Junction]:
    group: Dict[int, int] = {vertex: vertex for vertex, others in axis.neighbours.items() if len(others) >= 3}

    def root(vertex: int) -> int:
        while group[vertex] != vertex:
            vertex = group[vertex]
        return vertex
    links = set()
    for number, chain in enumerate(chains):
        first, last = chain[0], chain[-1]
        if first in group and last in group and first != last:
            # where two lines cross at a flat angle the middle line has two junctions with a short link
            if axis.length(chain) < 0.95 * (axis.radius[first] + axis.radius[last]):
                group[root(first)] = root(last)
                links.add(number)
    members: Dict[int, List[int]] = {}
    for vertex in group:
        members.setdefault(root(vertex), []).append(vertex)
    junctions = []
    for key, vertices in members.items():
        center = axis.points[vertices].mean(axis=0)
        reach = max(float(axis.radius[vertex]) for vertex in vertices)
        spread = max(float(np.hypot(*(axis.points[vertex] - center))) for vertex in vertices)
        junction = _Junction(center, reach + spread * 0.5)
        for number, chain in enumerate(chains):
            if number in links:
                continue
            for side in (0, -1):
                if chain[side] in group and root(chain[side]) == key:
                    junction.ends.append(_end(axis, chains, number, side, junction))
        _pair(junction)
        junctions.append(junction)
    return junctions


def _oriented(axis: Axis, chain: List[int], side: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points, radii and distances of a chain, starting at the given side."""
    ordered = chain if side == 0 else chain[::-1]
    points, radius = axis.points[ordered], axis.radius[ordered]
    return points, radius, np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])


def _end(axis: Axis, chains: List[List[int]], number: int, side: int, junction: _Junction) -> _End:
    points, radius, distances = _oriented(axis, chains[number], side)
    from_center = np.hypot(*(points - junction.center).T)
    outside = (from_center > 0.9 * junction.radius) & (from_center < 3.0 * junction.radius)
    if outside.sum() >= 3 and distances[outside][-1] - distances[outside][0] > 0.4 * junction.radius:
        part = points[outside]
        direction = part[-1] - part[0]
        width = 2 * float(np.median(radius[outside]))
    else:
        direction = points[-1] - junction.center
        width = 2 * float(np.median(radius))
    return _End(number, side, direction / max(float(np.hypot(*direction)), 1e-9), width)


def _pair(junction: _Junction) -> None:
    """Which lines go on on the other side of the junction?"""
    options = []
    for first in range(len(junction.ends)):
        for second in range(first):
            end1, end2 = junction.ends[first], junction.ends[second]
            bend = 180 - np.degrees(np.arccos(np.clip(float(end1.direction @ end2.direction), -1, 1)))
            options.append((bend + 25 * abs(np.log(end1.width / end2.width)), bend, end1, end2))
    options.sort(key=lambda option: option[0])
    for score, bend, end1, end2 in options:
        if end1.partner is None and end2.partner is None and bend < 62 and score < 85:
            end1.partner, end2.partner = end2, end1
    if junction.ends and all(end.partner is None for end in junction.ends):
        max(junction.ends, key=lambda end: end.width).leads = True


def _follow(axis: Axis, chains: List[List[int]], used: Dict[Tuple[int, int], Tuple[_Junction, _End]],
            number: int, side: int, done: Set[int]) -> List[Stroke]:
    """Collect the chains which belong to one stroke."""
    points: List[np.ndarray] = []
    radii: List[np.ndarray] = []
    first = used.get((number, side))
    closed = False
    start_number, start_side = number, side
    while True:
        done.add(number)
        chain_points, chain_radius, _distances = _oriented(axis, chains[number], side)
        keep = np.ones(len(chain_points), dtype=bool)
        other_side = -1 if side == 0 else 0
        for key in ((number, side), (number, other_side)):
            if key in used:
                # close to a junction the middle line is pulled aside
                junction = used[key][0]
                keep &= np.hypot(*(chain_points - junction.center).T) > 0.95 * junction.radius
        if keep.sum() < 2:
            middle = len(keep) // 2
            keep[:] = False
            keep[max(middle - 1, 0):middle + 1] = True
        points.append(chain_points[keep])
        radii.append(chain_radius[keep])
        last = used.get((number, other_side))
        if last is None or last[1].partner is None:
            closed = last is None and first is None and chains[number][0] == chains[number][-1]
            break
        number, side = last[1].partner.chain, last[1].partner.side
        if number == start_number:
            closed = True
            break
        if number in done:
            break
    pieces = [np.column_stack([line, radius]) for line, radius in zip(points, radii)]
    values = pieces[0]
    for piece in pieces[1:]:
        values = np.concatenate([values, _bridge(values, piece), piece])
    if closed and first is not None:
        values = np.concatenate([values, _bridge(values, pieces[0])])
    ends = [(first, chains[start_number][start_side]), (last, chains[number][-1 if side == 0 else 0])]
    kinds = [(JOINT if vertex in axis.cut else FREE) if end is None else (FREE if end[1].leads else JOINT) for end, vertex in ends]
    return _finish(values[:, :2], values[:, 2], closed, kinds[0], kinds[1])


def _bridge(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """A smooth connection between two lines where a junction has been left out."""
    start, end = before[-1], after[0]
    gap = float(np.hypot(*(end[:2] - start[:2])))
    if gap < 2 * STEP:
        return np.empty((0, 3))

    def direction(line: np.ndarray) -> np.ndarray:
        # the first point which is far enough away shows the direction better than the closest one
        distances = np.hypot(*(line[:, :2] - line[0, :2]).T)
        far = np.flatnonzero(distances > 0.6 * gap)
        vector = line[far[0] if len(far) else -1, :2] - line[0, :2]
        return vector / max(float(np.hypot(*vector)), 1e-9)
    leave, arrive = -direction(before[::-1]), direction(after)
    t = np.linspace(0, 1, int(np.ceil(gap / STEP)) + 1)[1:-1, None]
    line = ((2 * t ** 3 - 3 * t ** 2 + 1) * start[:2] + (t ** 3 - 2 * t ** 2 + t) * gap * leave
            + (3 * t ** 2 - 2 * t ** 3) * end[:2] + (t ** 3 - t ** 2) * gap * arrive)
    return np.column_stack([line, (1 - t) * start[2] + t * end[2]])


def _finish(points: np.ndarray, radius: np.ndarray, closed: bool, start: str, end: str) -> List[Stroke]:
    """Smooth center lines, split at sharp corners."""
    if closed and np.hypot(*(points[0] - points[-1])) < 1e-6:
        points, radius = points[:-1], radius[:-1]
    values = np.column_stack([points, radius])
    values = _resample(values, STEP, closed)
    if len(values) < 3:
        return [Stroke(values[:, :2], values[:, 2], False, start, end)] if len(values) > 1 else []
    half = float(np.median(values[:, 2]))
    reach = max(1.6 * half, 0.8)
    sharp = _corners(gaussian(values[:, :2], 1.0, closed), reach, closed)
    if not sharp:
        return [_smooth(values, closed, start, end)]
    strokes = []
    drop = max(1, round(0.9 * half / STEP))
    count = len(values)
    borders = [(sharp[i], sharp[i + 1] if i + 1 < len(sharp) else sharp[0] + count) for i in range(len(sharp))] if closed else \
        list(zip([0] + sharp, sharp + [count - 1]))
    for index, (first, last) in enumerate(borders):
        at_corner = closed or index > 0, closed or index < len(borders) - 1
        # at each corner one line is drawn to the edge of the shape and the next one starts there
        begin = first + drop if at_corner[0] else first
        stop = last - drop if at_corner[1] else last
        if stop - begin < 1:
            begin, stop = (first + last) // 2, (first + last) // 2 + 1
        part = values[np.arange(begin, stop + 1) % count]
        strokes.append(_smooth(part, False, JOINT if at_corner[0] else start, FREE if at_corner[1] else end))
    return strokes


def _corners(points: np.ndarray, reach: float, closed: bool) -> List[int]:
    found = corners(points, STEP, reach, 58, closed, 0.35 * reach)
    if not found:
        return found
    near, far = round(0.35 * reach / STEP), max(2, round(reach / STEP))
    close, wide = turning(points, near, far, closed), turning(points, 2 * near, 2 * far, closed)
    # an arc turns twice as far in twice the distance, behind a corner the line goes straight on
    return [index for index in found if wide[index] < 1.5 * close[index]]


def _resample(values: np.ndarray, spacing: float, closed: bool) -> np.ndarray:
    if closed:
        values = np.concatenate([values, values[:1]])
    lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(values[:, :2], axis=0).T))])
    if lengths[-1] <= 0:
        return values[:1]
    count = max(int(round(lengths[-1] / spacing)), 1)
    positions = np.linspace(0, lengths[-1], count + 1)
    if closed:
        positions = positions[:-1]
    return np.stack([np.interp(positions, lengths, values[:, axis]) for axis in range(values.shape[1])], axis=1)


def _smooth(values: np.ndarray, closed: bool, start: str, end: str) -> Stroke:
    half = float(np.median(values[:, 2]))
    points = gaussian(values[:, :2], min(max(0.7 * half, 0.35), 1.4) / STEP, closed)
    radius = gaussian(values[:, 2:], max(half, 0.5) / STEP, closed)[:, 0]
    # lines which are nearly even were meant to be even
    if len(radius) > 4 and np.percentile(radius, 90) - np.percentile(radius, 10) < 0.22 * half:
        radius = np.full(len(radius), half)
    even = _resample(np.column_stack([points, radius]), STEP, closed)
    return Stroke(even[:, :2], even[:, 2], closed, start, end)

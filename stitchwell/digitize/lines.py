# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Outlines and other thin shapes: long continuous lines which are stitched without cutting the thread.

Everything which is connected is stitched in one go, like a person would do it: walk to the end of a branch with small
stitches and cover them with satin on the way back.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..artwork import ArtShape
from .curves import find_corners, lengths, resample, smooth_open_line, smooth_values
from .shapes import Maker
from .skeleton import Graph, center_lines

STEP_MM = 0.2


@dataclass
class Strand:
    """A line without branches.  Others may start at it."""
    # pixels, from the first to the last stop
    points: np.ndarray
    widths: np.ndarray
    # nodes on the way: index of the point and number of the node.  The first and the last point are always nodes.
    stops: List[Tuple[int, int]]
    satin: bool = True

    @property
    def length(self) -> float:
        return float(lengths(self.points)[-1])

    def turned(self) -> 'Strand':
        last = len(self.points) - 1
        return Strand(self.points[::-1], self.widths[::-1], [(last - index, node) for index, node in reversed(self.stops)], self.satin)

    def part(self, first: int, last: int) -> 'Strand':
        """From stop to stop."""
        start, end = self.stops[first][0], self.stops[last][0]
        return Strand(self.points[start:end + 1], self.widths[start:end + 1],
                      [(index - start, node) for index, node in self.stops[first:last + 1]], self.satin)


@dataclass
class LineArt:
    """All lines of a color which are connected with each other."""
    strands: List[Strand]
    # nodes where a line ends without meeting another one
    free: Dict[int, bool] = field(default_factory=dict)


def find_line_art(mask: np.ndarray, maker: Maker, min_length_mm: float = 1.5, satin_from: float = 0.55) -> List[LineArt]:
    """satin_from: lines are made of satin if they are at least this wide, compared with the narrowest satin the fabric allows."""
    ppm = maker.picture.pixels_per_mm
    graph, distance = center_lines(mask, 0.4 * ppm)
    strands = _strands(graph, distance, ppm)
    strands = [part for strand in strands for part in _split_at_corners(strand, graph, ppm)]
    result = []
    for group in _connected(strands):
        if sum(strand.length for strand in group) < min_length_mm * ppm:
            continue
        ends: Dict[int, int] = {}
        for strand in group:
            for position, (_index, node) in enumerate(strand.stops):
                ends[node] = ends.get(node, 0) + (1 if position in (0, len(strand.stops) - 1) else 2)
        art = LineArt(group, {node: count == 1 for node, count in ends.items()})
        for strand in group:
            _extend_to_tips(strand, art, mask, ppm)
            strand.satin = float(np.median(strand.widths)) / ppm >= satin_from * maker.fabric.min_satin_width
        result.append(art)
    return result


# -------------------------------------------------------------------------------------------------------- center lines

def _strands(graph: Graph, distance: np.ndarray, ppm: float) -> List[Strand]:
    """Connect the lines which go straight on at nodes."""
    height, width = distance.shape

    def radius_at(points: np.ndarray) -> np.ndarray:
        x, y = np.clip(points[:, 0].round().astype(int), 0, width - 1), np.clip(points[:, 1].round().astype(int), 0, height - 1)
        return distance[y, x]

    radii = {node: float(radius_at(position[None])[0]) for node, position in graph.nodes.items()}
    # every end of every edge: number of the edge, and whether it is its end
    at: Dict[int, List[Tuple[int, bool]]] = {}
    for number, edge in enumerate(graph.edges):
        at.setdefault(edge.start, []).append((number, False))
        at.setdefault(edge.end, []).append((number, True))
    partner: Dict[Tuple[int, bool], Tuple[int, bool]] = {}
    for node, ends in at.items():
        if len(ends) < 2:
            continue
        directions = {end: _direction(graph.edges[end[0]].points, end[1], radii[node]) for end in ends}
        pairs = sorted((float(directions[a] @ directions[b]), a, b) for i, a in enumerate(ends) for b in ends[i + 1:])
        for cosine, a, b in pairs:
            # the directions point away from the node: -1 is straight on
            if a not in partner and b not in partner and cosine < (-0.55 if len(ends) > 2 else 1.1):
                partner[a], partner[b] = b, a

    strands = []
    used = set()
    order = [end for end in ((number, is_end) for number in range(len(graph.edges)) for is_end in (False, True)) if end not in partner]
    order += [(number, False) for number in range(len(graph.edges))]
    for start in order:
        if start[0] in used:
            continue
        chain: List[Tuple[int, bool]] = []
        current: Optional[Tuple[int, bool]] = start
        while current is not None and current[0] not in used:
            used.add(current[0])
            chain.append(current)
            current = partner.get((current[0], not current[1]))
        strands.append(_join_edges(graph, chain, radii, radius_at, ppm))
    _attach(strands, graph)
    return [strand for strand in strands if len(strand.points) > 1]


def _direction(points: np.ndarray, from_end: bool, radius: float) -> np.ndarray:
    points = points[::-1] if from_end else points
    along = lengths(points)
    near, far = np.searchsorted(along, (1.2 * radius, 3.5 * radius + 3))
    first, last = points[min(near, len(points) - 2)], points[min(far, len(points) - 1)]
    vector = last - first
    return vector / max(float(np.hypot(*vector)), 1e-9)


def _join_edges(graph: Graph, chain: List[Tuple[int, bool]], radii: Dict[int, float], radius_at, ppm: float) -> Strand:
    points: List[np.ndarray] = []
    nodes: List[int] = []
    for number, is_reversed in chain:
        edge = graph.edges[number]
        line = edge.points[::-1] if is_reversed else edge.points
        nodes.append(edge.end if is_reversed else edge.start)
        points.append(line if not points else line[1:])
    last_number, last_reversed = chain[-1]
    nodes.append(graph.edges[last_number].start if last_reversed else graph.edges[last_number].end)
    line = np.vstack(points)
    widths = 2 * radius_at(line)

    # Where lines meet, the skeleton makes a bow and the shape seems to be wider
    along = lengths(line)
    good = np.ones(len(line), dtype=bool)
    keep = np.ones(len(line), dtype=bool)
    position = 0
    for index, node in enumerate(nodes):
        if index:
            position += len(points[index - 1]) - (1 if index == 1 else 0)
        if graph.degree(node) > 2:
            distance = np.abs(along - along[min(position, len(along) - 1)])
            good &= distance > 1.3 * radii[node]
            if 0 < index < len(nodes) - 1:
                keep &= distance > 0.9 * radii[node]
    keep[0] = keep[-1] = True
    if good.any():
        widths = np.interp(along, along[good], widths[good])
    if keep.sum() >= 2:
        line, widths = line[keep], widths[keep]
    return Strand(*_smoothed(line, widths, ppm), stops=[(0, nodes[0])] + [(-1, node) for node in nodes[1:-1]] + [(-2, nodes[-1])])


def _smoothed(line: np.ndarray, widths: np.ndarray, ppm: float) -> Tuple[np.ndarray, np.ndarray]:
    step = STEP_MM * ppm
    points, widths = resample(line, step, (widths,))
    middle_width = float(np.median(widths))
    sigma = (0.25 * ppm + 0.25 * middle_width) / step
    rough = smooth_open_line(points, 0.2 * ppm / step)
    corners = [0, *find_corners(rough, max(3, round((0.4 * ppm + 0.5 * middle_width) / step)), False, 40), len(points) - 1]
    pieces = [smooth_open_line(rough[start:end + 1], sigma) for start, end in zip(corners[:-1], corners[1:])]
    points = np.vstack([pieces[0], *(piece[1:] for piece in pieces[1:])])
    return points, np.maximum(smooth_values(widths, 1.0 * ppm / step), 1.0)


def _attach(strands: List[Strand], graph: Graph) -> None:
    """The nodes have to lie on the smooth lines, and lines which start at another line have to touch it."""
    for strand in strands:
        last = len(strand.points) - 1
        stops = []
        for index, node in strand.stops:
            if index == -1:
                index = int(np.argmin(np.hypot(*(strand.points - graph.nodes[node]).T)))
                index = min(max(index, 1), last - 1)
                if last > 1:
                    stops.append((index, node))
                    graph.nodes[node] = strand.points[index]
            else:
                stops.append((0 if index == 0 else last, node))
        strand.stops = sorted(stops)
    for strand in strands:
        points = strand.points
        fade = max(2, min(len(points) // 2, 8))
        for index, node in (strand.stops[0], strand.stops[-1]):
            shift = graph.nodes[node] - points[index]
            weights = np.clip(1 - np.abs(np.arange(len(points)) - index) / fade, 0, 1)
            points += shift * weights[:, None]


def _split_at_corners(strand: Strand, graph: Graph, ppm: float) -> List[Strand]:
    """Satin can't turn around a sharp corner, two pieces which meet there look better."""
    step = STEP_MM * ppm
    width = float(np.median(strand.widths))
    corners = find_corners(strand.points, max(3, round((0.6 * ppm + 0.45 * width) / step)), False, 66 if width > 1.8 * ppm else 95)
    margin = max(2, round(0.6 * width / step))
    inner = [index for index, _node in strand.stops]
    corner_nodes = set()
    for corner in corners:
        if margin <= corner <= len(strand.points) - 1 - margin and all(abs(corner - index) > margin for index in inner):
            node = max(graph.nodes) + 1
            graph.nodes[node] = strand.points[corner]
            strand.stops = sorted([*strand.stops, (int(corner), node)])
            inner.append(int(corner))
            corner_nodes.add(node)
    result = []
    first = 0
    for number, (_index, node) in enumerate(strand.stops):
        if number and (node in corner_nodes or number == len(strand.stops) - 1):
            result.append(strand.part(first, number))
            first = number
    return result


def _connected(strands: List[Strand]) -> List[List[Strand]]:
    groups: List[Tuple[set, List[Strand]]] = []
    for strand in strands:
        nodes = {node for _index, node in strand.stops}
        members = [strand]
        others = []
        for group in groups:
            if group[0] & nodes:
                nodes |= group[0]
                members = group[1] + members
            else:
                others.append(group)
        groups = [*others, (nodes, members)]
    return [members for _nodes, members in groups]


def _extend_to_tips(strand: Strand, art: LineArt, mask: np.ndarray, ppm: float) -> None:
    """Center lines end before the shape does.  The last stitches follow the tip."""
    for turn in range(2):
        node = strand.stops[-1][1]
        radius = strand.widths[-1] / 2
        if art.free.get(node) or _only_ends(art, node):
            points, widths = _tip(strand, mask, ppm, limit=1.5 * radius if art.free.get(node) else 0.95 * radius)
            strand.points = np.vstack([strand.points, points])
            strand.widths = np.concatenate([strand.widths, widths])
            if len(points):
                # the node stays where the lines meet, the end is behind it
                strand.stops[-1] = (len(strand.points) - 1, node)
        flipped = strand.turned()
        strand.points, strand.widths, strand.stops = flipped.points, flipped.widths, flipped.stops


def _only_ends(art: LineArt, node: int) -> bool:
    """No line goes on here, so nothing would cover a gap in the middle."""
    return not any(node == other for strand in art.strands for _index, other in strand.stops[1:-1])


def _tip(strand: Strand, mask: np.ndarray, ppm: float, limit: float) -> Tuple[np.ndarray, np.ndarray]:
    step = STEP_MM * ppm
    count = min(len(strand.points) - 1, max(2, round(0.8 * ppm / step)))
    direction = strand.points[-1] - strand.points[-1 - count]
    direction = direction / max(float(np.hypot(*direction)), 1e-9)
    across = np.array([direction[1], -direction[0]])
    height, width = mask.shape
    radius = strand.widths[-1] / 2
    points, widths = [], []
    for number in range(1, int(limit / step) + 1):
        point = strand.points[-1] + direction * step * number
        sides = []
        for side in (1, -1):
            reach = np.arange(0, radius + 1, 0.5)
            samples = (point + side * across * reach[:, None]).round().astype(int)
            visible = (samples[:, 0] >= 0) & (samples[:, 1] >= 0) & (samples[:, 0] < width) & (samples[:, 1] < height)
            covered = np.zeros(len(reach), dtype=bool)
            covered[visible] = mask[samples[visible, 1], samples[visible, 0]]
            sides.append(reach[-1] if covered.all() else reach[int(np.argmin(covered))])
        half = min(min(sides), radius)
        if half < max(0.6 * radius, 0.15 * ppm):
            break
        points.append(point)
        widths.append(2 * half)
    return np.array(points).reshape(-1, 2), np.array(widths)


# ------------------------------------------------------------------------------------------------------------ stitching

@dataclass
class _Tour:
    maker: Maker
    color: str
    art: LineArt
    shapes: List[ArtShape] = field(default_factory=list)
    # the line of small stitches which is not finished yet
    walk: List[np.ndarray] = field(default_factory=list)
    waiting: List[Strand] = field(default_factory=list)
    # nodes where a stripe of satin passes, and how wide it is
    passing: Dict[int, float] = field(default_factory=dict)


def stitch_lines(art: LineArt, color: str, maker: Maker) -> List[ArtShape]:
    """The shapes for connected lines, in an order without any jump."""
    first = _first_strand(art)
    tour = _Tour(maker, color, art, waiting=sorted((strand for strand in art.strands if strand is not first), key=lambda strand: -strand.length))
    _follow(tour, first if art.free.get(first.stops[0][1]) or not art.free.get(first.stops[-1][1]) else first.turned())
    _finish_walk(tour)
    return tour.shapes


def _first_strand(art: LineArt) -> Strand:
    """Start at a loose end of a long line."""
    def score(strand: Strand) -> float:
        loose = art.free.get(strand.stops[0][1], False) or art.free.get(strand.stops[-1][1], False)
        return strand.length * (1.5 if loose else 1.0)
    return max(art.strands, key=score)


def _follow(tour: _Tour, strand: Strand) -> None:
    """Walk along the strand, do everything which starts on the way, and come back with satin."""
    if strand.satin:
        for index, node in strand.stops[1:-1]:
            tour.passing[node] = float(strand.widths[index])
    for number, (index, node) in enumerate(strand.stops):
        if number:
            tour.walk.append(strand.points[strand.stops[number - 1][0]:index + 1])
        while True:
            branch = _next_branch(tour, node)
            if branch is None:
                break
            _follow(tour, branch)
    if strand.satin:
        points, widths = _without_covered_ends(strand, tour)
        shape = tour.maker.satin(tour.color, points[::-1], np.maximum(widths[::-1], _min_width(tour.maker)), own_underlay=False)
        if shape is not None:
            _finish_walk(tour)
            tour.shapes.append(shape)
            return
    tour.walk.append(strand.points[::-1])


def _min_width(maker: Maker) -> float:
    return maker.fabric.min_satin_width * maker.picture.pixels_per_mm


def _next_branch(tour: _Tour, node: int) -> Optional[Strand]:
    for position, strand in enumerate(tour.waiting):
        numbers = [number for number, (_index, other) in enumerate(strand.stops) if other == node]
        if not numbers:
            continue
        del tour.waiting[position]
        last = len(strand.stops) - 1
        if 0 in numbers:
            return strand
        if last in numbers:
            return strand.turned()
        # it goes on in both directions
        tour.waiting.insert(position, strand.part(numbers[0], last))
        return strand.part(0, numbers[0]).turned()
    return None


def _without_covered_ends(strand: Strand, tour: _Tour) -> Tuple[np.ndarray, np.ndarray]:
    """Where a line starts at the side of another one, the other one covers its first millimeters."""
    ppm = tour.maker.picture.pixels_per_mm
    along = lengths(strand.points)
    start, end = 0.0, along[-1]
    for is_end, (_index, node) in ((False, strand.stops[0]), (True, strand.stops[-1])):
        if node in tour.passing:
            hidden = max(0.0, max(tour.passing[node], _min_width(tour.maker)) / 2 - 0.6 * ppm)
            start, end = (start, along[-1] - hidden) if is_end else (hidden, end)
    if end - start < 0.8 * ppm:
        return strand.points, strand.widths
    keep = (along >= start) & (along <= end)
    return (strand.points[keep], strand.widths[keep]) if keep.sum() > 2 else (strand.points, strand.widths)


def _finish_walk(tour: _Tour) -> None:
    if not tour.walk:
        return
    points = np.vstack(tour.walk)
    tour.walk = []
    shape = tour.maker.run(tour.color, points)
    if shape is not None:
        tour.shapes.append(shape)

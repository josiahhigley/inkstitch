# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Outlines and other thin shapes: long continuous lines which are stitched without cutting the thread.

Everything which is connected is stitched in one go, like a person would do it: walk to the end of a branch with small
stitches and cover them with satin on the way back.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.ops import unary_union

from ..artwork import ArtShape
from .curves import find_corners, fit_ellipse, lengths, resample, smooth_closed_line, smooth_open_line, smooth_values, straighten, with_end
from .masks import grow
from .shapes import Maker
from .skeleton import Graph, center_lines, direction_from, radius_at

STEP_MM = 0.2
# Nobody sees that one line is this much wider than another one
ALIKE, ALIKE_BY_HAND = 1.15, 1.6
# The end of a line which turns more than this into a corner is wrong
CORNER_TURN = np.radians(12)


@dataclass
class Strand:
    """A line without branches.  Others may start at it."""
    # pixels, from the first to the last stop
    points: np.ndarray
    widths: np.ndarray
    # nodes on the way: index of the point and number of the node.  The first and the last point are always nodes.
    stops: List[Tuple[int, int]]
    satin: bool = True
    # number of points at the start and at the end where the width follows the tip
    ends: Tuple[int, int] = (0, 0)
    # At the ends the stripe can reach further to one side: how far its middle is on the right of the points
    shifts: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # how far it is from the nodes at both ends to the first place where the center is known (pixels)
    gaps: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if len(self.shifts) != len(self.points):
            self.shifts = np.zeros(len(self.points))

    @property
    def length(self) -> float:
        return float(lengths(self.points)[-1])

    @property
    def width(self) -> float:
        return float(np.median(self.widths))

    def turned(self) -> 'Strand':
        last = len(self.points) - 1
        return Strand(self.points[::-1], self.widths[::-1], [(last - index, node) for index, node in reversed(self.stops)], self.satin,
                      self.ends[::-1], -self.shifts[::-1])

    def part(self, first: int, last: int) -> 'Strand':
        """From stop to stop."""
        start, end = self.stops[first][0], self.stops[last][0]
        return Strand(self.points[start:end + 1], self.widths[start:end + 1],
                      [(index - start, node) for index, node in self.stops[first:last + 1]], self.satin,
                      (self.ends[0] if first == 0 else 0, self.ends[1] if last == len(self.stops) - 1 else 0), self.shifts[start:end + 1])


@dataclass
class LineArt:
    """All lines of a color which are connected with each other."""
    strands: List[Strand]
    # nodes where a line ends without meeting another one
    free: Dict[int, bool] = field(default_factory=dict)


def find_line_art(mask: np.ndarray, maker: Maker, min_length_mm: float = 1.5, solid: Optional[np.ndarray] = None,
                  hand_drawn: bool = False) -> List[LineArt]:
    """All lines are satin, see choose_kinds.

    solid: areas and lines of the same color.  Lines reach a little into the areas, so that they hold together.
    hand_drawn: lines are not meant to be straight, round or even.
    """
    ppm = maker.picture.pixels_per_mm
    graph, distance = center_lines(mask, (1.0 if hand_drawn else 0.4) * ppm)
    tolerance = 0.02 if hand_drawn else float(np.clip(1.2 * maker.picture.grain, 0.12, 0.4))
    near_areas = np.zeros(mask.shape, dtype=bool) if solid is None else grow(solid & ~mask, 0.5 * ppm)
    tracing = _Tracing(graph, distance, ppm, tolerance * ppm, [] if hand_drawn else _round_holes(mask, ppm), near_areas, hand_drawn)
    strands = [part for strand in tracing.strands() for part in _split_at_corners(strand, graph, ppm)]
    whole = mask if solid is None else mask | (solid & grow(mask, 0.9 * ppm))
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
            _extend_to_tips(strand, art, whole, ppm)
        result.append(art)
    strands = [strand for art in result for strand in art.strands]
    if hand_drawn:
        _lively_widths(strands, ppm)
    else:
        _same_widths(strands, ppm)
    return result


def choose_kinds(arts: Sequence[LineArt], narrowest: float, hand_drawn: bool = False) -> None:
    """Satin for wide lines, single stitches for thin ones.  Lines which look equally thick get the same kind, in all colors.

    narrowest: the width from which on lines are satin, in pixels.
    """
    strands = sorted((strand for art in arts for strand in art.strands), key=lambda strand: strand.width)
    if not strands:
        return
    # lines which are only a little wider than others belong to them
    groups = [[strands[0]]]
    for strand in strands[1:]:
        if strand.width > (ALIKE_BY_HAND if hand_drawn else ALIKE) * groups[-1][-1].width:
            groups.append([])
        groups[-1].append(strand)
    for group in groups:
        satin = sum(strand.length if strand.width >= narrowest else -strand.length for strand in group) > 0
        for strand in group:
            strand.satin = satin


def _lively_widths(strands: List[Strand], ppm: float) -> None:
    """Pen lines get thicker and thinner slowly.  Several of them over each other are not much bolder than a single one."""
    if not strands:
        return
    points = np.concatenate([strand.widths for strand in strands])
    widest = max(1.9 * ppm, 1.2 * float(np.median(points)))
    for strand in strands:
        inner = slice(strand.ends[0], len(strand.widths) - strand.ends[1])
        strand.widths[inner] = smooth_values(strand.widths[inner], 2.5 / STEP_MM)
        strand.widths = np.minimum(strand.widths, widest)


def _round_holes(mask: np.ndarray, ppm: float) -> List[np.ndarray]:
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    holes = [contour[:, 0].astype(float) for contour, position in zip(contours, hierarchy[0] if hierarchy is not None else []) if position[3] >= 0]
    found = [fit_ellipse(resample(np.vstack([hole, hole[:1]]), 0.3 * ppm)[0][:-1], 0.2 * ppm) for hole in holes if len(hole) > 6 * ppm]
    return [hole for hole in found if hole is not None]


# ------------------------------------------------------------------------------------------------------ from the graph

# The end of an edge: number of the edge, and whether it is its last point
End = Tuple[int, bool]


@dataclass
class _Tracing:
    """Makes smooth lines from the graph of a skeleton."""
    graph: Graph
    distance: np.ndarray
    ppm: float
    # lines which are not more off than this (pixels) are straight or round
    tolerance: float
    # closed outlines of holes which are circles or ellipses
    round_holes: List[np.ndarray]
    # areas of the same color, and what is next to them
    solid: np.ndarray
    hand_drawn: bool

    def strands(self) -> List[Strand]:
        partner = self._partners()
        used = set()
        ends = [(number, is_end) for number in range(len(self.graph.edges)) for is_end in (False, True)]
        self.radii = {node: float(radius_at(self.distance, position)[0]) for node, position in self.graph.nodes.items()}
        self.degrees = self.graph.degrees()
        strands = []
        for start in [end for end in ends if end not in partner] + [end for end in ends if not end[1]]:
            chain: List[End] = []
            current: Optional[End] = start
            while current is not None and current[0] not in used:
                used.add(current[0])
                chain.append(current)
                current = partner.get((current[0], not current[1]))
            if chain:
                strands.append(self._join_edges(chain))
        strands = [strand for strand in strands if len(strand.points) > 1]
        self._attach(strands)
        return strands

    def _partners(self) -> Dict[End, End]:
        """The lines which go straight on at nodes."""
        at: Dict[int, List[End]] = {}
        for number, edge in enumerate(self.graph.edges):
            at.setdefault(edge.start, []).append((number, False))
            at.setdefault(edge.end, []).append((number, True))
        partner = self._rings(at)
        for node, ends in at.items():
            radius = float(radius_at(self.distance, self.graph.nodes[node])[0])
            directions = {end: direction_from(self._from_end(end), radius) for end in ends}
            pairs = sorted((float(directions[a] @ directions[b]), a, b) for i, a in enumerate(ends) for b in ends[i + 1:])
            for cosine, first, second in pairs:
                # the directions point away from the node: -1 is straight on
                if first not in partner and second not in partner and cosine < (-0.55 if len(ends) > 2 else 1.1):
                    partner[first], partner[second] = second, first
        return partner

    def _rings(self, at: Dict[int, List[End]]) -> Dict[End, End]:
        """A circle stays a circle, whatever starts at it."""
        partner: Dict[End, End] = {}
        for hole in self.round_holes:
            members = [number for number, edge in enumerate(self.graph.edges) if self._runs_around(edge.points, hole)]
            for ends in at.values():
                ring = [end for end in ends if end[0] in members and end not in partner]
                if len(ring) == 2 and len(ends) > 2:
                    partner[ring[0]], partner[ring[1]] = ring[1], ring[0]
        return partner

    def _runs_around(self, points: np.ndarray, hole: np.ndarray) -> bool:
        away = np.hypot(*(points[:, None] - hole[None]).transpose(2, 0, 1)).min(axis=1)
        return bool(np.median(np.abs(away - radius_at(self.distance, points))) < 0.15 * self.ppm)

    def _from_end(self, end: End) -> np.ndarray:
        points = self.graph.edges[end[0]].points
        return points[::-1] if end[1] else points

    def _join_edges(self, chain: List[End]) -> Strand:
        nodes = [self.graph.edges[number].end if is_end else self.graph.edges[number].start for number, is_end in chain]
        number, is_end = chain[-1]
        nodes.append(self.graph.edges[number].start if is_end else self.graph.edges[number].end)
        pieces = [self._from_end(end) for end in chain]
        line = np.vstack([pieces[0], *(piece[1:] for piece in pieces[1:])])
        positions = np.cumsum([0, *(len(piece) - 1 for piece in pieces)])
        widths = 2 * radius_at(self.distance, line) - 0.5
        along = lengths(line)

        # Where lines meet, the skeleton makes a bow and the shape seems to be wider.  At loose ends it bends to a corner of the end.
        good = np.ones(len(line), dtype=bool)
        keep = np.ones(len(line), dtype=bool)
        blurred = widths > 1.2 * np.median(widths)
        for position, node in zip(positions, nodes):
            distance = np.abs(along - along[position])
            if self.degrees[node] > 2:
                # two lines can lie side by side for a while before they meet
                together = _run_with(blurred, position) & (distance < 4 * self.radii[node])
                good &= (distance > 1.3 * self.radii[node]) & ~together
                keep &= (distance > 1.1 * self.radii[node]) & ~together
                keep[position] = position in (0, len(line) - 1)
            elif self.degrees[node] == 1:
                half = float(np.median(widths)) / 2
                good &= distance > 1.2 * half
                keep &= distance > min(self._bent_part(line if position else line[::-1], half), 0.25 * along[-1])
        if good.any():
            widths = np.interp(along, along[good], widths[good])
        gaps = (0.0, 0.0)
        if keep.sum() >= 2:
            line, widths = line[keep], widths[keep]
            gaps = (float(np.hypot(*(line[1] - line[0]))), float(np.hypot(*(line[-1] - line[-2]))))
        if nodes[0] == nodes[-1] and self.degrees[nodes[0]] == 2 and len(chain) == 1:
            line, widths = self._closed(line, widths)
            self.graph.nodes[nodes[0]] = line[0]
        else:
            line, widths = self._smoothed(line, widths, nodes[0] == nodes[-1])
        return Strand(line, widths, stops=[(0, nodes[0])] + [(-1, node) for node in nodes[1:-1]] + [(-2, nodes[-1])], gaps=gaps)

    def _bent_part(self, line: np.ndarray, half: float) -> float:
        """How much of a loose end (the last points) doesn't follow the shape, because the skeleton goes to a corner of it."""
        x, y = line[-1].round().astype(int)
        if self.solid[max(0, y - 2):y + 3, max(0, x - 2):x + 3].any():
            return 1.2 * half
        left, top = np.floor(line[-1] - 3 * half - 3).astype(int)
        size = int(6 * half + 7)
        window = np.zeros((size, size), dtype=np.uint8)
        inner = self.distance[max(top, 0):max(top + size, 0), max(left, 0):max(left + size, 0)] > 0
        window[max(-top, 0):, max(-left, 0):][:inner.shape[0], :inner.shape[1]] = inner
        near = np.zeros(window.shape, dtype=np.uint8)
        cv2.circle(near, (size // 2, size // 2), round(1.7 * half), 1, -1)
        behind = lengths(line[::-1])[::-1]
        best, best_cost = 0.8 * half, np.inf
        for cut in (0.1 * half, 0.45 * half, 0.8 * half, 1.1 * half):
            part = line[behind >= cut]
            if len(part) < 4:
                break
            direction = -direction_from(part[::-1], 0.3 * half)
            path = np.vstack([part, part[-1] + direction * np.arange(0, 2 * half + 1)[:, None]])
            inside = radius_at(self.distance, path) > 0.75 * half
            path = path[:int(np.flatnonzero(inside)[-1]) + 1] if inside.any() else path
            stripe = np.zeros(window.shape, dtype=np.uint8)
            cv2.polylines(stripe, [(path - (left, top)).round().astype(np.int32)], False, 1, max(1, round(2 * half)))
            cost = np.count_nonzero((stripe != window) & (near > 0))
            if cost < 0.97 * best_cost:
                best, best_cost = cut, cost
        return best

    def _corner_size(self, width: float) -> int:
        return max(3, round((0.4 * self.ppm + 0.5 * width) / (STEP_MM * self.ppm)))

    def _closed(self, line: np.ndarray, widths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """A ring without anything which starts at it.  It begins at a corner, if there is one."""
        step = STEP_MM * self.ppm
        points, widths = resample(line, step, (widths,))
        widths = smooth_values(widths[:-1], self.ppm / step, True)
        round_line = fit_ellipse(points[:-1], 1.5 * self.tolerance)
        if round_line is not None:
            return np.vstack([round_line, round_line[:1]]), np.append(widths, widths[0])
        rough = smooth_values(points[:-1], 0.2 * self.ppm / step, True)
        corners = find_corners(rough, self._corner_size(float(np.median(widths))), True, 40)
        first = int(corners[0]) if len(corners) else 0
        points, widths = np.roll(points[:-1], -first, axis=0), np.roll(widths, -first)
        if not len(corners):
            sigma = (0.25 * self.ppm + 0.25 * float(np.median(widths))) / step
            points = smooth_closed_line(points, sigma)
            return np.vstack([points, points[:1]]), np.append(widths, widths[0])
        return self._smoothed(np.vstack([points, points[:1]]), np.append(widths, widths[0]))

    def _smoothed(self, line: np.ndarray, widths: np.ndarray, is_closed: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        step = STEP_MM * self.ppm
        points, widths = resample(line, step, (widths,))
        round_line = fit_ellipse(points[:-1], 2 * self.tolerance) if is_closed else None
        if round_line is not None:
            return np.vstack([round_line, round_line[:1]]), smooth_values(widths, 1.0 * self.ppm / step)
        middle_width = float(np.median(widths))
        sigma = ((0.7 if self.hand_drawn else 0.25) * self.ppm + 0.25 * middle_width) / step
        rough = smooth_open_line(points, (0.4 if self.hand_drawn else 0.2) * self.ppm / step)
        corners = [0, *find_corners(rough, self._corner_size(middle_width), False, 40), len(points) - 1]
        pieces = [smooth_open_line(rough[start:end + 1], sigma) for start, end in zip(corners[:-1], corners[1:])]
        pieces = straighten(pieces, self.tolerance, 0.3 * self.ppm + 0.1 * middle_width)
        points = np.vstack([pieces[0], *(piece[1:] for piece in pieces[1:])])
        widths = np.interp(np.linspace(0, 1, len(points)), np.linspace(0, 1, len(widths)), smooth_values(widths, 1.0 * self.ppm / step))
        return points, np.maximum(widths, 1.0)

    def _attach(self, strands: List[Strand]) -> None:
        """The nodes have to lie on the smooth lines, and lines which start at another line have to touch it."""
        nodes = self.graph.nodes
        for strand in strands:
            last = len(strand.points) - 1
            if strand.stops[0][1] == strand.stops[-1][1]:
                nodes[strand.stops[0][1]] = strand.points[0]
            stops = [(0, strand.stops[0][1]), (last, strand.stops[-1][1])]
            for _index, node in strand.stops[1:-1]:
                index = int(np.argmin(np.hypot(*(strand.points - self._aim(strands, strand, node)).T)))
                if last > 1:
                    stops.append((min(max(index, 1), last - 1), node))
                    nodes[node] = strand.points[stops[-1][0]]
            strand.stops = sorted(stops)
        for strand in strands:
            for index, node in (strand.stops[0], strand.stops[-1]):
                if self.degrees[node] > 1:
                    points = strand.points if index else strand.points[::-1]
                    points[:] = with_end(points, nodes[node])

    def _aim(self, strands: List[Strand], passing: Strand, node: int) -> np.ndarray:
        """Where a line which ends at a node of another line would hit it, if it went straight on."""
        position = self.graph.nodes[node]
        for strand in strands:
            for turned in (False, True):
                points, gap = (strand.points[::-1], strand.gaps[1]) if turned else (strand.points, strand.gaps[0])
                if strand is passing or strand.stops[-1 if turned else 0][1] != node or len(points) < 4:
                    continue
                first = min(int(np.searchsorted(lengths(points), gap)), len(points) - 2)
                direction = -direction_from(points[first:], 0)
                ahead = (passing.points - points[first]) @ direction
                off = np.abs((passing.points - points[first]) @ np.array([-direction[1], direction[0]]))
                near = (ahead > 0) & (np.hypot(*(passing.points - position).T) < 4 * self.radii[node])
                if near.any() and off[near].min() < self.radii[node]:
                    return passing.points[int(np.argmin(np.where(near, off, np.inf)))]
        return position


def _run_with(mask: np.ndarray, position: int) -> np.ndarray:
    """The part of a line around a position where the mask is set."""
    result = np.zeros(len(mask), dtype=bool)
    outside = np.flatnonzero(~mask)
    outside = outside[outside != position]
    before, after = outside[outside < position], outside[outside > position]
    result[before[-1] + 1 if len(before) else 0:after[0] if len(after) else len(mask)] = True
    return result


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


def _same_widths(strands: List[Strand], ppm: float) -> None:
    """Outlines look clean when they have the same width everywhere.  Lines which get thicker and thinner on purpose stay as they are."""
    even = []
    for strand in strands:
        middle = strand.widths[strand.ends[0]:len(strand.widths) - strand.ends[1]]
        if len(middle) > 2 and np.percentile(middle, 85) - np.percentile(middle, 15) < 0.18 * np.median(middle) + 0.15 * ppm:
            even.append((strand, float(np.median(middle))))
    if not even:
        return
    sizes = np.array([width for _strand, width in even])
    weights = np.array([strand.length for strand, _width in even])
    typical = max(sizes, key=lambda size: weights[np.abs(sizes - size) < 0.12 * size].sum())
    alike = np.abs(sizes - typical) < 0.12 * typical + 0.1 * ppm
    typical = float(np.average(sizes[alike], weights=weights[alike]))
    for (strand, width), is_typical in zip(even, alike):
        middle_part = slice(strand.ends[0], len(strand.widths) - strand.ends[1])
        strand.widths[middle_part] = typical if is_typical else width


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
    if _is_ring(strand):
        # the end covers the start
        count = min(len(strand.points) - 1, round(0.8 / STEP_MM))
        strand.points = np.vstack([strand.points, strand.points[1:count + 1]])
        strand.widths = np.concatenate([strand.widths, strand.widths[1:count + 1]])
        strand.shifts = np.zeros(len(strand.points))
        strand.stops[-1] = (len(strand.points) - 1, strand.stops[-1][1])
        return
    for _turn in range(2):
        node = strand.stops[-1][1]
        if art.free.get(node):
            _leave_corner(strand)
        radius = strand.widths[-1] / 2
        if art.free.get(node) or _only_ends(art, node):
            is_corner = sum(node in (other.stops[0][1], other.stops[-1][1]) for other in art.strands) < 3
            points, widths, shifts = _tip(strand, mask, ppm, 3 * radius + 0.5 * ppm if art.free.get(node) else (1.6 if is_corner else 1.0) * radius)
            strand.points = np.vstack([strand.points, points])
            strand.widths = np.concatenate([strand.widths, widths])
            strand.shifts = np.concatenate([strand.shifts, shifts])
            strand.ends = (strand.ends[0], len(points))
            # the node stays where the lines meet, the end is behind it
            strand.stops[-1] = (len(strand.points) - 1, node)
        flipped = strand.turned()
        strand.points, strand.widths, strand.stops, strand.ends, strand.shifts = (
            flipped.points, flipped.widths, flipped.stops, flipped.ends, flipped.shifts)


def _leave_corner(strand: Strand) -> None:
    """The center line of a stripe which is cut off at an angle turns into one of its corners, and the last stitches would turn with it."""
    to_end = lengths(strand.points)[-1] - lengths(strand.points)
    # it starts to turn earlier if the corner is sharper
    for size in (0.75, 1.2):
        parts = [np.flatnonzero(to_end >= part * size * strand.widths) for part in (1, 2, 3)]
        if not all(len(part) for part in parts):
            return
        last, middle, first = (int(part[-1]) for part in parts)
        if not strand.stops[-2][0] < last or not first < middle < last:
            return
        points = strand.points[[first, middle, last, -1]]
        directions = np.arctan2(*np.diff(points, axis=0).T[::-1])
        before, turn = np.abs((np.diff(directions) + np.pi) % (2 * np.pi) - np.pi)
        # a line which was bent before is meant to be round, and the end of a hook reaches farther to the side than the stripe
        aside = np.sin(turn) * np.hypot(*(points[3] - points[2]))
        if turn > max(CORNER_TURN, 3 * before) and aside < 0.5 * strand.widths[last]:
            strand.points, strand.widths, strand.shifts = (values[:last + 1] for values in (strand.points, strand.widths, strand.shifts))
            strand.stops[-1] = (last, strand.stops[-1][1])
            return


def _is_ring(strand: Strand) -> bool:
    """A closed line without a corner where it starts."""
    count = min(5, len(strand.points) // 4)
    if strand.stops[0][1] != strand.stops[-1][1] or not count:
        return False
    first, last = strand.points[count] - strand.points[0], strand.points[-1] - strand.points[-1 - count]
    return bool(first @ last > 0.7 * np.hypot(*first) * np.hypot(*last))


def _only_ends(art: LineArt, node: int) -> bool:
    """No line goes on here, so nothing would cover a gap in the middle."""
    return not any(node == other for strand in art.strands for _index, other in strand.stops[1:-1])


def _tip(strand: Strand, mask: np.ndarray, ppm: float, limit: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points behind the end of the strand, and the widths and shifts there."""
    step = STEP_MM * ppm
    radius = strand.widths[-1] / 2
    count = min(len(strand.points) - 1, max(2, round((0.5 * ppm + 0.7 * radius) / step)))
    direction = strand.points[-1] - strand.points[-1 - count]
    direction = direction / max(float(np.hypot(*direction)), 1e-9)
    across = np.array([direction[1], -direction[0]])
    points, widths, shifts = [], [], []
    for number in range(1, int(limit / step) + 1):
        point = strand.points[-1] + direction * step * number
        first, second = (_reach(mask, point, side * across, radius) for side in (1, -1))
        if first + second < max(0.8 * radius, 0.5 * ppm) or min(first, second) < 0.1 * radius:
            break
        points.append(point)
        widths.append(first + second)
        shifts.append((first - second) / 2)
    return np.array(points).reshape(-1, 2), np.array(widths), np.array(shifts)


def _reach(mask: np.ndarray, point: np.ndarray, direction: np.ndarray, limit: float) -> float:
    """How far the shape goes in this direction, in pixels."""
    reach = np.arange(0, limit + 0.5, 0.5)
    samples = (point + direction * reach[:, None]).round().astype(int)
    visible = (samples >= 0).all(axis=1) & (samples[:, 0] < mask.shape[1]) & (samples[:, 1] < mask.shape[0])
    covered = np.zeros(len(reach), dtype=bool)
    covered[visible] = mask[samples[visible, 1], samples[visible, 0]]
    return limit if covered.all() else float(reach[int(np.argmin(covered))])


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


def without_double_underlay(lines: Sequence[ArtShape], areas: Sequence[ArtShape]) -> None:
    """The stitches of an area hold the lines on top of it well enough.  More of them would only make it stiff."""
    below = unary_union([area.geometry.buffer(0) for area in areas])
    for line in lines:
        if line.role != "satin":
            continue
        share = line.geometry.intersection(below).area / line.geometry.area
        if share > 0.2:
            line.params["zigzag_underlay"] = "false"
        if share > 0.6:
            line.params["contour_underlay"] = "false"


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
    first, last = _hidden_part(strand, tour) if strand.satin else (0, len(strand.points))
    for number, (index, node) in enumerate(strand.stops):
        if number:
            tour.walk.append(strand.points[max(strand.stops[number - 1][0], first):min(index + 1, last)])
        while True:
            branch = _next_branch(tour, node)
            if branch is None:
                break
            _follow(tour, branch)
    if strand.satin:
        visible = _without_covered_ends(strand, tour).turned()
        shape = tour.maker.satin(tour.color, visible.points, _wide_enough(visible.widths, tour.maker), visible.shifts, own_underlay=False)
        if shape is not None:
            _finish_walk(tour)
            tour.shapes.append(shape)
            return
    tour.walk.append(strand.points[::-1])


def _min_width(maker: Maker) -> float:
    return maker.fabric.min_satin_width * maker.picture.pixels_per_mm


def _hidden_part(strand: Strand, tour: _Tour) -> Tuple[int, int]:
    """The small stitches must not look out at the loose ends of the satin."""
    inset = max(1, round(0.7 / STEP_MM))
    if len(strand.points) < 4 * inset:
        return 0, len(strand.points)
    start, end = (inset if tour.art.free.get(node) else count for (_index, node), count in zip((strand.stops[0], strand.stops[-1]), strand.ends))
    return start, len(strand.points) - end


def _wide_enough(widths: np.ndarray, maker: Maker) -> np.ndarray:
    """Thin satin sinks into the fabric.  Thread and compensation make lines a little bolder than they are in the picture."""
    narrowest, ppm = _min_width(maker), maker.picture.pixels_per_mm
    typical = float(np.median(widths))
    widths = widths * max((typical - min(0.35 * ppm, 0.15 * typical)) / typical, narrowest / typical)
    return np.maximum(widths, 0.6 * narrowest)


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


def _without_covered_ends(strand: Strand, tour: _Tour) -> Strand:
    """Where a line starts at the side of another one, the other one covers its first millimeters."""
    ppm = tour.maker.picture.pixels_per_mm
    along = lengths(strand.points)
    start, end = 0.0, along[-1]
    for is_end, (_index, node) in ((False, strand.stops[0]), (True, strand.stops[-1])):
        if node in tour.passing:
            hidden = max(0.0, max(tour.passing[node], _min_width(tour.maker)) / 2 - 0.6 * ppm)
            start, end = (start, along[-1] - hidden) if is_end else (hidden, end)
    if end - start < 0.8 * ppm:
        return strand
    keep = (along >= start) & (along <= end)
    return Strand(strand.points[keep], strand.widths[keep], [], shifts=strand.shifts[keep]) if keep.sum() > 2 else strand


def _finish_walk(tour: _Tour) -> None:
    if not tour.walk:
        return
    points = np.vstack(tour.walk)
    tour.walk = []
    shape = tour.maker.run(tour.color, points)
    if shape is not None:
        tour.shapes.append(shape)

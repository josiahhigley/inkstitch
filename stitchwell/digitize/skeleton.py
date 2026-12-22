# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The center lines of thin shapes, as a graph: lines which meet at nodes."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from .curves import lengths
from .masks import distance_inside

NEIGHBOURS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


@dataclass
class Edge:
    start: int
    end: int
    # x, y in pixels, from the start node to the end node
    points: np.ndarray
    # the points which were measured last, and their length
    _measured: Tuple[Optional[np.ndarray], float] = field(default=(None, 0.0), repr=False)

    @property
    def length(self) -> float:
        """Cleaning asks for it again and again, so it is only measured when there are other points."""
        if self._measured[0] is not self.points:
            self._measured = self.points, float(lengths(self.points)[-1])
        return self._measured[1]


@dataclass
class Graph:
    nodes: Dict[int, np.ndarray] = field(default_factory=dict)
    edges: List[Edge] = field(default_factory=list)

    def degrees(self) -> Dict[int, int]:
        """How many lines end at each node."""
        result = dict.fromkeys(self.nodes, 0)
        for edge in self.edges:
            result[edge.start] += 1
            result[edge.end] += 1
        return result


def _deletable() -> List[np.ndarray]:
    """Which pixels can go away without breaking the line (Zhang and Suen), for all 256 kinds of neighbours."""
    tables = [np.zeros(256, dtype=np.uint8), np.zeros(256, dtype=np.uint8)]
    for code in range(256):
        n = [(code >> bit) & 1 for bit in range(8)]
        changes = sum(n[i] == 0 and n[(i + 1) % 8] == 1 for i in range(8))
        if 2 <= sum(n) <= 6 and changes == 1:
            tables[0][code] = n[0] * n[2] * n[4] == 0 and n[2] * n[4] * n[6] == 0
            tables[1][code] = n[0] * n[2] * n[6] == 0 and n[0] * n[4] * n[6] == 0
    return tables


DELETABLE = _deletable()
CODE_KERNEL = np.zeros((3, 3), dtype=np.float32)
for _bit, (_dy, _dx) in enumerate(NEIGHBOURS):
    CODE_KERNEL[_dy + 1, _dx + 1] = 1 << _bit


def thin(mask: np.ndarray) -> np.ndarray:
    image = np.pad(mask.astype(np.uint8), 1)
    while True:
        before = int(np.count_nonzero(image))
        for table in DELETABLE:
            code = cv2.filter2D(image, cv2.CV_8U, CODE_KERNEL, borderType=cv2.BORDER_CONSTANT)
            image[(cv2.LUT(code, table) > 0) & (image > 0)] = 0
        if np.count_nonzero(image) == before:
            break
    return _without_stairs(image)[1:-1, 1:-1] > 0


def _without_stairs(image: np.ndarray) -> np.ndarray:
    """Remove the corner pixels of stairs, so that every pixel of a line has two neighbours."""
    code = cv2.filter2D(image, cv2.CV_8U, CODE_KERNEL, borderType=cv2.BORDER_CONSTANT)
    for y, x in np.argwhere(image > 0):
        n = [int(image[y + dy, x + dx]) for dy, dx in NEIGHBOURS] if code[y, x] else []
        if not n:
            continue
        for i in (0, 2, 4, 6):
            # two neighbours which touch each other diagonally are connected without this pixel
            if n[i] and n[(i + 2) % 8] and not any(n[(i + k) % 8] for k in (3, 4, 5, 6, 7) if (i + k) % 8 % 2 == 0 or k == 5):
                image[y, x] = 0
                break
    return image


Pixel = Tuple[int, int]


class _Tracer:
    """Follows the pixels of a skeleton from node to node."""

    def __init__(self, skeleton: np.ndarray):
        pixels = {(int(y), int(x)) for y, x in np.argwhere(skeleton)}
        self.neighbours = {(y, x): [(y + dy, x + dx) for dy, dx in NEIGHBOURS if (y + dy, x + dx) in pixels] for y, x in sorted(pixels)}
        self.graph = Graph()
        self.node_of: Dict[Pixel, int] = {}
        self.connected: Set[Pixel] = set()

    def trace(self) -> Graph:
        self._find_nodes()
        self.used = set(self.node_of)
        for pixel, number in list(self.node_of.items()):
            for step in self.neighbours[pixel]:
                if step in self.node_of:
                    self._connect(number, self.node_of[step])
                elif step not in self.used:
                    self._follow(number, pixel, step)
        for pixel in self.neighbours:
            if pixel not in self.used:
                self._follow_ring(pixel)
        return self.graph

    def _add_node(self, position: np.ndarray) -> int:
        number = len(self.graph.nodes)
        self.graph.nodes[number] = np.asarray(position, dtype=float)[::-1]
        return number

    def _find_nodes(self) -> None:
        # Pixels where lines meet are often several, they are one node together
        for pixel, neighbours in self.neighbours.items():
            if len(neighbours) <= 2 or pixel in self.node_of:
                continue
            cluster, waiting = {pixel}, [pixel]
            while waiting:
                more = [other for other in self.neighbours[waiting.pop()] if len(self.neighbours[other]) > 2 and other not in cluster]
                cluster.update(more)
                waiting += more
            number = self._add_node(np.mean(sorted(cluster), axis=0))
            self.node_of.update({member: number for member in cluster})
        for pixel, neighbours in self.neighbours.items():
            if len(neighbours) < 2:
                self.node_of[pixel] = self._add_node(np.array(pixel))

    def _connect(self, first: int, second: int) -> None:
        """Two nodes without any pixel between them."""
        if first != second and (first, second) not in self.connected and (second, first) not in self.connected:
            self.connected.add((first, second))
            self.graph.edges.append(Edge(first, second, np.array([self.graph.nodes[first], self.graph.nodes[second]])))

    def _follow(self, start: int, pixel: Pixel, step: Pixel) -> None:
        path, previous = [step], pixel
        self.used.add(step)
        end: Optional[int] = None
        while end is None:
            current = path[-1]
            options = [other for other in self.neighbours[current] if other != previous and (other not in self.used or other in self.node_of)]
            # don't go back to the start right away
            options = [other for other in options if not (len(path) < 3 and self.node_of.get(other) == start)] or options
            nodes = [other for other in options if other in self.node_of]
            if nodes:
                end = self.node_of[nodes[0]]
            elif options:
                previous = current
                self.used.add(options[0])
                path.append(options[0])
            else:
                end = self._add_node(np.array(current))
        points = np.array(path, dtype=float)[:, ::-1]
        self.graph.edges.append(Edge(start, end, np.vstack([self.graph.nodes[start], points, self.graph.nodes[end]])))

    def _follow_ring(self, pixel: Pixel) -> None:
        """A closed line without any node."""
        path = [pixel]
        self.used.add(pixel)
        while True:
            options = [other for other in self.neighbours[path[-1]] if other not in self.used]
            if not options:
                break
            self.used.add(options[0])
            path.append(options[0])
        if len(path) > 6:
            number = self._add_node(np.array(pixel))
            self.graph.edges.append(Edge(number, number, np.array([*path, pixel], dtype=float)[:, ::-1]))


def clean(graph: Graph, distance: np.ndarray, min_spur: float) -> Graph:
    """Remove the short branches which skeletons have at every bump, and join nodes which belong together."""
    thickest = float(distance.max())
    while _clean_one(graph, distance, min_spur, thickest) or _join_chains(graph):
        pass
    used = {node for edge in graph.edges for node in (edge.start, edge.end)}
    graph.nodes = {number: position for number, position in graph.nodes.items() if number in used}
    return graph


def radius_at(distance: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Half the width of the shape at some points."""
    points = np.asarray(points).reshape(-1, 2).round().astype(int)
    return distance[np.clip(points[:, 1], 0, distance.shape[0] - 1), np.clip(points[:, 0], 0, distance.shape[1] - 1)]


def _radius_of(distance: np.ndarray, node: np.ndarray) -> float:
    """radius_at for a single point, many times faster"""
    x, y = (min(max(round(value), 0), size - 1) for value, size in zip(node.tolist(), distance.shape[::-1]))
    return float(distance[y, x])


def _clean_one(graph: Graph, distance: np.ndarray, min_spur: float, thickest: float) -> bool:
    """thickest: no place of the shape has a bigger radius"""
    degrees = graph.degrees()
    for edge in sorted(graph.edges, key=lambda edge: edge.length):
        length = edge.length
        if length >= 2.5 * thickest + min_spur:
            # it is not a spur, and neither are all the longer ones
            break
        inner = max(_radius_of(distance, graph.nodes[edge.start]), _radius_of(distance, graph.nodes[edge.end]))
        ends = degrees[edge.start] == 1, degrees[edge.end] == 1
        is_spur = ends[0] != ends[1] and length < 1.25 * inner + min_spur
        is_tiny_loop = edge.start == edge.end and length < 2.5 * inner + min_spur and degrees[edge.start] > 2
        if is_spur and _join_fork(graph, edge, distance):
            return True
        if is_spur or is_tiny_loop:
            graph.edges = [other for other in graph.edges if other is not edge]
            return True
        if not any(ends) and edge.start != edge.end and length < 0.9 * inner:
            _join(graph, edge)
            return True
    return False


def _join(graph: Graph, edge: Edge) -> None:
    graph.edges = [other for other in graph.edges if other is not edge]
    middle = (graph.nodes[edge.start] + graph.nodes[edge.end]) / 2
    graph.nodes[edge.start] = middle
    for other in graph.edges:
        if other.end == edge.end:
            other.end = edge.start
        if other.start == edge.end:
            other.start = edge.start
        if other.start == edge.start:
            other.points = np.vstack([middle, other.points[1:]])
        if other.end == edge.start:
            other.points = np.vstack([other.points[:-1], middle])


def _join_chains(graph: Graph) -> bool:
    """Two lines which meet at a node without anything else are one line."""
    at: Dict[int, List[Edge]] = {}
    for edge in graph.edges:
        at.setdefault(edge.start, []).append(edge)
        at.setdefault(edge.end, []).append(edge)
    for node, edges in at.items():
        if len(edges) == 2 and edges[0] is not edges[1]:
            first, second = edges
            points = first.points if first.end == node else first.points[::-1]
            start = first.start if first.end == node else first.end
            more = second.points if second.start == node else second.points[::-1]
            end = second.end if second.start == node else second.start
            graph.edges = [edge for edge in graph.edges if edge is not first and edge is not second]
            graph.edges.append(Edge(start, end, np.vstack([points, more[1:]])))
            return True
    return False


def direction_from(points: np.ndarray, radius: float) -> np.ndarray:
    """Where a line goes to, seen from its first point.  The skeleton is bent where lines meet, so its first part doesn't count."""
    along = lengths(points)
    near, far = np.searchsorted(along, (1.2 * radius, 3.5 * radius + 3))
    first, last = points[min(near, len(points) - 2)], points[min(far, len(points) - 1)]
    vector = last - first
    return vector / max(float(np.hypot(*vector)), 1e-9)


def _join_fork(graph: Graph, stem: Edge, distance: np.ndarray) -> bool:
    """Two lines which meet at a corner cover each other near the tip, so the skeleton looks like a Y.  Both go on to the tip."""
    degrees = graph.degrees()
    node, tip = (stem.start, stem.end) if degrees[stem.end] == 1 else (stem.end, stem.start)
    if degrees[tip] != 1 or degrees[node] != 3:
        return False
    # both can be the ends of the same line
    others = [(edge, is_end) for edge in graph.edges if edge is not stem for is_end in (False, True) if node == (edge.end if is_end else edge.start)]
    lines = [edge.points[::-1] if is_end else edge.points for edge, is_end in others]
    inner = float(radius_at(distance, graph.nodes[node])[0])
    half = float(np.median(np.concatenate([radius_at(distance, line) for line in lines])))
    first, second = (direction_from(line, inner) for line in lines)
    middle = first + second
    # sine of half the angle between the lines: they are 120 degrees apart at most
    sine = float(np.hypot(*(first - second))) / 2
    path = stem.points if stem.start == node else stem.points[::-1]
    ahead = path[-1] - path[0]
    if sine > 0.87 or -(ahead @ middle) < 0.75 * np.hypot(*ahead) * np.hypot(*middle):
        return False
    if lengths(path)[-1] > 1.25 * half / max(sine, 0.1) + 1.5 * half:
        return False
    inside = np.flatnonzero(radius_at(distance, path) >= 0.95 * half)
    graph.nodes[node] = path[inside[-1]] if len(inside) else path[-1]
    for edge, is_end in others:
        line = edge.points[::-1] if is_end else edge.points
        line = np.vstack([graph.nodes[node], line[min(int(np.searchsorted(lengths(line), 1.2 * inner)), len(line) - 1):]])
        edge.points = line[::-1] if is_end else line
    graph.edges = [edge for edge in graph.edges if edge is not stem]
    return True


def center_lines(mask: np.ndarray, min_spur: float) -> Tuple[Graph, np.ndarray]:
    """The graph of a mask and the distance to the edge for every pixel."""
    distance = distance_inside(mask)
    graph = clean(_Tracer(thin(mask)).trace(), distance, min_spur)
    for edge in list(graph.edges):
        _join_fork(graph, edge, distance)
    return clean(graph, distance, min_spur), distance

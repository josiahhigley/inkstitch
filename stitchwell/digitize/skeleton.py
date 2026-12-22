# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The center lines of thin shapes, as a graph: lines which meet at nodes."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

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


@dataclass
class Graph:
    nodes: Dict[int, np.ndarray] = field(default_factory=dict)
    edges: List[Edge] = field(default_factory=list)

    def degree(self, node: int) -> int:
        return sum((edge.start == node) + (edge.end == node) for edge in self.edges)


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


def trace(skeleton: np.ndarray) -> Graph:
    """Follow the pixels from node to node."""
    pixels = {(int(y), int(x)) for y, x in np.argwhere(skeleton)}

    def around(pixel: Tuple[int, int]) -> List[Tuple[int, int]]:
        return [(pixel[0] + dy, pixel[1] + dx) for dy, dx in NEIGHBOURS if (pixel[0] + dy, pixel[1] + dx) in pixels]

    neighbours = {pixel: around(pixel) for pixel in pixels}
    graph = Graph()
    node_of: Dict[Tuple[int, int], int] = {}
    # Pixels where lines meet are often several, they are one node together
    for pixel in sorted(pixels):
        if len(neighbours[pixel]) <= 2 or pixel in node_of:
            continue
        cluster, waiting = [], [pixel]
        node_of[pixel] = number = len(graph.nodes)
        while waiting:
            current = waiting.pop()
            cluster.append(current)
            for other in neighbours[current]:
                if len(neighbours[other]) > 2 and other not in node_of:
                    node_of[other] = number
                    waiting.append(other)
        graph.nodes[number] = np.mean(cluster, axis=0)[::-1]
    for pixel in sorted(pixels):
        if len(neighbours[pixel]) < 2:
            node_of[pixel] = len(graph.nodes)
            graph.nodes[node_of[pixel]] = np.array(pixel[::-1], dtype=float)

    used = set(node_of)
    direct = set()
    for pixel, number in list(node_of.items()):
        for step in neighbours[pixel]:
            if step in node_of:
                other = node_of[step]
                if other != number and (other, number) not in direct:
                    direct.add((number, other))
                    graph.edges.append(Edge(number, other, np.array([graph.nodes[number], graph.nodes[other]])))
                continue
            if step in used:
                continue
            path, current, previous = [step], step, pixel
            used.add(step)
            end: Optional[int] = None
            while end is None:
                options = [other for other in neighbours[current] if other != previous and (other not in used or other in node_of)]
                # don't go back to the start right away
                options = [other for other in options if not (len(path) < 3 and node_of.get(other) == number)] or options
                nodes = [other for other in options if other in node_of]
                if nodes:
                    end = node_of[nodes[0]]
                elif options:
                    previous, current = current, options[0]
                    used.add(current)
                    path.append(current)
                else:
                    end = len(graph.nodes)
                    graph.nodes[end] = np.array(current[::-1], dtype=float)
            points = np.array([point[::-1] for point in path], dtype=float)
            graph.edges.append(Edge(number, end, np.vstack([graph.nodes[number], points, graph.nodes[end]])))

    # rings without any node
    for pixel in sorted(pixels):
        if pixel in used:
            continue
        path = [pixel]
        used.add(pixel)
        while True:
            options = [other for other in neighbours[path[-1]] if other not in used]
            if not options:
                break
            used.add(options[0])
            path.append(options[0])
        if len(path) > 6:
            number = len(graph.nodes)
            graph.nodes[number] = np.array(pixel[::-1], dtype=float)
            graph.edges.append(Edge(number, number, np.array([point[::-1] for point in [*path, pixel]], dtype=float)))
    return graph


def clean(graph: Graph, distance: np.ndarray, min_spur: float) -> Graph:
    """Remove the short branches which skeletons have at every bump, and join nodes which belong together."""

    def radius(node: int) -> float:
        x, y = graph.nodes[node]
        return float(distance[min(int(round(y)), distance.shape[0] - 1), min(int(round(x)), distance.shape[1] - 1)])

    changed = True
    while changed:
        changed = False
        degrees: Dict[int, int] = {}
        for edge in graph.edges:
            degrees[edge.start] = degrees.get(edge.start, 0) + 1
            degrees[edge.end] = degrees.get(edge.end, 0) + 1
        for edge in sorted(graph.edges, key=lambda edge: lengths(edge.points)[-1]):
            length = lengths(edge.points)[-1]
            inner = max(radius(edge.start), radius(edge.end))
            ends = degrees[edge.start] == 1, degrees[edge.end] == 1
            if ends[0] != ends[1] and length < 1.25 * inner + min_spur:
                graph.edges.remove(edge)
                changed = True
            elif not any(ends) and edge.start != edge.end and length < 0.9 * inner:
                _join(graph, edge)
                changed = True
            elif edge.start == edge.end and length < 2.5 * inner + min_spur and degrees[edge.start] > 2:
                graph.edges.remove(edge)
                changed = True
            if changed:
                break
        changed |= _join_chains(graph)
    used = {node for edge in graph.edges for node in (edge.start, edge.end)}
    graph.nodes = {number: position for number, position in graph.nodes.items() if number in used}
    return graph


def _join(graph: Graph, edge: Edge) -> None:
    graph.edges.remove(edge)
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
            graph.edges.append(Edge(start, end, np.vstack([points[:-1], more[1:]]) if len(points) > 1 else more))
            return True
    return False


def center_lines(mask: np.ndarray, min_spur: float) -> Tuple[Graph, np.ndarray]:
    """The graph of a mask and the distance to the edge for every pixel."""
    distance = distance_inside(mask)
    return clean(trace(thin(mask)), distance, min_spur), distance

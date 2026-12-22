# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The center lines of a shape as a graph: how a person would draw it with a pen."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

# clockwise, starting above
NEIGHBORS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def _tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which pixels can be removed (Zhang and Suen), for each combination of neighbors."""
    codes = np.arange(256)
    p = [(codes >> bit) & 1 for bit in range(8)]
    count = sum(p)
    crossings = sum((p[i] == 0) & (p[(i + 1) % 8] == 1) for i in range(8))
    simple = (crossings == 1) & (count >= 2) & (count <= 6)
    first = simple & (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0)
    second = simple & (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
    # stairs: a pixel between two neighbors which touch each other
    stairs = np.zeros(256, dtype=bool)
    for i in (0, 2, 4, 6):
        stairs |= (p[i] == 1) & (p[(i + 2) % 8] == 1) & (p[(i + 5) % 8] == 0) & (p[(i + 4) % 8] == 0) & (p[(i + 6) % 8] == 0)
    return first, second, stairs


FIRST, SECOND, STAIRS = _tables()


def thin(mask: np.ndarray) -> np.ndarray:
    """Lines with a width of one pixel in the middle of all parts."""
    padded = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask > 0
    pixels = padded.ravel()
    offsets = np.array([dy * padded.shape[1] + dx for dy, dx in NEIGHBORS])

    def codes(where: np.ndarray) -> np.ndarray:
        result = np.zeros(len(where), dtype=np.int64)
        for bit, offset in enumerate(offsets):
            result |= pixels[where + offset].astype(np.int64) << bit
        return result

    inside = np.flatnonzero(pixels)
    active = inside[codes(inside) != 255]
    waiting = np.zeros(pixels.shape, dtype=bool)
    while len(active):
        removed = []
        for table in (FIRST, SECOND):
            active = active[pixels[active] > 0]
            remove = active[table[codes(active)]]
            pixels[remove] = 0
            removed.append(remove)
        gone = np.concatenate(removed)
        if not len(gone):
            break
        # only what is next to a removed pixel can change
        around = (gone[:, None] + offsets[None]).ravel()
        around = around[pixels[around] > 0]
        waiting[around] = True
        active = np.flatnonzero(waiting) if len(around) > 50000 else np.unique(around)
        waiting[around] = False
    inside = np.flatnonzero(pixels)
    for where in inside[STAIRS[codes(inside)]]:
        if STAIRS[codes(np.array([where]))[0]]:
            pixels[where] = 0
    return padded[1:-1, 1:-1] > 0


@dataclass
class Branch:
    """A center line between two nodes.  points: (n, 2) x and y in pixels, radius: half the width at each point."""
    points: np.ndarray
    radius: np.ndarray
    start: int
    end: int

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.points, axis=0).T).sum())

    def reversed(self) -> 'Branch':
        return Branch(self.points[::-1], self.radius[::-1], self.end, self.start)


@dataclass
class Graph:
    nodes: Dict[int, np.ndarray] = field(default_factory=dict)
    branches: List[Branch] = field(default_factory=list)

    def degree(self) -> Dict[int, int]:
        result = {node: 0 for node in self.nodes}
        for branch in self.branches:
            result[branch.start] += 1
            result[branch.end] += 1
        return result


def build_graph(skeleton: np.ndarray, radius: np.ndarray) -> Graph:
    """radius: distance of each pixel to the edge of the shape"""
    ys, xs = np.nonzero(skeleton)
    pixels: Set[Tuple[int, int]] = set(zip(xs.tolist(), ys.tolist()))
    neighbors: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for x, y in pixels:
        found = []
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            if (x + dx, y + dy) in pixels:
                found.append((x + dx, y + dy))
        for dx, dy in ((1, -1), (1, 1), (-1, 1), (-1, -1)):
            # not if there is a way around the corner
            if (x + dx, y + dy) in pixels and (x + dx, y) not in pixels and (x, y + dy) not in pixels:
                found.append((x + dx, y + dy))
        neighbors[x, y] = found

    # neighboring pixels with several ways out are a single node
    graph = Graph()
    node_of: Dict[Tuple[int, int], int] = {}
    special = {pixel for pixel, found in neighbors.items() if len(found) != 2}
    for pixel in special:
        if pixel in node_of:
            continue
        cluster, stack = [], [pixel]
        node_of[pixel] = len(graph.nodes)
        while stack:
            current = stack.pop()
            cluster.append(current)
            for other in neighbors[current]:
                if other in special and other not in node_of and len(neighbors[other]) > 2 and len(neighbors[current]) > 2:
                    node_of[other] = len(graph.nodes)
                    stack.append(other)
        graph.nodes[len(graph.nodes)] = np.array(cluster, dtype=float).mean(axis=0)

    done: Set[Tuple[int, int]] = set()

    def follow(first: Tuple[int, int], second: Tuple[int, int]) -> List[Tuple[int, int]]:
        path = [first, second]
        while path[-1] not in special and path[-1] != first:
            done.add(path[-1])
            ways = [pixel for pixel in neighbors[path[-1]] if pixel != path[-2]]
            path.append(ways[0])
        return path

    def add(path: List[Tuple[int, int]], start: int, end: int) -> None:
        points = np.array(path, dtype=float)
        width = radius[points[:, 1].astype(int), points[:, 0].astype(int)].astype(float)
        points[0], points[-1] = graph.nodes[start], graph.nodes[end]
        graph.branches.append(Branch(points, width, start, end))

    for pixel in special:
        for other in neighbors[pixel]:
            if other in special:
                if node_of[pixel] < node_of[other]:
                    add([pixel, other], node_of[pixel], node_of[other])
            elif other not in done:
                path = follow(pixel, other)
                add(path, node_of[pixel], node_of[path[-1]])
    # closed lines without any node
    for pixel in pixels:
        if pixel not in done and pixel not in special:
            path = follow(pixel, neighbors[pixel][0])
            done.add(pixel)
            node = len(graph.nodes)
            graph.nodes[node] = np.array(pixel, dtype=float)
            add(path, node, node)
    return graph


def prune(graph: Graph, factor: float = 1.0, min_length: float = 3.0) -> None:
    """Remove the short whiskers which every corner of a shape gets, and join what was only divided by them."""
    while True:
        degree = graph.degree()
        whiskers = []
        for index, branch in enumerate(graph.branches):
            for node, tip in ((branch.start, branch.end), (branch.end, branch.start)):
                if degree[tip] == 1 and degree[node] > 2 and branch.start != branch.end:
                    at_node, at_tip = (branch.radius[0], branch.radius[-1]) if node == branch.start else (branch.radius[-1], branch.radius[0])
                    # how much of the shape would get lost
                    lost = branch.length + at_tip - at_node
                    if lost < max(min_length, factor * at_node * 0.5):
                        whiskers.append((lost, index, node))
        if not whiskers:
            break
        # only one for each node, the other ones may be the real end of a line then
        used: Set[int] = set()
        remove = set()
        for _lost, index, node in sorted(whiskers):
            if node not in used:
                used.add(node)
                remove.add(index)
        graph.branches = [branch for index, branch in enumerate(graph.branches) if index not in remove]
        join_simple_nodes(graph)
    join_simple_nodes(graph)


def join_simple_nodes(graph: Graph) -> None:
    """A node with two branches is not a node."""
    at_node: Dict[int, List[Branch]] = {node: [] for node in graph.nodes}
    for branch in graph.branches:
        at_node[branch.start].append(branch)
        if branch.end != branch.start:
            at_node[branch.end].append(branch)
        else:
            at_node[branch.end].append(branch)
    for node in list(graph.nodes):
        found = at_node[node]
        if not found:
            del graph.nodes[node], at_node[node]
        elif len(found) == 2 and found[0] is not found[1]:
            first, second = found
            if first.end != node:
                first = first.reversed()
            if second.start != node:
                second = second.reversed()
            joined = Branch(np.concatenate([first.points, second.points[1:]]), np.concatenate([first.radius, second.radius[1:]]),
                            first.start, second.end)
            for old in found:
                for end in {old.start, old.end}:
                    at_node[end] = [branch for branch in at_node[end] if branch is not old]
            at_node[joined.start].append(joined)
            at_node[joined.end].append(joined)
            del graph.nodes[node], at_node[node]
    branches: Dict[int, Branch] = {}
    for found in at_node.values():
        for branch in found:
            branches[id(branch)] = branch
    graph.branches = list(branches.values())


def shape_graph(mask: np.ndarray, distance: Optional[np.ndarray] = None) -> Graph:
    """Center lines of a mask.  The middle of the first pixel is (0, 0)."""
    padded = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask
    if distance is None:
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] - 0.5
    graph = build_graph(thin(mask), distance)
    prune(graph)
    return graph

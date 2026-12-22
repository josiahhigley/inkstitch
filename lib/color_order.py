# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Find the stitching order with the fewest thread changes."""

from collections import defaultdict
from heapq import heappop, heappush
from time import monotonic
from typing import (Dict, Hashable, Iterator, List, Optional, Sequence, Set,
                    Tuple)

# The search for the best order gives up being exact after this many steps or this much time.
MAX_SEARCH_STATES = 20000
MAX_SEARCH_SECONDS = 5.0

ColorPair = Tuple[Hashable, Hashable]


def count_color_changes(colors: Sequence[Hashable]) -> int:
    return sum(1 for previous, current in zip(colors, colors[1:]) if previous != current)


def color_sorted_order(colors: Sequence[ColorPair],  # noqa: C901
                       must_follow: Sequence[Set[int]],
                       previous_color: Optional[Hashable] = None,
                       next_color: Optional[Hashable] = None,
                       max_states: int = MAX_SEARCH_STATES) -> List[int]:
    """Find the stitching order with the fewest thread changes.

    colors:         the first and the last thread color of each item, in the current stitching order
    must_follow:    for each item the indices of the items which have to be stitched before it
    previous_color: the thread which is in use before the first item (None: nothing is stitched before)
    next_color:     the thread which is needed after the last item (None: nothing is stitched afterwards)

    Returns the item indices in their new stitching order.

    Stitching everything which is possible with the current thread before changing it never costs a thread
    change.  So the search only has to decide which thread comes next (A* search over the sets of stitched
    items).  Amongst the best orders it prefers the one which stays closest to the current order.
    """
    count = len(colors)
    bits = [1 << index for index in range(count)]
    everything = (1 << count) - 1
    blockers = [sum(bits[blocker] for blocker in must_follow[index]) for index in range(count)]

    # the items with a single color by color, and the items with more than one color
    plain: Dict[Hashable, List[int]] = defaultdict(list)
    mixed: List[int] = []
    for index, (first, last) in enumerate(colors):
        if first == last:
            plain[first].append(index)
        else:
            mixed.append(index)
    plain_bits = {color: sum(bits[index] for index in indices) for color, indices in plain.items()}
    mixed_bits_by_last_color: Dict[Hashable, int] = defaultdict(int)
    for index in mixed:
        mixed_bits_by_last_color[colors[index][1]] |= bits[index]

    def stitch_run(done: int, color: Optional[Hashable], order: Tuple[int, ...]) -> Tuple[int, Tuple[int, ...]]:
        # stitch everything which doesn't need a thread change
        indices = plain.get(color)
        if indices:
            run = []
            progress = True
            while progress:
                progress = False
                for index in indices:
                    if not done & bits[index] and not blockers[index] & ~done:
                        done |= bits[index]
                        run.append(index)
                        progress = True
            order += tuple(run)
        return done, order

    def next_steps(done: int, color: Optional[Hashable], order: Tuple[int, ...]) -> Iterator[Tuple[int, int, Hashable, Tuple[int, ...]]]:
        # carry on with an other thread color ...
        for first, indices in plain.items():
            if plain_bits[first] & ~done:
                for index in indices:
                    if not done & bits[index] and not blockers[index] & ~done:
                        new_done, new_order = stitch_run(done, first, order)
                        yield 0 if color is None or color == first else 1, new_done, first, new_order
                        break
        # ... or with an item which uses more than one color
        for index in mixed:
            if not done & bits[index] and not blockers[index] & ~done:
                first, last = colors[index]
                new_done, new_order = stitch_run(done | bits[index], last, order + (index,))
                yield 0 if color is None or color == first else 1, new_done, last, new_order

    def estimate(done: int, color: Optional[Hashable]) -> int:
        # Each remaining color needs at least one more thread change,
        # unless an item with more than one color ends with it.
        changes = sum(1 for plain_color, color_bits in plain_bits.items()
                      if color_bits & ~done and not mixed_bits_by_last_color.get(plain_color, 0) & ~done)
        if color is None:
            changes -= 1
        return max(changes, 0)

    def final_cost(color: Optional[Hashable]) -> int:
        return 0 if next_color is None or color is None or color == next_color else 1

    def finish_quickly(cost: int, done: int, color: Optional[Hashable], order: Tuple[int, ...]) -> Tuple[int, ...]:
        # always take the step which looks best
        while done != everything:
            steps = [(cost + step_cost + estimate(new_done, new_color), new_order, cost + step_cost, new_done, new_color)
                     for step_cost, new_done, new_color, new_order in next_steps(done, color, order)]
            if not steps:
                break
            _total, order, cost, done, color = min(steps, key=lambda step: step[:2])
        return order

    start_done, start_order = stitch_run(0, previous_color, ())
    queue: List[Tuple[int, Tuple[int, ...], int, int, Optional[Hashable]]] = [
        (estimate(start_done, previous_color), start_order, 0, start_done, previous_color)
    ]
    visited: Set[Tuple[int, Optional[Hashable]]] = set()
    best_order = start_order
    deadline = monotonic() + MAX_SEARCH_SECONDS

    while queue:
        _total, order, cost, done, color = heappop(queue)
        if done == everything:
            return list(order)
        if (done, color) in visited:
            continue
        visited.add((done, color))
        if len(order) > len(best_order):
            best_order = order

        if len(visited) > max_states or (len(visited) % 256 == 0 and monotonic() > deadline):
            best_order = finish_quickly(cost, done, color, order)
            break

        for step_cost, new_done, new_color, new_order in next_steps(done, color, order):
            new_cost = cost + step_cost
            if new_done == everything:
                new_cost += final_cost(new_color)
            heappush(queue, (new_cost + estimate(new_done, new_color), new_order, new_cost, new_done, new_color))

    # Either the search has been cut short, or must_follow is circular.  Keep what is left in its current order.
    stitched = set(best_order)
    return list(best_order) + [index for index in range(count) if index not in stitched]

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Turn a project into stitches.

Every item is split into units: the pieces which are stitched in one go.  The units are put into the order with the
fewest thread changes, and the stitch engine of Ink/Stitch does the rest.
"""

import json
import logging
from collections import OrderedDict
from copy import copy
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import inkex
import numpy as np
from inkex import Color
from lib.color_order import color_sorted_order
from lib.elements import SatinColumn, Stroke, nodes_to_elements
from lib.stitch_plan import StitchPlan, stitch_groups_to_stitch_plan
from lib.stitch_plan.stitch_group import StitchGroup
from lib.svg import PIXELS_PER_MM
from lib.svg.tags import INKSTITCH_ATTRIBS
from lib.threads.similar import CLOSE_COLORS, SIMILAR_COLORS, shared_threads
from lib.update import INKSTITCH_SVG_VERSION
from lib.utils import Point
from lib.utils.cache import forget_elements
from lib.utils.threading import ExitThread
from shapely import STRtree, box, dwithin, make_valid
from shapely.affinity import affine_transform, translate
from shapely.geometry import MultiLineString, Polygon
from shapely.geometry.base import BaseGeometry

from . import lettering
from .artwork import ArtShape, Artwork
from .designs import Design, load_design
from .fabrics import Fabric, get_fabric
from .machine import APPLIQUE_TAG
from .model import Item, Project, picture_settings, text_settings

logger = logging.getLogger(__name__)

# Units closer together than this are treated as stitched on top of each other
OVERLAP_MM = 0.5
# Cut the thread if it would travel further than this on top of the fabric
TRIM_DISTANCE_MM = 3.0
# Every stitch knows its item by a tag
ITEM_TAG = "item:"

LEFT_OUT = "A small part could not be stitched and has been left out."

SVG = f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkstitch="http://inkstitch.org/namespace">
<metadata><inkstitch:inkstitch_svg_version>{INKSTITCH_SVG_VERSION}</inkstitch:inkstitch_svg_version></metadata></svg>'''

SHARE_DISTANCES = {"exact": 0.0, "close": CLOSE_COLORS, "similar": SIMILAR_COLORS}


@dataclass
class Unit:
    """Something which is stitched in one go with one thread."""
    item: Item
    # the color in the original and the thread which is used for it
    source_color: str
    color: str
    # the covered area in pixels of the document
    geometry: BaseGeometry
    groups: List[StitchGroup] = field(default_factory=list)
    # elements which have to be stitched to get the groups
    nodes: List[inkex.BaseElement] = field(default_factory=list)
    # The machine has to stop after this unit, before the next one of the same item: this is a step of an applique.
    stop: bool = False
    # what the machine shows for this step instead of a thread, see APPLIQUE_ENTRIES
    applique: int = 0
    # the user has chosen the thread
    chosen: bool = False


@dataclass
class StitchedItem:
    """An item in the center of the hoop."""
    units: List[Unit] = field(default_factory=list)
    # mm, before rotation
    size: Tuple[float, float] = (0.0, 0.0)
    natural_size: Tuple[float, float] = (0.0, 0.0)
    errors: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    grade: str = ""
    advice: str = ""
    background_removed: bool = False

    @property
    def colors(self) -> List[str]:
        """The original colors in stitching order."""
        return list(dict.fromkeys(unit.source_color for unit in self.units))


@dataclass
class Stitched:
    """The result: what is sent to the machine and what the user has to know about it."""
    project: Project
    plan: Optional[StitchPlan] = None
    items: Dict[str, StitchedItem] = field(default_factory=dict)
    # everything in stitching order, see arrange
    units: List[Unit] = field(default_factory=list)


# Turns the picture of an item into artwork.  It is passed in, because it needs the uploaded files.
Digitizer = Callable[[Item, Fabric], Artwork]
FileFinder = Callable[[str], str]


class Engine:
    # items which are kept, so moving things or changing colors doesn't need new stitches
    CACHE_SIZE = 40

    def __init__(self, find_file: FileFinder, digitize: Digitizer):
        self.find_file = find_file
        self.digitize = digitize
        self._cache: "OrderedDict[str, StitchedItem]" = OrderedDict()

    def stitch(self, project: Project) -> Stitched:
        result = Stitched(project)
        for item in project.items:
            if not item.hidden:
                result.items[item.id] = self.stitch_item(item, get_fabric(project.fabric))
        result.units = arrange(project, result.items)
        groups: List[StitchGroup] = []
        for unit in result.units:
            unit_groups = _placed_groups(unit)
            if groups and groups[-1].color == unit_groups[0].color:
                _trim_if_far(groups[-1], unit_groups[0])
            groups += unit_groups
        if groups:
            result.plan = stitch_groups_to_stitch_plan(groups, collapse_len=TRIM_DISTANCE_MM, min_stitch_len=0.1)
        return result

    def stitch_item(self, item: Item, fabric: Fabric) -> StitchedItem:
        # position, name and threads don't change the stitches
        key = json.dumps([item.type, item.file, item.rotation, item.mirrored, item.width, item.settings, fabric.id], sort_keys=True)
        stitched_item = self._cache.pop(key, None)
        if stitched_item is None:
            stitched_item = self._stitch_item(replace(item, x=0.0, y=0.0), fabric)
        self._cache[key] = stitched_item
        while len(self._cache) > self.CACHE_SIZE:
            self._cache.popitem(last=False)
        return stitched_item

    def _stitch_item(self, item: Item, fabric: Fabric) -> StitchedItem:
        result = StitchedItem()
        try:
            {"design": self._stitch_design, "text": self._stitch_text}.get(item.type, self._stitch_picture)(item, fabric, result)
        except ExitThread:
            # there is a newer request, nobody waits for this one
            raise
        except Exception as error:
            logger.exception("item %s", item.id)
            result.errors.append(str(error) or type(error).__name__)
        last_group = None
        for unit in result.units:
            if unit.nodes:
                unit.groups = _stitch(unit, last_group, result)
                unit.nodes = []
            if unit.groups:
                last_group = unit.groups[-1]
        result.units = [unit for unit in result.units if unit.groups]
        forget_elements()
        return result

    def _stitch_design(self, item: Item, _fabric: Fabric, result: StitchedItem) -> None:
        design = load_design(self.find_file(item.file))
        scale = item.width / design.width if item.width and design.width else 1.0
        result.natural_size = (design.width, design.height)
        result.size = (design.width * scale, design.height * scale)
        result.units = _design_units(item, design, _placement(item) @ inkex.Transform(scale=scale * PIXELS_PER_MM))

    def _stitch_text(self, item: Item, fabric: Fabric, result: StitchedItem) -> None:
        text = lettering.stitch(text_settings(item), fabric, _placement(item))
        result.size = result.natural_size = (text.width, text.height)
        result.notes = text.notes
        result.units = _text_units(item, text)

    def _stitch_picture(self, item: Item, fabric: Fabric, result: StitchedItem) -> None:
        artwork = self.digitize(item, fabric)
        group = _new_group(_placement(item) @ inkex.Transform(scale=PIXELS_PER_MM))
        result.size = result.natural_size = (artwork.width, artwork.height)
        result.notes = list(artwork.notes)
        result.grade, result.advice = artwork.grade, artwork.advice
        result.background_removed = artwork.background_removed
        angles = picture_settings(item).angles
        result.units = [_shape_unit(item, shape, group, fabric, angles) for shape in artwork.shapes]


def _placement(item: Item) -> inkex.Transform:
    placement = inkex.Transform(rotate=item.rotation)
    if item.mirrored:
        placement @= inkex.Transform(scale=(-1, 1))
    return placement


def _new_group(transform: inkex.Transform) -> inkex.Group:
    group = inkex.Group()
    inkex.load_svg(SVG).getroot().append(group)
    group.transform = transform
    return group


def arrange(project: Project, items: Mapping[str, StitchedItem]) -> List[Unit]:
    """The units of all items at their places, with their threads and in stitching order."""
    units = [unit for item in project.items if item.id in items for unit in _place(items[item.id], item)]
    _share_threads(units, SHARE_DISTANCES.get(project.share_threads, 0.0))
    units = _in_stitching_order(_fabric_first(units), project.sort_colors)
    _find_stops(units)
    return units


def count_thread_changes(units: Sequence[Unit]) -> int:
    return sum(unit.stop or unit.color != next_unit.color for unit, next_unit in zip(units, units[1:]))


def _place(stitched_item: StitchedItem, item: Item) -> List[Unit]:
    """The units at the position and in the threads of the item.  Their groups are still in the center of the hoop."""
    units = []
    for unit in stitched_item.units:
        source = unit.source_color
        if source == lettering.FRAME_COLOR and source not in item.colors and item.colors.get(lettering.TEXT_COLOR):
            # a frame has the thread of the letters until it gets its own
            source = lettering.TEXT_COLOR
        chosen = source in item.colors
        color = item.colors[source] if chosen else unit.color
        if color is not None:
            units.append(replace(unit, item=item, color=color.lower(), chosen=chosen, applique=0 if chosen else unit.applique,
                                 geometry=translate(unit.geometry, item.x * PIXELS_PER_MM, item.y * PIXELS_PER_MM)))
    return units


def _placed_groups(unit: Unit) -> List[StitchGroup]:
    offset = Point(unit.item.x * PIXELS_PER_MM, unit.item.y * PIXELS_PER_MM)
    groups = []
    for group in unit.groups:
        group_copy = copy(group)
        group_copy.color = Color(unit.color)
        group_copy.stitches = [stitch.offset(offset) for stitch in group.stitches]
        group_copy.add_tag(ITEM_TAG + unit.item.id)
        if unit.applique:
            group_copy.add_tag(f"{APPLIQUE_TAG}{unit.applique}")
        groups.append(group_copy)
    groups[-1].stop_after = unit.stop
    return groups


# --------------------------------------------------------------------------------------------------- items to units

def _design_units(item: Item, design: Design, placement: inkex.Transform) -> List[Unit]:
    matrix = np.array(placement.matrix)
    units = []
    for block in design.blocks:
        groups = []
        for run in block.runs:
            points = run.points @ matrix[:, :2].T + matrix[:, 2]
            groups.append(StitchGroup(color=Color(block.color), stitches=[Point(x, y) for x, y in points],
                                      trim_after=run.trim))
        groups[-1].trim_after = False
        lines = MultiLineString([[tuple(point) for point in group.stitches] for group in groups])
        # the area between the stitches is covered too
        geometry = lines.buffer(0.4 * PIXELS_PER_MM, quad_segs=1).simplify(0.1 * PIXELS_PER_MM)
        if design.applique:
            # a piece of fabric will cover everything inside of the lines
            geometry = geometry.convex_hull
        units.append(Unit(item, block.color, block.color, geometry, groups=groups, stop=design.applique and block is not design.blocks[-1],
                          applique=block.applique))
    return units


def _text_units(item: Item, text: lettering.StitchedText) -> List[Unit]:
    return [Unit(item, layer.color, layer.thread, layer.shape, layer.groups) for layer in text.layers]


def _shape_unit(item: Item, shape: ArtShape, group: inkex.Group, fabric: Fabric, angles: Dict[str, float]) -> Unit:
    node = inkex.PathElement()
    node.set('d', shape.d)
    params: Dict[str, object] = dict(shape.params)
    if shape.role == "fill":
        node.style = inkex.Style({'fill': shape.color, 'fill-rule': 'evenodd', 'stroke': 'none'})
        angle = angles.get(shape.color, float(shape.params.get('angle', 0)))
        params = {**params, **_fill_params(fabric, angle)}
    else:
        width = shape.stroke_width or 0.3
        node.style = inkex.Style({'fill': 'none', 'stroke': shape.color, 'stroke-width': str(width)})
        if shape.role == "satin":
            params = {**_satin_params(fabric, params), **params}
    for name, value in params.items():
        node.set(INKSTITCH_ATTRIBS[name], str(value))
    group.append(node)
    a, c, e, b, d, f = np.array(node.composed_transform().matrix).flatten()
    geometry = affine_transform(shape.geometry, [a, c, b, d, e, f])
    return Unit(item, shape.color, shape.color, geometry, nodes=[node])


def _fill_params(fabric: Fabric, angle: float) -> Dict[str, object]:
    return {
        'angle': angle,
        'row_spacing_mm': fabric.fill_spacing,
        'max_stitch_length_mm': 3.5,
        'pull_compensation_mm': fabric.pull_compensation,
        'fill_underlay': 'true',
        'fill_underlay_angle': " ".join(f"{(angle + offset) % 180:g}" for offset in fabric.underlay_angles),
        'fill_underlay_row_spacing_mm': fabric.underlay_spacing,
        'fill_underlay_inset_mm': 0.4,
    }


def _satin_params(fabric: Fabric, params: Mapping[str, object]) -> Dict[str, object]:
    if params.get('satin_column'):
        return {
            'zigzag_spacing_mm': fabric.satin_spacing,
            'pull_compensation_mm': fabric.pull_compensation,
            # wide satin is split, long loose stitches catch on everything
            'max_stitch_length_mm': fabric.max_satin_width,
            'center_walk_underlay': str(fabric.satin_underlay == "center").lower(),
            'contour_underlay': str("contour" in fabric.satin_underlay).lower(),
            'zigzag_underlay': str("zigzag" in fabric.satin_underlay).lower(),
        }
    return {'stroke_method': 'zigzag_stitch', 'zigzag_spacing_mm': fabric.satin_spacing,
            'pull_compensation_mm': fabric.pull_compensation}


def _set_default(node: inkex.BaseElement, name: str, value: object) -> None:
    if node.get(INKSTITCH_ATTRIBS[name]) is None:
        node.set(INKSTITCH_ATTRIBS[name], str(value))


def _element_geometry(element) -> BaseGeometry:
    try:
        if isinstance(element, SatinColumn):
            rails = element.line_string_rails
            return make_valid(Polygon(list(rails[0].coords) + list(reversed(rails[1].coords))))
        if isinstance(element, Stroke):
            return element.as_multi_line_string().buffer(max(element.stroke_width, 0.4 * PIXELS_PER_MM) / 2)
        return element.shape
    except Exception:
        # good enough to find out what lies on top of what
        bounds = element.node.bounding_box(element.node.getparent().composed_transform())
        return box(bounds.left, bounds.top, bounds.right, bounds.bottom)


def _hex(color) -> str:
    rgb = Color(color or 'black').to('rgb')
    return "#%02x%02x%02x" % tuple(int(channel) for channel in list(rgb)[:3])


# ------------------------------------------------------------------------------------------------- threads and order

def rgb(color: str) -> Tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def _share_threads(units: List[Unit], max_distance: float) -> None:
    """Use one thread for the similar reds of different designs.  Colors the user has chosen stay as they are."""
    units = [unit for unit in units if not unit.applique]
    if max_distance <= 0:
        return
    replacements = shared_threads(((rgb(unit.color), unit.item.id) for unit in units), max_distance)
    for unit in units:
        replacement = replacements.get(rgb(unit.color))
        if replacement and not unit.chosen:
            unit.color = "#%02x%02x%02x" % replacement


def _fabric_first(units: List[Unit]) -> List[Unit]:
    """What is stitched inside of an applique before it is made disappears below the piece of fabric.  So it comes after the applique,
    even if it is further down in the project."""
    for item_id in dict.fromkeys(unit.item.id for unit in units if unit.stop):
        steps = [index for index, unit in enumerate(units) if unit.item.id == item_id]
        hidden = [index for index in range(steps[0]) if any(units[step].geometry.contains(units[index].geometry) for step in steps)]
        order = [index for index in range(steps[-1] + 1) if index not in hidden] + hidden
        units = [units[index] for index in order] + units[steps[-1] + 1:]
    return units


def _in_stitching_order(units: List[Unit], sort_colors: bool) -> List[Unit]:
    if len(units) < 2:
        return units
    must_follow = _must_follow(units)
    order = list(range(len(units)))
    if sort_colors:
        order = color_sorted_order([(unit.color, unit.color) for unit in units], must_follow)
    order = _shorten_travel(units, order, must_follow)
    return [units[index] for index in order]


def _find_stops(units: List[Unit]) -> None:
    """The machine stops for another thread anyway.  Between steps of an applique with the same thread it has to be told."""
    for index, unit in enumerate(units):
        following = units[index + 1:]
        if unit.stop:
            next_step = next((number for number, other in enumerate(following) if other.item is unit.item), None)
            unit.stop = next_step is not None and all(other.color == unit.color for other in following[:next_step + 1])
        if following and (unit.applique or following[0].applique):
            # the machine shows it as a step of its own
            unit.stop = True


def _must_follow(units: List[Unit]) -> List[Set[int]]:
    """For each unit the units which have to be stitched before, because it lies on top of them."""
    must_follow: List[Set[int]] = [set() for _unit in units]
    tolerance = OVERLAP_MM * PIXELS_PER_MM
    tree = STRtree([unit.geometry for unit in units])
    for index, unit in enumerate(units):
        for other in tree.query(unit.geometry, predicate='dwithin', distance=tolerance):
            if other < index and dwithin(unit.geometry, units[other].geometry, tolerance):
                must_follow[index].add(int(other))

    # The steps of an applique stay in their order
    for index, unit in enumerate(units):
        if unit.stop:
            for later in range(index + 1, len(units)):
                if units[later].item is unit.item:
                    must_follow[later].add(index)
    return must_follow


def _shorten_travel(units: List[Unit], order: List[int], must_follow: List[Set[int]]) -> List[int]:
    """Always go to the closest unit of the same color.  This saves trims and doesn't cost thread changes."""
    result: List[int] = []
    done: Set[int] = set()
    position = None
    start = 0
    while start < len(order):
        end = start
        while end < len(order) and units[order[end]].color == units[order[start]].color:
            end += 1
        waiting = order[start:end]
        while waiting:
            ready = [index for index in waiting if must_follow[index] <= done] or waiting[:1]
            index = ready[0] if position is None else min(ready, key=lambda i: units[i].geometry.distance(position))
            waiting.remove(index)
            done.add(index)
            result.append(index)
            position = units[index].geometry.centroid
        start = end
    return result


# ------------------------------------------------------------------------------------------------------- stitching

def _stitch(unit: Unit, last_group: Optional[StitchGroup], result: StitchedItem) -> List[StitchGroup]:
    groups: List[StitchGroup] = []
    for element in nodes_to_elements(unit.nodes):
        try:
            element_groups = [group for group in element.embroider(last_group) if group.stitches]
        except ExitThread:
            raise
        except (Exception, SystemExit) as error:
            logger.warning("element of %s: %s", unit.item.name or unit.item.id, error)
            if LEFT_OUT not in result.notes:
                result.notes.append(LEFT_OUT)
            continue
        for group in element_groups:
            if groups:
                _trim_if_far(groups[-1], group)
            groups.append(group)
            last_group = group
    return groups


def _trim_if_far(group: StitchGroup, next_group: StitchGroup) -> None:
    if (next_group.stitches[0] - group.stitches[-1]).length() > TRIM_DISTANCE_MM * PIXELS_PER_MM:
        group.trim_after = True

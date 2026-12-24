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
from collections import Counter, OrderedDict
from copy import copy
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from typing import Callable, Dict, Hashable, List, Mapping, Optional, Sequence, Set, Tuple

import inkex
import numpy as np
import shapely
from inkex import Color
from lib.color_order import color_sorted_order
from lib.elements import nodes_to_elements
from lib.stitch_plan import StitchPlan, stitch_groups_to_stitch_plan
from lib.stitch_plan.stitch_group import StitchGroup
from lib.svg import PIXELS_PER_MM
from lib.svg.tags import INKSTITCH_ATTRIBS
from lib.threads.similar import CLOSE_COLORS, SIMILAR_COLORS, shared_threads
from lib.update import INKSTITCH_SVG_VERSION
from lib.utils import Point
from lib.utils.cache import forget_elements
from lib.utils.threading import ExitThread
from shapely.affinity import affine_transform, translate
from shapely.geometry.base import BaseGeometry

from . import lettering
from .applique import Piece, is_tag, pieces_of
from .artwork import ArtShape, Artwork
from .designs import Design, DesignError, load_design
from .fabrics import Fabric, get_fabric
from .layers import OVERLAP_MM, shapes_below, with_fewer_thread_changes
from .machine import APPLIQUE_TAG
from .model import Item, Project, picture_settings, text_settings

logger = logging.getLogger(__name__)

# Cut the thread if it would travel further than this on top of the fabric
TRIM_DISTANCE_MM = 3.0
# Every stitch knows its item by a tag
ITEM_TAG = "item:"
# So much of something on an applique may be covered by its edge, for example the tip of a leaf
MAX_BELOW_EDGE = 0.15
# With so much of itself on the fabric of a tag something is meant to be on it, even if it reaches over the edge
ON_FABRIC = 0.1
# With more than this share of itself on the bare film in a notch something doesn't lie on the tag any more
IN_NOTCH = 0.05
# Lace holds what lies between its stitches if they are closer than this (mm)
LACE_GAP_MM = 4.0
# Something lies on two tags if the second one has more than this share of what the first one has
ON_SECOND_TAG = 0.25
# What comes before a tag and has less than this on it looks out behind it on purpose
MOSTLY_ON_IT = 0.5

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
    # which step of its applique this is
    step: int = 0
    # what the stitches of a step of an applique cover, its geometry is everything inside of its lines
    covered: Optional[BaseGeometry] = None


@dataclass
class OnApplique:
    """When something is stitched which lies on an applique."""
    applique: str
    # before this step of the applique, None: when it is finished
    before_step: Optional[int] = None
    # the user has decided about it
    chosen: bool = False
    # Before this step there is no fabric which is held
    first_step: int = 1
    # the step which holds a back, if there is one: whatever comes later goes through it.  None: nothing looks like that.
    back_step: Optional[int] = None
    # several steps could hold a back
    is_unclear: bool = False
    # It lies on a tag, but not all of it.  So it is stitched at the end, over the edge and through the back, unless somebody chooses a step.
    over_edge: bool = False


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
    # the pieces of fabric of an applique, their areas are in pixels of the document
    pieces: List[Piece] = field(default_factory=list)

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
    # for each item which lies on an applique when it is stitched
    on_applique: Dict[str, OnApplique] = field(default_factory=dict)
    # The width (mm) of designs which are hidden and have their natural size.  Nobody needs their stitches, but they stay on their tag.
    hidden_widths: Dict[str, float] = field(default_factory=dict)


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
            elif item.type == "design" and not item.width:
                result.hidden_widths[item.id] = self._natural_width(item)
        result.units = arrange(project, result.items, result.on_applique)
        groups: List[StitchGroup] = []
        for unit in result.units:
            unit_groups = _placed_groups(unit)
            if groups and groups[-1].color == unit_groups[0].color:
                _trim_if_far(groups[-1], unit_groups[0])
            groups += unit_groups
        if groups:
            result.plan = stitch_groups_to_stitch_plan(groups, collapse_len=TRIM_DISTANCE_MM, min_stitch_len=0.1)
        return result

    def _natural_width(self, item: Item) -> float:
        """In mm, or 0 if the file can't be read"""
        try:
            return load_design(self.find_file(item.file)).width
        except (DesignError, OSError):
            return 0.0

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
        placement = _placement(item) @ inkex.Transform(scale=scale * PIXELS_PER_MM)
        result.units = _design_units(item, design, placement)
        if design.applique:
            result.pieces = [replace(piece, area=_transformed(piece.area, placement)) for piece in pieces_of(design.blocks)]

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
        shapes = with_fewer_thread_changes(artwork.shapes, fabric.pull_compensation)
        result.units = [_shape_unit(item, shape, group, fabric, angles) for shape in shapes]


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


def arrange(project: Project, items: Mapping[str, StitchedItem], on_applique: Optional[Dict[str, OnApplique]] = None) -> List[Unit]:
    """The units of all items at their places, with their threads and in stitching order.

    on_applique: here it tells about the items which lie on an applique
    """
    units = [unit for item in project.items if item.id in items for unit in _place(items[item.id], item)]
    _share_threads(units, SHARE_DISTANCES.get(project.share_threads, 0.0))
    found: Dict[str, OnApplique] = {} if on_applique is None else on_applique
    units = _in_stitching_order(_fabric_first(units, items, project.fabric == "film", found), project.sort_colors, items, found)
    _find_stops(units, items, found)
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
        key = item.key_of(source)
        chosen = key is not None
        color = unit.color if key is None else item.colors[key]
        if color is not None:
            units.append(replace(unit, item=item, color=color.lower(), chosen=chosen, applique=0 if chosen else unit.applique,
                                 geometry=_moved(unit.geometry, item), covered=unit.covered and _moved(unit.covered, item)))
    return units


def _moved(area: BaseGeometry, item: Item) -> BaseGeometry:
    """From the center of the hoop to the place of the item"""
    return translate(area, item.x * PIXELS_PER_MM, item.y * PIXELS_PER_MM)


def outline_of(steps: List[Unit], applique: StitchedItem, is_film: bool) -> BaseGeometry:
    """Everything up to the edge of an applique.  If a file has two tags, what lies between them isn't on a tag."""
    fabrics = shapely.get_parts(fabric_of(applique, steps[0].item)) if is_tag(applique.pieces, is_film) else ()
    if len(fabrics) < 2:
        return shapely.union_all([step.geometry for step in steps]).convex_hull
    stitches = shapely.get_parts(shapely.union_all([step.covered for step in steps]))
    closest = shapely.distance(stitches[:, None], fabrics[None]).argmin(axis=1)
    return shapely.union_all([shapely.union_all([fabric, *stitches[closest == number]]).convex_hull for number, fabric in enumerate(fabrics)])


def fabric_of(applique: StitchedItem, item: Item) -> BaseGeometry:
    """Where the pieces of fabric of an applique lie, without their edge"""
    return _moved(shapely.union_all([piece.area for piece in applique.pieces]), item)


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
    colors = Counter(block.color for block in design.blocks)
    for step, block in enumerate(design.blocks):
        groups = []
        for run in block.runs:
            points = run.points @ matrix[:, :2].T + matrix[:, 2]
            groups.append(StitchGroup(color=Color(block.color), stitches=[Point(x, y) for x, y in points],
                                      trim_after=run.trim))
        groups[-1].trim_after = False
        unit = Unit(item, block.color, block.color, _transformed(block.area, placement), groups=groups)
        if design.applique:
            unit.stop, unit.applique, unit.step, unit.covered = step < len(design.blocks) - 1, block.applique, step, unit.geometry
            if colors[block.color] > 1:
                # each step can get a thread of its own
                unit.source_color = f"{block.color}/{step}"
            # a piece of fabric will cover everything inside of the lines
            unit.geometry = unit.geometry.convex_hull
        units.append(unit)
    return units


def _transformed(area: BaseGeometry, transform: inkex.Transform) -> BaseGeometry:
    matrix = np.array(transform.matrix)
    return affine_transform(area, [*matrix[:, :2].ravel(), *matrix[:, 2]])


def _text_units(item: Item, text: lettering.StitchedText) -> List[Unit]:
    return [Unit(item, layer.color, layer.thread, layer.shape, layer.groups) for layer in text.layers]


def _shape_unit(item: Item, shape: ArtShape, group: inkex.Group, fabric: Fabric, angles: Dict[str, float]) -> Unit:
    node = inkex.PathElement()
    node.set('d', shape.d)
    params: Dict[str, object] = dict(shape.params)
    if shape.role == "fill":
        node.style = inkex.Style({'fill': shape.color, 'fill-rule': 'evenodd', 'stroke': 'none'})
        angle = angles.get(shape.color, float(shape.params.get('angle', 0)))
        # photos ask for looser rows, the angle can be chosen for each color
        params = {**_fill_params(fabric, angle), **params, 'angle': angle}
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


def _fabric_first(units: List[Unit], items: Mapping[str, StitchedItem], is_film: bool, on_applique: Dict[str, OnApplique]) -> List[Unit]:
    """What is stitched inside of an applique before it is made disappears below the piece of fabric.  So it comes after the applique,
    even if it is further down in the project.  But a back of the applique must not be stitched on, so sometimes it comes in between."""
    over_edge = _over_the_edge(units, items, is_film)
    for item_id in dict.fromkeys(unit.item.id for unit in units if unit.covered is not None):
        numbers = [number for number, unit in enumerate(units) if unit.item.id == item_id]
        steps = [units[number] for number in numbers]
        outline = outline_of(steps, items[item_id], is_film)
        first, last = numbers[0], numbers[-1]
        # all of an item or nothing: it must not be torn apart, and the steps of another applique have to stay in their order
        outside = {unit.item.id for unit in units[:first]
                   if over_edge.get(unit.item.id) != item_id and not any(step.geometry.contains(unit.geometry) for step in steps)}
        hidden = {number for number in range(first) if units[number].item.id not in outside}
        waiting = [*sorted(hidden), *range(last + 1, len(units))]
        early: Dict[int, int] = {}
        for other_id in dict.fromkeys(units[number].item.id for number in waiting):
            others = [number for number, unit in enumerate(units) if unit.item.id == other_id]
            place = _place_on_applique([units[number] for number in others], steps, outline, items[item_id].pieces, is_film,
                                       over_edge.get(other_id) == item_id)
            if place is None or not set(others) <= set(waiting):
                continue
            if other_id in on_applique and (place.before_step is None or on_applique[other_id].before_step is not None):
                # it lies on a small applique which lies on this one or below it, and only one of them gets a back
                continue
            below = [units[number].geometry for number in waiting if number < others[0] and number not in early]
            if not place.chosen and any(geometry.intersects(units[number].geometry) for geometry in below for number in others):
                # it lies on something else which is stitched later
                place.before_step = None
            on_applique[other_id] = place
            if place.before_step is not None:
                early.update(dict.fromkeys(others, place.before_step))
        order: List[int] = []
        for number in range(last + 1):
            if number in numbers:
                order += [other for other, step in early.items() if step <= units[number].step and other not in order]
            if number not in hidden:
                order.append(number)
        order += [number for number in [*early, *waiting] if number not in order]
        units = [units[number] for number in dict.fromkeys(order)]
    return units


def _over_the_edge(units: List[Unit], items: Mapping[str, StitchedItem], is_film: bool) -> Dict[str, str]:
    """The items which lie on a tag and reach over its edge, and this tag"""
    tags = {unit.item.id: unit.item for unit in units if is_tag(items[unit.item.id].pieces, is_film)}
    if not tags:
        return {}
    areas = {item_id: shapely.union_all([unit.geometry for unit in units if unit.item.id == item_id])
             for item_id in dict.fromkeys(unit.item.id for unit in units)}
    appliques = {item_id: outline_of([unit for unit in units if unit.item.id == item_id], items[item_id], is_film)
                 for item_id in dict.fromkeys(unit.item.id for unit in units if unit.covered is not None)}
    inside = {item_id: {other_id for other_id, applique in appliques.items() if other_id != item_id and applique.contains(area)}
              for item_id, area in areas.items()}
    # a small applique on a tag belongs to the tag
    fabrics = {item_id: fabric_of(items[item_id], tag) for item_id, tag in tags.items() if not inside[item_id]}
    order = list(areas)
    result = {}
    for item_id, area in areas.items():
        tag_id = None if item_id in appliques else _tag_below(area, fabrics)
        if tag_id and inside[item_id]:
            stitches = [unit.covered for unit in units if unit.item.id == tag_id]
            tag_id = tag_id if inside[item_id] == {tag_id} and _is_in_notch(area, fabrics[tag_id], stitches) else None
        if tag_id and (order.index(tag_id) < order.index(item_id) or _is_mostly_on(area, appliques[tag_id])):
            result[item_id] = tag_id
    return result


def _tag_below(area: BaseGeometry, fabrics: Mapping[str, BaseGeometry]) -> Optional[str]:
    """The tag something lies on.  None for what only touches its edge of lace, and for what lies across two tags on purpose."""
    shares = sorted(((fabric.intersection(area).area, tag_id) for tag_id, fabric in fabrics.items()), reverse=True)
    if not shares or shares[0][0] <= ON_FABRIC * area.area or len(shares) > 1 and shares[1][0] > ON_SECOND_TAG * shares[0][0]:
        return None
    return shares[0][1]


def _is_in_notch(area: BaseGeometry, fabric: BaseGeometry, stitches: Sequence[BaseGeometry]) -> bool:
    """Whether a part of something lies on bare film between two parts of a tag, for example at the top of a heart"""
    notches = shapely.union_all([part.convex_hull.difference(part) for part in shapely.get_parts(fabric)])
    if notches.intersection(area).area <= IN_NOTCH * area.area:
        return False
    gap = LACE_GAP_MM / 2 * PIXELS_PER_MM
    tag = shapely.union_all([fabric, *stitches]).buffer(gap).buffer(-gap)
    without_holes = shapely.union_all(shapely.polygons(shapely.get_exterior_ring(shapely.get_parts(tag))))
    return bool(area.difference(without_holes).area > IN_NOTCH * area.area)


def _is_mostly_on(area: BaseGeometry, tag: BaseGeometry) -> bool:
    """Not if the tag is a small part of something larger"""
    return tag.intersection(area).area >= MOSTLY_ON_IT * area.area and not area.convex_hull.contains(tag)


def _place_on_applique(units: List[Unit], steps: List[Unit], outline: BaseGeometry, pieces: List[Piece], is_film: bool, over_edge: bool = False
                       ) -> Optional[OnApplique]:
    """When an item has to be stitched which lies on an applique.  None: it doesn't.

    outline: everything up to the edge of the applique
    is_film: the design is made in the hoop, so it could have a back even if it looks like an applique on a shirt
    over_edge: see _over_the_edge
    """
    applique = steps[0].item
    everything = shapely.union_all([unit.geometry for unit in units])
    if not over_edge and not outline.contains(everything):
        return None
    below = [piece for piece in (replace(piece, area=_moved(piece.area, applique)) for piece in pieces) if piece.area.intersects(everything)]
    backs = [piece.maybe_before if piece.finish_before is None else piece.finish_before for piece in below if is_film or not piece.has_satin_edge]
    place = OnApplique(applique.id, first_step=min((piece.steps[1] + 1 for piece in below), default=1),
                       back_step=min((step for step in backs if step is not None), default=None),
                       is_unclear=any(piece.is_unclear for piece in below if is_film or not piece.has_satin_edge), over_edge=over_edge)
    chosen = units[0].item.before_step
    if chosen is not None:
        place.before_step, place.chosen = chosen if chosen <= steps[-1].step else None, True
        return place
    if over_edge:
        return place
    allowed = MAX_BELOW_EDGE * everything.area
    before = min((piece.finish_before for piece in below if piece.finish_before is not None and everything.difference(piece.area).area <= allowed),
                 default=None)
    if before is not None:
        later = shapely.union_all([step.covered for step in steps if step.step >= before])
        # another piece of fabric or a lot of stitches would come on top of it
        if not any(piece.step >= before for piece in below) and later.intersection(everything).area <= allowed:
            place.before_step = before
    return place


def _in_stitching_order(units: List[Unit], sort_colors: bool, items: Mapping[str, StitchedItem],
                        on_applique: Mapping[str, OnApplique]) -> List[Unit]:
    if len(units) < 2:
        return units
    must_follow = _must_follow(units, on_applique)
    if sort_colors:
        must_follow = _fronts_first(units, items, on_applique, must_follow)
    bundles = _same_steps(units, must_follow) if sort_colors else [[index] for index in range(len(units))]
    follows = _between_bundles(bundles, must_follow)
    order = list(range(len(bundles)))
    if sort_colors:
        order = color_sorted_order([(units[bundle[0]].color,) * 2 for bundle in bundles], follows)
    return [units[index] for index in _shorten_travel(units, bundles, order, follows)]


def _fronts_first(units: List[Unit], items: Mapping[str, StitchedItem], on_applique: Mapping[str, OnApplique],
                  must_follow: List[Set[int]]) -> List[Set[int]]:
    """When the first back is taped under the hoop, somebody could tape all of them.  So the fronts of all appliques are finished before."""
    fronts, backs = _fronts_and_backs(units, items, on_applique)
    result = [follows | {front for front in fronts if units[front].item is not unit.item} if index in backs else follows
              for index, (unit, follows) in enumerate(zip(units, must_follow))]
    # one can lie on another one
    return result if _can_be_ordered(result) else must_follow


def _fronts_and_backs(units: List[Unit], items: Mapping[str, StitchedItem], on_applique: Mapping[str, OnApplique]) -> Tuple[Set[int], Set[int]]:
    """What is stitched before the appliques get their backs, and the steps which hold these backs"""
    first = {item_id: min(steps) for item_id, item in items.items()
             if (steps := [piece.finish_before for piece in item.pieces if piece.finish_before is not None])}
    for place in on_applique.values():
        if place.before_step is not None and (place.is_unclear or place.before_step == place.back_step):
            # nothing in the design tells about a back, but somebody has decided that there is one
            first.setdefault(place.applique, place.before_step)
    fronts, backs = set(), set()
    for index, unit in enumerate(units):
        place = on_applique.get(unit.item.id)
        if unit.step < first.get(unit.item.id, 0) or place and place.before_step is not None and place.before_step <= first.get(place.applique, 0):
            fronts.add(index)
        elif unit.step == first.get(unit.item.id):
            backs.add(index)
    return fronts, backs


def _same_steps(units: List[Unit], must_follow: List[Set[int]]) -> List[List[int]]:
    """Two copies of an applique are made at the same time: first their lines, then all pieces of fabric are laid down, and so on.  So the
    same steps are stitched one after another, and the machine stops only once for them."""
    bundles: Dict[Hashable, List[int]] = {}
    for index, unit in enumerate(units):
        bundles.setdefault(index if unit.covered is None else (unit.item.file, unit.step, unit.color), []).append(index)
    result = list(bundles.values())
    # If one copy lies on the other one, or something is stitched between them, it isn't possible
    return result if _can_be_ordered(_between_bundles(result, must_follow)) else [[index] for index in range(len(units))]


def _between_bundles(bundles: List[List[int]], must_follow: List[Set[int]]) -> List[Set[int]]:
    number = {index: number for number, bundle in enumerate(bundles) for index in bundle}
    # inside of a bundle the units keep their order
    return [{number[other] for index in bundle for other in must_follow[index]} - {own} for own, bundle in enumerate(bundles)]


def _can_be_ordered(follows: List[Set[int]]) -> bool:
    try:
        list(TopologicalSorter(dict(enumerate(follows))).static_order())
    except CycleError:
        return False
    return True


def _find_stops(units: List[Unit], items: Mapping[str, StitchedItem], on_applique: Mapping[str, OnApplique]) -> None:
    """The machine stops for another thread anyway.  Between steps of an applique with the same thread it has to be told, and also
    between them and what is stitched on their fabric."""
    pairs = list(zip(units, units[1:]))
    changes = {index for index, (unit, next_unit) in enumerate(pairs) if unit.color != next_unit.color}
    # the machine shows these as steps of their own
    marked = {index for index, (unit, next_unit) in enumerate(pairs) if unit.applique or next_unit.applique}
    stops: Set[int] = set()
    waits = []
    # the steps which show the place of a piece of fabric or hold it
    fabric_steps = {(item_id, step) for item_id, item in items.items() for piece in item.pieces for step in piece.steps}
    for index, unit in enumerate(units):
        later = range(index + 1, len(units))
        next_step = next((number for number in later if units[number].item is unit.item), None)
        if unit.stop and next_step is not None:
            waits.append((next_step, index))
            if (unit.item.id, unit.step) in fabric_steps:
                # somebody has to do something with the fabric before it is stitched on
                waits += [(number, index) for number in range(index + 1, next_step) if _is_stitched_on(units[number], unit, on_applique)][:1]
        # a back is attached before the next step of the applique, and then it is too late
        waits += [(number, index) for number in later
                  if _is_stitched_on(unit, units[number], on_applique) and units[number].step >= on_applique[unit.item.id].before_step][:1]
    fronts, backs = _fronts_and_backs(units, items, on_applique)
    # somebody could attach the backs of all appliques at once
    waits += [(back, max(before)) for back in backs if (before := [front for front in fronts if front < back])]
    # As late as possible, then one stop is enough for the steps of all copies
    for next_step, index in sorted(waits):
        if not any(index <= number < next_step for number in changes | marked | stops):
            stops.add(next_step - 1)
    for index, unit in enumerate(units):
        unit.stop = index in stops or index in marked


def _is_stitched_on(unit: Unit, step: Unit, on_applique: Mapping[str, OnApplique]) -> bool:
    """Whether a unit lies on the applique with this step, which isn't finished yet"""
    place = on_applique.get(unit.item.id)
    return place is not None and place.before_step is not None and place.applique == step.item.id


def _must_follow(units: List[Unit], on_applique: Mapping[str, OnApplique]) -> List[Set[int]]:
    """For each unit the units which have to be stitched before, because it lies on top of them."""
    must_follow = shapes_below([unit.geometry for unit in units], OVERLAP_MM * PIXELS_PER_MM)
    # The steps of an applique stay in their order
    for index, unit in enumerate(units):
        if unit.stop:
            for later in range(index + 1, len(units)):
                if units[later].item is unit.item:
                    must_follow[later].add(index)
        place = on_applique.get(unit.item.id)
        if place and place.before_step is not None:
            for number, step in enumerate(units):
                if step.item.id == place.applique:
                    if step.step >= place.before_step:
                        must_follow[number].add(index)
                    elif place.chosen:
                        must_follow[index].add(number)
    return must_follow


def _shorten_travel(units: List[Unit], bundles: List[List[int]], order: List[int], follows: List[Set[int]]) -> List[int]:
    """Always go to the closest unit of the same color.  This saves trims and doesn't cost thread changes."""
    result: List[int] = []
    done: Set[int] = set()
    position: Optional[BaseGeometry] = None

    def distance(index: int) -> float:
        return units[index].geometry.distance(position) if position is not None else 0.0

    start = 0
    while start < len(order):
        end = start
        while end < len(order) and units[bundles[order[end]][0]].color == units[bundles[order[start]][0]].color:
            end += 1
        waiting = order[start:end]
        while waiting:
            ready = [number for number in waiting if follows[number] <= done] or waiting[:1]
            number = min(ready, key=lambda number: min(distance(index) for index in bundles[number]))
            waiting.remove(number)
            done.add(number)
            bundle = list(bundles[number])
            while bundle:
                index = min(bundle, key=distance)
                bundle.remove(index)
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

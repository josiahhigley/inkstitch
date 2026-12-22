# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""All steps from a picture to artwork."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from ..artwork import ArtShape, Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from .background import outside_of_subject, plain_background
from .colors import SAME_COLOR, find_palette, names_of, to_lab
from .fills import UNDERLAP, area_shapes, choose_angles, layered
from .loading import Picture, load_picture
from .paper import even_paper, ink_labels
from .photo import add_details, dark_details, find_subject, flattened, poster, without_narrow_parts
from .planar import areas as planar_areas
from .regions import Limits, LineWork, fill_holes, remove_edge_stripes, remove_specks, separate_lines
from .segment import color_range, segment_flat
from .skeleton import shape_graph
from .strokes import Stroke, beautify, stitch_lines, strokes_from_graph


# the colors of a compressed picture are not exact
NOISY_SAME_COLOR = 9.0
# If more of a picture has the same color as the pixels next to it, it is no photo
FLAT = 0.5


@dataclass
class Plan:
    """What is known about a picture before it is turned into shapes."""
    picture: Picture
    # 0: not stitched, 1: first color of the palette, ...
    labels: np.ndarray
    # Lab
    palette: np.ndarray
    # a small or compressed picture without clear edges
    noisy: bool = False
    # "flat", "drawing" (on paper) or "photo"
    kind: str = "flat"
    notes: List[str] = field(default_factory=list)
    background_removed: bool = False
    lost_details: int = 0

    @property
    def names(self) -> List[str]:
        return names_of(self.palette)

    @property
    def size(self) -> Tuple[float, float]:
        return self.picture.width, self.picture.height


def digitize(path: str, width: float, settings: PictureSettings, fabric: Fabric) -> Artwork:
    picture = load_picture(path, width, settings.crop)
    limits = Limits.for_detail(settings.detail)
    plan = analyze(picture, settings, limits, path)
    shapes = filled(plan, fabric, limits)
    return Artwork(picture.width, picture.height, shapes, plan.notes, background_removed=plan.background_removed)


def analyze(picture: Picture, settings: PictureSettings, limits: Limits, path: str) -> Plan:
    if picture.vector:
        return analyze_flat(picture, settings, limits)
    lab = to_lab(picture.rgb)
    changes = color_range(lab)
    if float((changes < 2).mean()) > 0.9:
        return analyze_flat(picture, settings, limits)
    if settings.background != "keep" and not picture.transparent:
        drawing = even_paper(picture.rgb)
        if drawing is not None:
            return analyze_drawing(picture, *drawing, settings, limits)
    # is there anything flat apart from the background?
    found = plain_background(lab, True)
    subject = picture.alpha > 0.5
    if found:
        subject &= ~found[1]
    edges = cv2.dilate((changes > 45).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    inner = subject & ~edges
    if inner.sum() < 0.002 * inner.size or float((changes[inner] < 4).mean()) > FLAT:
        return analyze_flat(picture, settings, limits)
    return analyze_photo(picture, settings, limits, path)


def analyze_drawing(picture: Picture, even: np.ndarray, inside: np.ndarray, settings: PictureSettings, limits: Limits) -> Plan:
    """Pen lines on paper."""
    labels, palette = ink_labels(even, inside, picture.scale, settings.color_count)
    labels, lost = remove_specks(labels, palette, picture.scale, limits)
    return Plan(picture, labels, palette, True, "drawing", background_removed=True, lost_details=lost)


def analyze_photo(picture: Picture, settings: PictureSettings, limits: Limits, path: str) -> Plan:
    subject = picture.alpha > 0.5
    removed = picture.transparent
    if settings.background != "keep" and not removed:
        lab = to_lab(picture.rgb)
        found = plain_background(lab, True)
        if found:
            outside = outside_of_subject(lab, found[1], np.ones(picture.shape, dtype=bool), 0)
            subject, removed = ~outside, bool(outside.any())
        else:
            cut_out = find_subject(path, picture.rgb, settings.crop)
            if cut_out is not None:
                subject, removed = cut_out, True
    lab = flattened(picture.rgb)
    smoothing = float(np.interp(settings.detail, [0, 0.5, 1], [0.9, 0.55, 0.35]))
    labels, palette = poster(lab, subject, picture.scale, int(np.clip(settings.color_count, 1, 12)), smoothing)
    labels = without_narrow_parts(labels, len(palette), 1.3 * picture.scale)
    larger = Limits(limits.area * 2.4, limits.detail_area * 2, 9.0, limits.smoothing * 1.8)
    labels, lost = remove_specks(labels, palette, picture.scale, larger)
    details = dark_details(picture.rgb, labels > 0, picture.scale)
    if details.any():
        labels, palette = add_details(labels, palette, lab, details, settings.color_count)
    return Plan(picture, labels, palette, True, "photo", background_removed=removed, lost_details=lost)


def analyze_flat(picture: Picture, settings: PictureSettings, limits: Limits) -> Plan:
    """Artwork with flat colors: logos, clip art, comics."""
    lab = to_lab(picture.rgb)
    clean = picture.vector or float((color_range(lab) < 2).mean()) > 0.9
    if not clean:
        lab = cv2.bilateralFilter(lab, 9, 8, 3)
    enlarged = max(1.0, 1 / picture.reduction)
    flat = color_range(lab) < (3 if clean else 6)
    outside = picture.alpha < 0.5
    background, removed = None, bool(outside.any())
    if settings.background != "keep" and not picture.transparent:
        found = plain_background(lab, not clean)
        if found:
            background, plain = found
            outside = outside | outside_of_subject(lab, plain, flat, 7 * picture.scale)
            removed = bool(outside.any())
    solid = lab[flat & ~outside]
    if len(solid) < 50:
        solid = lab[~outside]
    if not len(solid):
        return Plan(picture, np.zeros(picture.shape, np.uint8), np.empty((0, 3)), notes=["There is nothing to stitch in this picture."])
    palette, _share = find_palette(solid, np.ones(len(solid)), int(np.clip(settings.color_count, 1, 12)),
                                   same_color=SAME_COLOR if clean else NOISY_SAME_COLOR, rare_color=0.0 if clean else 18.0)
    labels = segment_flat(lab, flat, outside, palette, background, 3 + 2.5 * enlarged, 0.0 if clean else 0.6 * enlarged)
    labels = remove_edge_stripes(labels, palette, max(3.0, 2.5 / picture.reduction))
    labels, lost = remove_specks(labels, palette, picture.scale, limits)
    return Plan(picture, labels, palette, not clean, "flat", background_removed=removed, lost_details=lost)


def filled(plan: Plan, fabric: Fabric, limits: Limits) -> List[ArtShape]:
    picture, names = plan.picture, plan.names
    if not names:
        return []
    ink_width = min(fabric.max_satin_width - 1.5, 5.0)
    without_lines, line_work = plan.labels, []
    if plan.kind != "photo":
        without_lines, line_work = separate_lines(plan.labels, plan.palette, picture.scale, ink_width, 2.4)
    under = fill_holes(without_lines, UNDERLAP * picture.scale)
    smoothing, snap = (1.6 * limits.smoothing, 0.2) if plan.noisy else (limits.smoothing, 0.08)
    faces = planar_areas(under, picture.scale, plan.size, smoothing, snap=snap)
    faces = [(label, face) for label, face in faces if face.area > 0.5]

    strokes = {work.label: line_strokes(work, plan) for work in line_work}
    covered = shapely.unary_union([stroke.area() for group in strokes.values() for stroke in group]) if strokes else Polygon()
    order = color_order(faces, sorted(set(plan.labels.ravel().tolist()) - {0}), {work.label for work in line_work})
    areas = layered(faces, order, covered)
    choose_angles(areas)

    shapes: List[ArtShape] = []
    for label in order:
        for area in areas:
            if area.label == label:
                shapes += area_shapes(area, names[label - 1], fabric)
    for label in order:
        if label in strokes:
            shapes += stitch_lines(strokes[label], names[label - 1], fabric)
    return shapes


def line_strokes(work: LineWork, plan: Plan) -> List[Stroke]:
    graph = shape_graph(work.mask | work.wide)
    return [beautify(stroke) for stroke in strokes_from_graph(graph, plan.picture.scale, plan.size, work.wide if work.wide.any() else None)]


def color_order(faces: Sequence[Tuple[int, Polygon]], labels: Sequence[int], line_labels: set) -> List[int]:
    """Large areas first, what lies inside of others later, lines last."""
    wishes: Dict[Tuple[int, int], float] = {}
    total = {label: sum(face.area for other, face in faces if other == label) for label in labels}
    outlines: List[BaseGeometry] = [Polygon(face.exterior) for _label, face in faces]
    tree = shapely.STRtree([face for _label, face in faces]) if faces else None
    for index, (label, face) in enumerate(faces):
        assert tree is not None
        for other in tree.query(face, predicate="dwithin", distance=1.5):
            other_label, other_face = faces[int(other)]
            if other_label == label:
                continue
            border = min(face.length, other_face.length)
            if outlines[index].contains(other_face.representative_point()):
                wishes[label, other_label] = wishes.get((label, other_label), 0) + 4 * border
            elif face.area > other_face.area:
                wishes[label, other_label] = wishes.get((label, other_label), 0) + border

    order = sorted(labels, key=lambda label: (label in line_labels, -total[label]))

    def cost(candidate: List[int]) -> float:
        place = {label: index for index, label in enumerate(candidate)}
        return sum(weight for (first, second), weight in wishes.items() if place[first] > place[second]) \
            + sum(1e5 for first in line_labels for second in candidate if second not in line_labels and place[first] < place[second])

    best = cost(order)
    improved = True
    while improved:
        improved = False
        for start in range(len(order)):
            for end in range(len(order)):
                candidate = order[:start] + order[start + 1:]
                candidate.insert(end, order[start])
                value = cost(candidate)
                if value < best - 1e-6:
                    order, best, improved = candidate, value, True
    return order


def subject_width(shapes: Sequence[ArtShape]) -> Optional[float]:
    if not shapes:
        return None
    bounds = shapely.total_bounds([shape.geometry for shape in shapes])
    return float(bounds[2] - bounds[0])

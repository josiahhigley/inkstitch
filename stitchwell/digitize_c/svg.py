# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Draw an SVG file: every shape in its exact color and without blurry edges, which makes it the best possible picture."""

import base64
import re
from io import BytesIO
from typing import List, Optional, Tuple

import cv2
import inkex
import numpy as np
from PIL import Image
from shapely.geometry import LineString
from shapely.ops import unary_union

SHAPES = (inkex.PathElement, inkex.Rectangle, inkex.Circle, inkex.Ellipse, inkex.Line, inkex.Polyline, inkex.Polygon)
HIDDEN_PARENTS = ("defs", "clipPath", "mask", "symbol", "marker", "pattern")
# positions of cv2.fillPoly have this many binary digits
SHIFT = 4


def draw_svg(path: str, longest_side: int) -> Tuple[np.ndarray, float, List[str]]:
    """The picture as RGBA with straight alpha, the length of a user unit in pixels, and what could not be drawn."""
    svg = inkex.load_svg(path).getroot()
    left, top, width, height = _view(svg)
    scale = longest_side / max(width, height)
    image = np.zeros((max(1, round(height * scale)), max(1, round(width * scale)), 4), dtype=np.float32)
    to_pixels = inkex.Transform(scale=scale) @ inkex.Transform(translate=(-left, -top))
    problems = []
    for node in svg.iterdescendants():
        if not isinstance(node, (inkex.ShapeElement, inkex.Use)) or _is_hidden(node):
            continue
        if isinstance(node, inkex.Image):
            _draw_image(image, node, to_pixels)
        elif isinstance(node, inkex.Use):
            _draw_use(image, node, to_pixels)
        elif isinstance(node, SHAPES):
            _draw_shape(image, node, to_pixels @ node.composed_transform(), node)
        elif isinstance(node, inkex.TextElement):
            problems.append("Text in the file was left out. Turn it into shapes or add it here as a name.")
    return np.clip(image, 0, 255).round().astype(np.uint8), scale, list(dict.fromkeys(problems))


def _view(svg: inkex.SvgDocumentElement) -> Tuple[float, float, float, float]:
    box = svg.get_viewbox()
    if box and len(box) == 4 and box[2] > 0 and box[3] > 0:
        return box[0], box[1], box[2], box[3]
    try:
        width, height = float(svg.viewport_width), float(svg.viewport_height)
    except (TypeError, ValueError):
        width = height = 0.0
    return (0.0, 0.0, width, height) if width > 0 and height > 0 else (0.0, 0.0, 100.0, 100.0)


def _is_hidden(node: inkex.BaseElement) -> bool:
    parent: Optional[inkex.BaseElement] = node
    while parent is not None:
        name = str(parent.tag).rpartition('}')[2]
        if name in HIDDEN_PARENTS or parent.style.get('display') == 'none' or parent.get('display') == 'none':
            return True
        parent = parent.getparent()
    return False


def _draw_use(image: np.ndarray, node: inkex.Use, to_pixels: inkex.Transform) -> None:
    target = node.href
    if target is None:
        return
    shift = inkex.Transform(translate=(float(node.get('x', 0) or 0), float(node.get('y', 0) or 0)))
    base = to_pixels @ node.composed_transform() @ shift
    for child in target.iter():
        if isinstance(child, SHAPES):
            # the transforms between the target and the shape
            inner = inkex.Transform()
            parent: Optional[inkex.BaseElement] = child
            while parent is not None:
                inner = inkex.Transform(parent.get('transform')) @ inner
                if parent is target:
                    break
                parent = parent.getparent()
            _draw_shape(image, child, base @ inner, node)


def _draw_shape(image: np.ndarray, node: inkex.ShapeElement, transform: inkex.Transform, style_from: inkex.BaseElement) -> None:
    style = node.specified_style()
    if style_from is not node:
        style = inkex.Style(style_from.specified_style()) + style
    if style.get('visibility') in ('hidden', 'collapse'):
        return
    lines = _flatten(node, transform)
    if not lines:
        return
    opacity = _number(style.get('opacity'), 1.0) * _parent_opacity(node)
    fill = _color(node, style.get('fill', 'black'), style)
    if fill is not None and not isinstance(node, inkex.Line):
        mask = _fill_mask(image.shape[:2], lines, style.get('fill-rule') == 'evenodd')
        _blend(image, mask, fill, opacity * _number(style.get('fill-opacity'), 1.0))
    stroke = _color(node, style.get('stroke', 'none'), style)
    if stroke is not None:
        width = _number(style.get('stroke-width'), 1.0) * abs(transform.a * transform.d - transform.b * transform.c) ** 0.5
        if width > 0:
            mask = _stroke_mask(image.shape[:2], lines, width, style)
            _blend(image, mask, stroke, opacity * _number(style.get('stroke-opacity'), 1.0))


def _flatten(node: inkex.ShapeElement, transform: inkex.Transform) -> List[np.ndarray]:
    path = node.get_path().transform(transform).to_superpath()
    inkex.bezier.cspsubdiv(path, 0.1)
    return [np.array([point[1] for point in line], dtype=float) for line in path if len(line) > 1]


def _fill_mask(size: Tuple[int, int], lines: List[np.ndarray], evenodd: bool) -> np.ndarray:
    polygons = [np.round((line - 0.5) * 2 ** SHIFT).astype(np.int32) for line in lines if len(line) > 2]
    mask = np.zeros(size, dtype=np.uint8)
    if not polygons:
        return mask.astype(bool)
    if evenodd or len(polygons) == 1:
        cv2.fillPoly(mask, polygons, 1, cv2.LINE_8, SHIFT)
        return mask.astype(bool)
    winding = np.zeros(size, dtype=np.int16)
    for line, polygon in zip((line for line in lines if len(line) > 2), polygons):
        mask[:] = 0
        cv2.fillPoly(mask, [polygon], 1, cv2.LINE_8, SHIFT)
        x, y = line[:, 0], line[:, 1]
        clockwise = (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0
        winding += mask.astype(np.int16) * (1 if clockwise else -1)
    return winding != 0


def _stroke_mask(size: Tuple[int, int], lines: List[np.ndarray], width: float, style: inkex.Style) -> np.ndarray:
    cap = {'round': 'round', 'square': 'square'}.get(style.get('stroke-linecap', ''), 'flat')
    join = {'round': 'round', 'bevel': 'bevel'}.get(style.get('stroke-linejoin', ''), 'mitre')
    area = unary_union([LineString(line).buffer(width / 2, cap_style=cap, join_style=join, mitre_limit=4.0) for line in lines])
    mask = np.zeros(size, dtype=np.uint8)
    for polygon in getattr(area, 'geoms', [area]):
        rings = [np.array(ring.coords) for ring in [polygon.exterior, *polygon.interiors] if len(ring.coords) > 2]
        if rings:
            part = np.zeros(size, dtype=np.uint8)
            cv2.fillPoly(part, [np.round((ring - 0.5) * 2 ** SHIFT).astype(np.int32) for ring in rings], 1, cv2.LINE_8, SHIFT)
            mask |= part
    return mask.astype(bool)


def _blend(image: np.ndarray, mask: np.ndarray, color: Tuple[float, float, float], opacity: float) -> None:
    opacity = min(max(opacity, 0.0), 1.0)
    # a hint of a shadow can't be stitched
    if opacity < 0.05 or not mask.any():
        return
    below = image[mask]
    alpha = opacity + below[:, 3] / 255 * (1 - opacity)
    rgb = (np.array(color) * opacity + below[:, :3] * (below[:, 3:] / 255) * (1 - opacity)) / alpha[:, None]
    image[mask] = np.concatenate([rgb, alpha[:, None] * 255], axis=1)


def _draw_image(image: np.ndarray, node: inkex.Image, to_pixels: inkex.Transform) -> None:
    data = re.match(r'data:image/[\w.+-]+;base64,(.*)', node.get('xlink:href') or node.get('href') or '', re.S)
    if not data:
        return
    try:
        picture = np.array(Image.open(BytesIO(base64.b64decode(data.group(1)))).convert('RGBA'))
    except (OSError, ValueError):
        return
    height, width = picture.shape[:2]
    left, top = _number(node.get('x'), 0.0), _number(node.get('y'), 0.0)
    placement = to_pixels @ node.composed_transform() @ inkex.Transform(translate=(left, top)) @ inkex.Transform(
        scale=(_number(node.get('width'), width) / width, _number(node.get('height'), height) / height))
    warped = cv2.warpAffine(picture, np.array(placement.matrix, dtype=float), (image.shape[1], image.shape[0]), flags=cv2.INTER_AREA)
    visible = warped[..., 3] > 127
    image[visible] = np.concatenate([warped[visible][:, :3], np.full((visible.sum(), 1), 255)], axis=1)


def _parent_opacity(node: inkex.BaseElement) -> float:
    opacity = 1.0
    parent = node.getparent()
    while parent is not None:
        opacity *= _number(parent.style.get('opacity') or parent.get('opacity'), 1.0)
        parent = parent.getparent()
    return opacity


def _color(node: inkex.BaseElement, value: Optional[str], style: inkex.Style) -> Optional[Tuple[float, float, float]]:
    value = str(value or 'none').strip()
    if value == 'currentColor':
        value = str(style.get('color', 'black'))
    if value in ('none', 'transparent'):
        return None
    reference = re.match(r'url\(["\']?#([^)"\']+)["\']?\)', value)
    if reference:
        return _average_of_gradient(node, reference.group(1))
    try:
        color = inkex.Color(value).to('rgb')
    except Exception:
        return 0.0, 0.0, 0.0
    red, green, blue = [float(channel) for channel in list(color)[:3]]
    return red, green, blue


def _average_of_gradient(node: inkex.BaseElement, name: str) -> Optional[Tuple[float, float, float]]:
    gradient = node.root.getElementById(name)
    for _step in range(5):
        if gradient is None:
            return None
        stops = [child for child in gradient if str(child.tag).endswith('}stop')]
        if stops:
            colors = [_color(node, stop.style.get('stop-color') or stop.get('stop-color') or 'black', inkex.Style()) for stop in stops]
            red, green, blue = np.mean([color for color in colors if color is not None], axis=0)
            return float(red), float(green), float(blue)
        link = gradient.get('xlink:href') or gradient.get('href') or ''
        gradient = node.root.getElementById(link.lstrip('#')) if link else None
    return None


def _number(value: Optional[str], default: float) -> float:
    match = re.match(r'\s*([-+]?[\d.]+(?:e[-+]?\d+)?)\s*(%?)', str(value)) if value is not None else None
    if not match:
        return default
    number = float(match.group(1))
    return number / 100 if match.group(2) else number

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Draw an SVG file: every shape in its exact color and without blurry edges, which makes it the best possible picture."""

import base64
import logging
import re
from dataclasses import dataclass, replace
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import cv2
import inkex
import numpy as np
from PIL import Image
from shapely.geometry import CAP_STYLE as CAP, JOIN_STYLE as JOIN, LineString
from shapely.ops import substring, unary_union

from .color import difference, to_lab

logger = logging.getLogger("stitchwell")

SHAPES = (inkex.PathElement, inkex.Rectangle, inkex.Circle, inkex.Ellipse, inkex.Line, inkex.Polyline, inkex.Polygon)
GROUPS = ("svg", "g", "a", "switch")
INHERITED = ("fill", "fill-opacity", "fill-rule", "clip-rule", "stroke", "stroke-opacity", "stroke-width", "stroke-linecap", "stroke-linejoin",
             "stroke-dasharray", "color", "visibility")
# positions of cv2.fillPoly have this many binary digits
SHIFT = 4
TEXT = "The words in this file couldn't be read. Type them with \"Add a name\" instead, that also looks better."
BROKEN = "A few parts of this file couldn't be drawn. Please compare the picture with the original."

Color = Tuple[float, float, float]
# image, rows and columns: a small part of the picture
Window = Tuple[slice, slice]


@dataclass(frozen=True)
class Look:
    """What a shape gets from the groups around it."""
    style: Dict[str, str]
    transform: inkex.Transform
    clip: Optional[np.ndarray] = None
    opacity: float = 1.0
    depth: int = 0


def draw_svg(path: str, longest_side: int) -> Tuple[np.ndarray, float, List[str]]:
    """The picture as RGBA with straight alpha, the length of a user unit in pixels, and what could not be drawn."""
    svg = inkex.load_svg(path).getroot()
    left, top, width, height = _view(svg)
    scale = longest_side / max(width, height)
    canvas = Canvas(svg, (max(1, round(height * scale)), max(1, round(width * scale))))
    canvas.draw(svg, Look({}, inkex.Transform(scale=scale) @ inkex.Transform(translate=(-left, -top))))
    return np.clip(canvas.image, 0, 255).round().astype(np.uint8), scale, canvas.problems


class Canvas:
    def __init__(self, svg: inkex.SvgDocumentElement, size: Tuple[int, int], only_shapes: bool = False):
        self.svg = svg
        self.image = np.zeros((*size, 4), dtype=np.float32)
        # for clip paths: all shapes are filled, no matter which style they have
        self.only_shapes = only_shapes
        self.problems: List[str] = []

    def problem(self, text: str) -> None:
        if text not in self.problems:
            self.problems.append(text)

    def draw(self, node: inkex.BaseElement, look: Look) -> None:
        try:
            self._draw(node, look)
        except Exception as error:
            # One strange element is not a reason to refuse the whole file
            logger.warning("svg element %s: %s", node.get('id'), error)
            self.problem(BROKEN)

    def _draw(self, node: inkex.BaseElement, look: Look) -> None:
        name = str(node.tag).rpartition('}')[2]
        if look.depth > 60 or not isinstance(node.tag, str):
            return
        own = _own_style(node)
        if own.get('display') == 'none':
            return
        style = {key: value for key, value in look.style.items() if key in INHERITED}
        style.update((key, value) for key, value in own.items() if value != 'inherit')
        transform = look.transform @ inkex.Transform(node.get('transform'))
        look = Look(style, transform, look.clip, look.opacity * _number(own.get('opacity'), 1.0), look.depth + 1)
        look = self._clipped(node, own, look)
        if name in GROUPS:
            self._draw_children(node, look if name != "svg" or look.depth == 1 else _moved(node, look))
        elif name == "use":
            self._draw_use(node, look)
        elif name == "image":
            _draw_image(self.image, node, look)
        elif name == "text":
            self.problem(TEXT)
        elif isinstance(node, SHAPES):
            self._draw_shape(node, look)

    def _draw_children(self, node: inkex.BaseElement, look: Look) -> None:
        for child in node:
            self.draw(child, look)

    def _draw_use(self, node: inkex.BaseElement, look: Look) -> None:
        target = self._target(node)
        if target is None:
            return
        look = _moved(node, look)
        if str(target.tag).endswith('}symbol'):
            box = [float(value) for value in re.split(r'[\s,]+', (target.get('viewBox') or '').strip()) if value]
            if len(box) == 4 and box[2] > 0 and box[3] > 0:
                width, height = _number(node.get('width'), box[2]), _number(node.get('height'), box[3])
                factor = min(width / box[2], height / box[3])
                shift = (width - factor * box[2]) / 2, (height - factor * box[3]) / 2
                look = replace(look, transform=look.transform @ inkex.Transform(translate=shift) @ inkex.Transform(scale=factor)
                               @ inkex.Transform(translate=(-box[0], -box[1])))
            self._draw_children(target, replace(look, style={**look.style, **_own_style(target)}))
        else:
            self.draw(target, look)

    def _target(self, node: inkex.BaseElement) -> Optional[inkex.BaseElement]:
        return self._find((node.get('xlink:href') or node.get('href') or '').lstrip('#'))

    def _find(self, name: str) -> Optional[inkex.BaseElement]:
        return self.svg.getElementById(name) if name else None

    def _clipped(self, node: inkex.BaseElement, own: Dict[str, str], look: Look) -> Look:
        for key in ('clip-path', 'mask'):
            target = self._find(_reference(own.get(key)))
            if target is None or look.depth > 20:
                continue
            canvas = Canvas(self.svg, (self.image.shape[0], self.image.shape[1]), only_shapes=key == 'clip-path')
            transform = look.transform
            if target.get('clipPathUnits' if key == 'clip-path' else 'maskContentUnits') == 'objectBoundingBox':
                box = node.bounding_box()
                transform = transform @ inkex.Transform((box.width, 0, 0, box.height, box.left, box.top)) if box else transform
            start = Look({}, transform @ inkex.Transform(target.get('transform')), depth=look.depth)
            canvas._draw_children(target, start)
            image = canvas.image
            inside = image[..., 3] > 127 if canvas.only_shapes else image[..., :3].mean(axis=2) * image[..., 3] > 0.35 * 255 ** 2
            look = replace(look, clip=inside if look.clip is None else inside & look.clip)
        return look

    def _draw_shape(self, node: inkex.ShapeElement, look: Look) -> None:
        style = look.style
        if style.get('visibility') in ('hidden', 'collapse'):
            return
        lines = _flatten(node, look.transform)
        if not lines:
            return
        rule = style.get('clip-rule' if self.only_shapes else 'fill-rule')
        if self.only_shapes:
            self._paint(_fill_mask(self.image.shape, lines, rule == 'evenodd'), 'white', node, look, 1.0)
            return
        if not isinstance(node, inkex.Line):
            self._paint(_fill_mask(self.image.shape, lines, rule == 'evenodd'), style.get('fill', 'black'), node, look,
                        look.opacity * _number(style.get('fill-opacity'), 1.0))
        width = _number(style.get('stroke-width'), 1.0) * _scale_of(look.transform)
        if width > 0 and style.get('stroke', 'none') != 'none':
            self._paint(_stroke_mask(self.image.shape, lines, width, style, _scale_of(look.transform)), style['stroke'], node, look,
                        look.opacity * _number(style.get('stroke-opacity'), 1.0))

    def _paint(self, part: Optional[Tuple[Window, np.ndarray]], paint: str, node: inkex.BaseElement, look: Look, opacity: float) -> None:
        if part is None:
            return
        window, mask = part
        if look.clip is not None:
            mask = mask & look.clip[window]
        gradient = self._find(_reference(paint))
        if gradient is None:
            # url(#missing) red
            color = _color(re.sub(r'url\([^)]*\)', '', paint).strip() or 'none', look.style)
            if color is not None:
                _blend(self.image[window], mask, color, opacity * _alpha(paint))
            return
        for color, alpha, where in self._bands(gradient, node, look, window, mask):
            _blend(self.image[window], mask & where, color, opacity * alpha)

    def _bands(self, gradient: inkex.BaseElement, node: inkex.BaseElement, look: Look, window: Window,
               mask: np.ndarray) -> List[Tuple[Color, float, np.ndarray]]:
        """Thread can't fade.  A gradient becomes one color, or a few steps if its ends are very different."""
        everywhere = np.ones(mask.shape, dtype=bool)
        chain = [gradient]
        while len(chain) < 6 and (following := self._target(chain[-1])) is not None:
            chain.append(following)
        stops = next((found for found in (_stops(element, look.style) for element in chain) if found), [])
        if not stops:
            return []
        offsets, values = np.array([stop[0] for stop in stops]), np.array([stop[1] for stop in stops], dtype=float)
        samples = _between(offsets, values, np.linspace(0, 1, 33))
        lab = to_lab(samples[None, :, :3].astype(np.uint8))[0]
        steps = int(np.clip(round(float(difference(lab[:, None], lab[None]).max()) / 25), 1, 4))
        position = _along(chain, node, look, window) if steps > 1 else None
        if position is None or not mask.any():
            color = samples.mean(axis=0)
            return [((color[0], color[1], color[2]), color[3], everywhere)]
        low, high = np.percentile(position[mask], [1, 99])
        edges = np.linspace(low, high, steps + 1)
        result = []
        for index in range(steps):
            where = (position >= edges[index] if index else everywhere) & (position < edges[index + 1] if index < steps - 1 else everywhere)
            color = _between(offsets, values, np.array([(edges[index] + edges[index + 1]) / 2]))[0]
            result.append(((color[0], color[1], color[2]), color[3], where))
        return result


# ---------------------------------------------------------------------------------------------------------- where

def _view(svg: inkex.SvgDocumentElement) -> Tuple[float, float, float, float]:
    try:
        box = svg.get_viewbox()
        if box and len(box) == 4 and box[2] > 0 and box[3] > 0:
            return box[0], box[1], box[2], box[3]
        width, height = float(svg.viewport_width), float(svg.viewport_height)
    except (TypeError, ValueError):
        width = height = 0.0
    return (0.0, 0.0, width, height) if width > 0 and height > 0 else (0.0, 0.0, 100.0, 100.0)


def _moved(node: inkex.BaseElement, look: Look) -> Look:
    shift = _number(node.get('x'), 0.0), _number(node.get('y'), 0.0)
    return replace(look, transform=look.transform @ inkex.Transform(translate=shift))


def _scale_of(transform: inkex.Transform) -> float:
    return float(abs(transform.a * transform.d - transform.b * transform.c)) ** 0.5


def _flatten(node: inkex.ShapeElement, transform: inkex.Transform) -> List[np.ndarray]:
    path = node.get_path().transform(transform).to_superpath()
    inkex.bezier.cspsubdiv(path, 0.1)
    return [np.array([point[1] for point in line], dtype=float) for line in path if len(line) > 1]


def _window_of(lines: List[np.ndarray], size: Tuple[int, ...]) -> Optional[Window]:
    """The part of the picture which holds these lines."""
    points = np.vstack(lines)
    left, top = np.maximum(np.floor(points.min(axis=0)) - 2, 0).astype(int)
    right, bottom = np.minimum(np.ceil(points.max(axis=0)) + 2, [size[1], size[0]]).astype(int)
    return (slice(top, bottom), slice(left, right)) if right > left and bottom > top else None


def _filled(polygons: List[np.ndarray], window: Window) -> np.ndarray:
    mask = np.zeros((window[0].stop - window[0].start, window[1].stop - window[1].start), dtype=np.uint8)
    corner = np.array([window[1].start, window[0].start])
    cv2.fillPoly(mask, [np.round((polygon - corner - 0.5) * 2 ** SHIFT).astype(np.int32) for polygon in polygons], 1, cv2.LINE_8, SHIFT)
    return mask


def _fill_mask(size: Tuple[int, ...], lines: List[np.ndarray], evenodd: bool) -> Optional[Tuple[Window, np.ndarray]]:
    lines = [line for line in lines if len(line) > 2]
    window = _window_of(lines, size) if lines else None
    if window is None:
        return None
    if evenodd or len(lines) == 1:
        return window, _filled(lines, window) > 0
    winding: np.ndarray = np.zeros(1, dtype=np.int16)
    for line in lines:
        x, y = line[:, 0], line[:, 1]
        clockwise = (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0
        winding = winding + _filled([line], window).astype(np.int16) * (1 if clockwise else -1)
    return window, winding != 0


def _stroke_mask(size: Tuple[int, ...], lines: List[np.ndarray], width: float, style: Dict[str, str],
                 scale: float) -> Optional[Tuple[Window, np.ndarray]]:
    cap = {'round': CAP.round, 'square': CAP.square}.get(style.get('stroke-linecap', ''), CAP.flat)
    join = {'round': JOIN.round, 'bevel': JOIN.bevel}.get(style.get('stroke-linejoin', ''), JOIN.mitre)
    pieces = [piece for line in lines for piece in _dashes(LineString(line), style.get('stroke-dasharray', ''), scale)]
    area = unary_union([piece.buffer(width / 2, cap_style=cap, join_style=join, mitre_limit=4.0) for piece in pieces])
    polygons = [[np.array(ring.coords) for ring in (part.exterior, *part.interiors)] for part in getattr(area, 'geoms', [area]) if not part.is_empty]
    window = _window_of([ring for rings in polygons for ring in rings], size) if polygons else None
    if window is None:
        return None
    return window, np.maximum.reduce([_filled(rings, window) for rings in polygons]) > 0


def _dashes(line: LineString, pattern: str, scale: float) -> List[LineString]:
    lengths = [abs(float(value)) * scale for value in re.findall(r'\d*\.?\d+', pattern)]
    if len(lengths) % 2:
        lengths *= 2
    # Tiny dots become a line, thread can't show them
    if not lengths or sum(lengths) < 6 or line.length / sum(lengths) > 500:
        return [line]
    result, position, index = [], 0.0, 0
    while position < line.length:
        if index % 2 == 0:
            result.append(substring(line, position, min(position + max(lengths[index % len(lengths)], 0.1), line.length)))
        position += lengths[index % len(lengths)]
        index += 1
    return [piece for piece in result if isinstance(piece, LineString)]


# ---------------------------------------------------------------------------------------------------------- colors

def _own_style(node: inkex.BaseElement) -> Dict[str, str]:
    """The style of an element itself, also from its classes."""
    try:
        style = node.cascaded_style()
    except Exception:
        style = {**{key: node.get(key) for key in (*INHERITED, 'opacity', 'display', 'clip-path', 'mask') if node.get(key)}, **node.style}
    return {str(key): str(value).replace('!important', '').strip() for key, value in style.items()}


def _reference(value: Optional[str]) -> str:
    match = re.match(r'\s*url\(\s*["\']?#([^)"\']+)["\']?\s*\)', value or '')
    return match.group(1) if match else ''


def _color(value: str, style: Dict[str, str]) -> Optional[Color]:
    if value.lower() == 'currentcolor':
        value = style.get('color', 'black')
    if value in ('none', 'transparent') or value.lower() == 'currentcolor':
        return None
    try:
        color = inkex.Color(value).to('rgb')
    except Exception:
        return 0.0, 0.0, 0.0
    red, green, blue = [float(channel) for channel in list(color)[:3]]
    return red, green, blue


def _alpha(value: str) -> float:
    """rgba(0, 0, 0, 0.5) and #00000080"""
    if match := re.match(r'\s*(?:rgb|hsl)a?\(.*[,/]\s*([\d.]+%?)\s*\)', value):
        return _number(match.group(1), 1.0) if value.count(',') == 3 or '/' in value else 1.0
    if match := re.fullmatch(r'\s*#(?:[\da-fA-F]{6}([\da-fA-F]{2})|[\da-fA-F]{3}([\da-fA-F]))\s*', value):
        return int(match.group(1), 16) / 255 if match.group(1) else int(match.group(2), 16) / 15
    return 1.0


def _stops(gradient: inkex.BaseElement, look: Dict[str, str]) -> List[Tuple[float, List[float]]]:
    result: List[Tuple[float, List[float]]] = []
    for child in gradient:
        if str(child.tag).endswith('}stop'):
            style = _own_style(child)
            color = _color(style.get('stop-color') or 'black', look) or (0.0, 0.0, 0.0)
            offset = min(max(_number(child.get('offset'), 0.0), 0.0), 1.0)
            result.append((max(offset, result[-1][0] if result else 0.0), [*color, _number(style.get('stop-opacity'), 1.0)]))
    return result


def _between(offsets: np.ndarray, values: np.ndarray, positions: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(positions, offsets, values[:, channel]) for channel in range(values.shape[1])], axis=1)


def _along(chain: List[inkex.BaseElement], node: inkex.BaseElement, look: Look, window: Window) -> Optional[np.ndarray]:
    """0...1 for each pixel: where it is between the start and the end of the gradient."""
    def value(name: str, default: str) -> str:
        return str(next((element.get(name) for element in chain if element.get(name)), default))

    to_pixels = look.transform
    if value('gradientUnits', 'objectBoundingBox') == 'objectBoundingBox':
        box = node.get_path().bounding_box()
        if not box or not box.width or not box.height:
            return None
        to_pixels = to_pixels @ inkex.Transform((box.width, 0, 0, box.height, box.left, box.top))
    to_pixels = to_pixels @ inkex.Transform(value('gradientTransform', ''))
    if _scale_of(to_pixels) < 1e-9:
        return None
    rows, columns = np.mgrid[window]
    (a, c, e), (b, d, f) = (-to_pixels).matrix
    x, y = a * (columns + 0.5) + c * (rows + 0.5) + e, b * (columns + 0.5) + d * (rows + 0.5) + f
    if str(chain[0].tag).endswith('}radialGradient'):
        center = [_number(value(name, '50%'), 0.5) for name in ('cx', 'cy')]
        return np.asarray(np.clip(np.hypot(x - center[0], y - center[1]) / max(_number(value('r', '50%'), 0.5), 1e-9), 0, 1))
    start = np.array([_number(value('x1', '0'), 0.0), _number(value('y1', '0'), 0.0)])
    span = np.array([_number(value('x2', '100%'), 1.0), _number(value('y2', '0'), 0.0)]) - start
    if not span.any():
        return None
    return np.asarray(np.clip(((x - start[0]) * span[0] + (y - start[1]) * span[1]) / (span @ span), 0, 1))


def _blend(image: np.ndarray, mask: np.ndarray, color: Color, opacity: float) -> None:
    opacity = min(max(opacity, 0.0), 1.0)
    # a hint of a shadow can't be stitched
    if opacity < 0.05 or not mask.any():
        return
    if opacity == 1:
        image[mask] = (*color, 255)
        return
    below = image[mask]
    alpha = opacity + below[:, 3] / 255 * (1 - opacity)
    rgb = (np.array(color) * opacity + below[:, :3] * (below[:, 3:] / 255) * (1 - opacity)) / alpha[:, None]
    image[mask] = np.concatenate([rgb, alpha[:, None] * 255], axis=1)


def _draw_image(image: np.ndarray, node: inkex.BaseElement, look: Look) -> None:
    data = re.match(r'data:image/[\w.+-]+;base64,(.*)', node.get('xlink:href') or node.get('href') or '', re.S)
    if not data:
        return
    with Image.open(BytesIO(base64.b64decode(data.group(1)))) as opened:
        opened.thumbnail((3000, 3000))
        picture = np.array(opened.convert('RGBA'))
    height, width = picture.shape[:2]
    placement = _moved(node, look).transform @ inkex.Transform(
        scale=(_number(node.get('width'), width) / width, _number(node.get('height'), height) / height))
    warped = cv2.warpAffine(picture, np.array(placement.matrix, dtype=float), (image.shape[1], image.shape[0]), flags=cv2.INTER_AREA)
    visible = warped[..., 3] > 127
    if look.clip is not None:
        visible &= look.clip
    image[visible] = np.concatenate([warped[visible][:, :3], np.full((visible.sum(), 1), 255)], axis=1)


def _number(value: Optional[str], default: float) -> float:
    match = re.match(r'\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)\s*(%?)', str(value)) if value is not None else None
    if not match:
        return default
    number = float(match.group(1))
    return number / 100 if match.group(2) else number

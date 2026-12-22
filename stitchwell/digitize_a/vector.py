# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Draw the shapes of an SVG file with their exact colors and without soft edges, so nothing has to be guessed later."""

import gzip
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import inkex
import numpy as np
from inkex import bezier
from PIL import Image
from shapely import make_valid
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.geometry.base import BaseGeometry

CAPS = {"round": "round", "square": "square"}
JOINS = {"round": "round", "bevel": "bevel"}
SHIFT = 4


def read_svg(path: str, size: int) -> Image.Image:
    data = Path(path).read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    try:
        svg = inkex.load_svg(data).getroot()
        view_box = svg.get_viewbox()
    except Exception as error:
        raise ValueError("This picture is damaged.") from error
    if view_box[2] <= 0 or view_box[3] <= 0:
        view_box = [0, 0, svg.viewport_width, svg.viewport_height]
    if view_box[2] <= 0 or view_box[3] <= 0:
        raise ValueError("This picture is empty.")
    scale = size / max(view_box[2], view_box[3])
    canvas = np.zeros((max(2, round(view_box[3] * scale)), max(2, round(view_box[2] * scale)), 4), dtype=np.float32)
    base = inkex.Transform(scale=scale) @ inkex.Transform(translate=(-view_box[0], -view_box[1]))
    _draw(svg, base, 1.0, canvas, 0)
    return Image.fromarray(np.clip(np.round(canvas), 0, 255).astype(np.uint8), "RGBA")


def _draw(parent: Any, transform: inkex.Transform, opacity: float, canvas: np.ndarray, depth: int) -> None:
    for node in parent:
        if not isinstance(node, inkex.BaseElement) or depth > 20:
            continue
        if isinstance(node, (inkex.Defs, inkex.ClipPath, inkex.Mask, inkex.Marker, inkex.Pattern, inkex.Symbol, inkex.NamedView)):
            continue
        style = node.specified_style()
        if style.get("display") == "none" or style.get("visibility") == "hidden":
            continue
        node_opacity = opacity * _number(node.style.get("opacity", node.get("opacity")), 1.0)
        node_transform = transform @ inkex.Transform(node.get("transform"))
        if isinstance(node, inkex.Use):
            target = node.href
            if target is not None:
                offset = inkex.Transform(translate=(_number(node.get("x"), 0), _number(node.get("y"), 0)))
                wrapper = [target] if not isinstance(target, inkex.Symbol) else target
                _draw(wrapper, node_transform @ offset, node_opacity, canvas, depth + 1)
        elif isinstance(node, (inkex.Group, inkex.Anchor, inkex.Switch)):
            _draw(node, node_transform, node_opacity, canvas, depth + 1)
        elif isinstance(node, inkex.ShapeElement) and not isinstance(node, inkex.TextElement):
            _draw_shape(node, style, node_transform, node_opacity, canvas)


def _draw_shape(node: inkex.ShapeElement, style: inkex.Style, transform: inkex.Transform, opacity: float, canvas: np.ndarray) -> None:
    lines, closed = _flatten(node, transform)
    if not lines:
        return
    fill = _paint(node, style, "fill", "#000000")
    if fill:
        coordinates = [np.round(line * (1 << SHIFT)).astype(np.int32) for line in lines if len(line) > 2]
        mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
        if coordinates and style.get("fill-rule") == "evenodd":
            cv2.fillPoly(mask, coordinates, 255, cv2.LINE_8, SHIFT)
        elif coordinates:
            _fill_nonzero(mask, coordinates)
        _blend(canvas, mask, fill[0], fill[1] * opacity * _number(style.get("fill-opacity"), 1.0))
    stroke = _paint(node, style, "stroke", "none")
    width = _number(style.get("stroke-width"), 1.0) * float(np.sqrt(abs(np.linalg.det(np.array(transform.matrix)[:, :2]))))
    if stroke and width > 0:
        outline = MultiLineString([line if not is_closed else np.concatenate([line, line[:1]])
                                   for line, is_closed in zip(lines, closed)]).buffer(
            width / 2, cap_style=CAPS.get(style.get("stroke-linecap"), "flat"),  # type: ignore[arg-type]
            join_style=JOINS.get(style.get("stroke-linejoin"), "mitre"),  # type: ignore[arg-type]
            mitre_limit=max(_number(style.get("stroke-miterlimit"), 4.0), 1.0))
        mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
        fill_geometry(mask, outline, 255)
        _blend(canvas, mask, stroke[0], stroke[1] * opacity * _number(style.get("stroke-opacity"), 1.0))


def fill_geometry(image: np.ndarray, geometry: BaseGeometry, value: int) -> None:
    """Draw polygons (coordinates in pixels, the center of the first one is 0) with their holes."""
    for polygon in getattr(geometry, "geoms", [geometry]):
        if isinstance(polygon, Polygon) and not polygon.is_empty:
            rings = [polygon.exterior, *polygon.interiors]
            cv2.fillPoly(image, [np.round(np.array(ring.coords)[:, :2] * (1 << SHIFT)).astype(np.int32) for ring in rings],
                         value, cv2.LINE_8, SHIFT)


def _fill_nonzero(mask: np.ndarray, rings: List[np.ndarray]) -> None:
    winding = np.zeros(mask.shape, dtype=np.int16)
    for ring in rings:
        area = make_valid(Polygon(ring.astype(float) / (1 << SHIFT)))
        part = np.zeros(mask.shape, dtype=np.uint8)
        for polygon in getattr(area, "geoms", [area]):
            fill_geometry(part, polygon, 1)
        x, y = ring[:, 0].astype(np.float64), ring[:, 1].astype(np.float64)
        clockwise = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) > 0
        winding += part.astype(np.int16) if clockwise else -part.astype(np.int16)
    mask[winding != 0] = 255


def _blend(canvas: np.ndarray, mask: np.ndarray, color: Tuple[float, float, float], opacity: float) -> None:
    area = mask > 0
    # nearly transparent shadows and shine can't be stitched
    if opacity < 0.08 or not area.any():
        return
    below = canvas[area]
    alpha = below[:, 3:] / 255
    new_alpha = opacity + alpha * (1 - opacity)
    canvas[area, :3] = (np.array(color) * opacity + below[:, :3] * alpha * (1 - opacity)) / new_alpha
    canvas[area, 3] = 255 * new_alpha[:, 0]


def _flatten(node: inkex.ShapeElement, transform: inkex.Transform) -> Tuple[List[np.ndarray], List[bool]]:
    try:
        path = node.get_path().to_superpath()
    except Exception:
        return [], []
    path = path.transform(transform)
    letters = [command.letter for command in node.get_path().to_absolute()]
    lines, closed = [], []
    is_closed = [False] * len(path)
    index = -1
    for letter in letters:
        if letter == "M":
            index += 1
        elif letter == "Z" and 0 <= index < len(is_closed):
            is_closed[index] = True
    for subpath, shut in zip(path, is_closed):
        bezier.cspsubdiv([subpath], 0.2)
        line = np.array([knot[1] for knot in subpath], dtype=float)
        if len(line) > 1:
            lines.append(line)
            closed.append(shut or bool(np.allclose(line[0], line[-1])))
        elif len(line) == 1:
            # a dot, drawn by its round cap
            lines.append(np.concatenate([line, line + 0.01]))
            closed.append(False)
    return lines, closed


def _paint(node: inkex.ShapeElement, style: inkex.Style, name: str, default: str) -> Optional[Tuple[Tuple[float, float, float], float]]:
    """The color (0 to 255) and opacity which is used for fill or stroke."""
    value = str(style.get(name, default) or "none").strip()
    if value in ("none", "transparent", "context-fill", "context-stroke"):
        return None
    if value == "currentColor":
        value = str(style.get("color", "#000000"))
    if value.startswith("url("):
        gradient = node.root.getElementById(value[4:].split(")")[0].strip("\"' #"))
        while gradient is not None and not len(gradient) and getattr(gradient, "href", None) is not None:
            gradient = gradient.href
        stops = [stop for stop in gradient if isinstance(stop, inkex.Stop)] if gradient is not None else []
        if not stops:
            return None
        colors = [_rgb(stop.specified_style().get("stop-color", stop.get("stop-color", "#000000"))) for stop in stops]
        opacity = [_number(stop.specified_style().get("stop-opacity"), 1.0) for stop in stops]
        red, green, blue = np.mean(colors, axis=0)
        return (float(red), float(green), float(blue)), float(np.mean(opacity))
    return _rgb(value), 1.0


def _rgb(value: object) -> Tuple[float, float, float]:
    try:
        red, green, blue = [float(channel) for channel in list(inkex.Color(value).to("rgb"))[:3]]
        return red, green, blue
    except Exception:
        return 0.0, 0.0, 0.0


def _number(value: object, default: float) -> float:
    text = str(value if value is not None else "").strip()
    try:
        if text.endswith("%"):
            return float(text[:-1]) / 100
        return float(text.rstrip("pxmtcin "))
    except ValueError:
        return default


def line_area(points: np.ndarray, width: float) -> BaseGeometry:
    return LineString(points).buffer(width / 2)

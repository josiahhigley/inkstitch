# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Look at what the converter does with pictures: original | stitches as they look on the fabric | numbers.

python -m stitchwell.tools.contact_sheet out.png [--width 100] [--fabric cotton] [--set color_count=5] picture...
"""

import argparse
import importlib
import json
import shutil
import tempfile
from pathlib import Path
from time import monotonic
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image, ImageOps

from .. import service as service_module
from ..checks import DENSE_THREAD, thread_density
from ..model import Item, Project
from ..render import render_stitches

CELL = 620


def convert(picture: str, width: float, fabric: str, settings: Dict[str, Any]) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as directory:
        name = "picture" + Path(picture).suffix.lower()
        shutil.copy(picture, Path(directory) / name)
        service = service_module.Service(directory)
        project = Project(fabric=fabric, items=[Item(type="picture", file=name, name=Path(picture).stem, width=width, settings=settings)])
        start = monotonic()
        result = service.preview(project)
        result["seconds"] = round(monotonic() - start, 1)
    return result


def summary(result: Dict[str, Any]) -> Dict[str, Any]:
    stats, item = result["stats"], next(iter(result["items"].values()))
    runs = [np.array(run["points"]).reshape(-1, 2) for block in result["blocks"] for run in block["runs"]]
    density = thread_density(runs) if runs else np.zeros(1)
    area = max(stats["width"] * stats["height"] / 100, 0.01)
    return {"size": f'{stats["width"]:.0f}x{stats["height"]:.0f}', "stitches": stats["stitches"], "per_cm2": round(stats["stitches"] / area),
            "colors": len({block["color"] for block in result["blocks"]}), "changes": stats["thread_changes"], "trims": stats["trims"],
            "minutes": stats["minutes"], "density_p95": round(float(np.percentile(density, 95)), 1),
            "dense_share": round(float((density > DENSE_THREAD).mean()), 3), "seconds": result["seconds"], "grade": item["grade"],
            "advice": item["advice"], "notes": item["notes"], "errors": item["errors"],
            "checks": [check["title"] for check in result["checks"]]}


def _fit(image: np.ndarray) -> np.ndarray:
    factor = min(CELL / image.shape[0], CELL / image.shape[1])
    image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)
    cell = np.full((CELL, CELL, 3), 255, dtype=np.uint8)
    top, left = (CELL - image.shape[0]) // 2, (CELL - image.shape[1]) // 2
    cell[top:top + image.shape[0], left:left + image.shape[1]] = image
    return cell


def _original(picture: str) -> np.ndarray:
    if picture.lower().endswith(".svg"):
        return np.full((100, 100, 3), 235, dtype=np.uint8)
    image = ImageOps.exif_transpose(Image.open(picture)).convert("RGBA")
    background = Image.new("RGBA", image.size, "white")
    background.alpha_composite(image)
    return np.array(background.convert("RGB"))[:, :, ::-1]


def _row(picture: str, result: Dict[str, Any], numbers: Dict[str, Any]) -> np.ndarray:
    cells = [_fit(_original(picture))]
    if result["blocks"]:
        cells.append(_fit(render_stitches(result["blocks"], result["stats"]["bounds"], 10)))
    else:
        cells.append(np.full((CELL, CELL, 3), 200, dtype=np.uint8))
    row = np.concatenate(cells, axis=1)
    label = np.full((44, row.shape[1], 3), 255, dtype=np.uint8)
    text = (f'{Path(picture).name}: {numbers["size"]} mm, {numbers["stitches"]} st, {numbers["colors"]} colors, {numbers["changes"]} changes, '
            f'{numbers["trims"]} trims, {numbers["minutes"]} min, p95 {numbers["density_p95"]}, {numbers["seconds"]} s, {numbers["grade"]}')
    cv2.putText(label, text, (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([label, row])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("pictures", nargs="+")
    parser.add_argument("--width", type=float, default=100)
    parser.add_argument("--fabric", default="cotton")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=JSON")
    parser.add_argument("--digitizer", help="module to use instead of stitchwell.digitize")
    arguments = parser.parse_args()
    if arguments.digitizer:
        setattr(service_module, "digitize", importlib.import_module(arguments.digitizer))

    settings: Dict[str, Any] = {}
    for setting in arguments.set:
        name, value = setting.split("=", 1)
        try:
            settings[name] = json.loads(value)
        except ValueError:
            settings[name] = value
    rows: List[np.ndarray] = []
    for picture in arguments.pictures:
        result = convert(picture, arguments.width, arguments.fabric, settings)
        numbers = summary(result)
        print(Path(picture).name, json.dumps(numbers, ensure_ascii=False), flush=True)
        rows.append(_row(picture, result, numbers))
    cv2.imwrite(arguments.output, np.concatenate(rows))


if __name__ == "__main__":
    main()

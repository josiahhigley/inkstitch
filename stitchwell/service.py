# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Everything the web page asks for, independent of HTTP."""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import inkex
import numpy as np
from lib.stitch_plan.color_block import ColorBlock
from lib.svg import PIXELS_PER_MM

from . import checks, digitize
from .artwork import Artwork
from .engine import ITEM_TAG, SVG, Engine, Stitched, rgb
from .fabrics import Fabric, get_fabric
from .machine import assign_machine_threads, write_pes
from .model import Item, PictureSettings, Project, picture_settings

# The machine slows down in curves and wide satin
AVERAGE_SPEED = 0.8
MINUTES_PER_THREAD_CHANGE = 1.5
SECONDS_PER_TRIM = 8


class Service:
    def __init__(self, files_dir: str):
        self.files_dir = Path(files_dir)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.engine = Engine(self.find_file, self.digitize)

    # files are stored under their id: "<hash>.<extension>"
    def find_file(self, file_id: str) -> str:
        path = self.files_dir / Path(file_id).name
        if not file_id or not path.is_file():
            raise FileNotFoundError("The original file is missing.")
        return str(path)

    def digitize(self, item: Item, fabric: Fabric) -> Artwork:
        return digitize.digitize(self.find_file(item.file), item.width, _without_angles(picture_settings(item)), fabric)

    def stitch(self, project: Project) -> Stitched:
        return self.engine.stitch(project)

    def preview(self, project: Project) -> Dict[str, Any]:
        stitched = self.stitch(project)
        blocks = _blocks(stitched)
        runs = [np.array(run["points"]).reshape(-1, 2) for block in blocks for run in block["runs"]]
        stats = _stats(blocks, np.concatenate(runs) if runs else np.empty((0, 2)), get_fabric(project.fabric).speed)
        return {
            "blocks": blocks,
            "stats": asdict(stats),
            "checks": [asdict(check) for check in checks.run_checks(stitched, stats, runs)],
            "items": {item_id: {
                "width": round(item.size[0], 2), "height": round(item.size[1], 2),
                "natural_width": round(item.natural_size[0], 2), "natural_height": round(item.natural_size[1], 2),
                "colors": item.colors, "notes": item.notes, "errors": item.errors,
                "grade": item.grade, "advice": item.advice, "background_removed": item.background_removed,
            } for item_id, item in stitched.items.items()},
        }

    def write(self, project: Project, path: str) -> None:
        stitched = self.stitch(project)
        if stitched.plan is None:
            raise ValueError("There is nothing to stitch yet.")
        write_pes(path, stitched.plan, inkex.load_svg(SVG).getroot())


def _without_angles(settings: PictureSettings) -> PictureSettings:
    # they are applied later, so changing them doesn't need a new conversion
    settings.angles = {}
    return settings


def _blocks(stitched: Stitched) -> List[Dict[str, Any]]:
    """What happens at the machine, one block for each thread or stop.  Points are [x, y, x, y, ...] in mm."""
    blocks: List[Dict[str, Any]] = []
    for color_block in stitched.plan or []:
        block = _new_block(color_block)
        blocks.append(block)
        new_run = True
        for stitch in color_block:
            if stitch.stop:
                block["stop"] = True
                block = _new_block(color_block)
                blocks.append(block)
            if stitch.trim or stitch.stop or stitch.color_change:
                block["trims"] += bool(stitch.trim)
                new_run = True
                continue
            item = next((tag[len(ITEM_TAG):] for tag in stitch.tags if tag.startswith(ITEM_TAG)), None)
            runs = block["runs"]
            if new_run or stitch.jump or (item and runs[-1]["item"] and item != runs[-1]["item"]):
                runs.append({"item": item, "points": []})
                new_run = False
            runs[-1]["item"] = runs[-1]["item"] or item
            runs[-1]["points"] += [round(stitch.x / PIXELS_PER_MM, 2), round(stitch.y / PIXELS_PER_MM, 2)]

    for block in blocks:
        block["runs"] = [run for run in block["runs"] if len(run["points"]) > 2]
        block["stitches"] = sum(len(run["points"]) // 2 for run in block["runs"])
    blocks = [block for block in blocks if block["runs"]]
    names = assign_machine_threads([rgb(block["color"]) for block in blocks])
    for block in blocks:
        thread = names[rgb(block["color"])]
        block["machine_name"], block["machine_color"] = thread.name, thread.color
    return blocks


def _new_block(color_block: ColorBlock) -> Dict[str, Any]:
    return {"color": color_block.color.to_hex_str().lower(), "stop": False, "trims": 0, "runs": []}


def _stats(blocks: List[Dict[str, Any]], points: np.ndarray, speed: int) -> checks.Stats:
    stats = checks.Stats()
    if not len(points):
        return stats
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0)
    stats.stitches = len(points)
    stats.bounds = [round(float(value), 2) for value in (left, top, right, bottom)]
    stats.width, stats.height = round(float(right - left), 1), round(float(bottom - top), 1)
    stats.thread_changes = max(len(blocks) - 1, 0)
    stats.trims = sum(block["trims"] for block in blocks)
    stats.minutes = max(1, round(stats.stitches / (speed * AVERAGE_SPEED) + stats.thread_changes * MINUTES_PER_THREAD_CHANGE
                                 + stats.trims * SECONDS_PER_TRIM / 60))
    return stats

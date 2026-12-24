# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What a picture looks like once it has been turned into shapes which can be stitched."""

from dataclasses import dataclass, field
from typing import Dict, List

from shapely.geometry.base import BaseGeometry


@dataclass
class ArtShape:
    """One thing to stitch.  Coordinates are mm, relative to the center of the picture, y points down."""

    # original color, "#rrggbb"
    color: str
    # SVG path data
    d: str
    # "fill": area filled with rows of stitches
    # "satin": a stripe covered with stitches from side to side.  d is either the center line (stroke_width is the width
    #          of the stripe) or two rails and rungs (params contain satin_column)
    # "run": a line of single stitches
    role: str
    # the area which is covered with thread
    geometry: BaseGeometry
    stroke_width: float = 0.0
    # Ink/Stitch parameters without prefix, e.g. {"angle": "30"}.  The settings for the fabric are added later.
    params: Dict[str, str] = field(default_factory=dict)


@dataclass
class Artwork:
    """The result of digitizing a picture.  Shapes are in stitching order: later shapes lie on top."""

    width: float
    height: float
    shapes: List[ArtShape]
    # remarks for the user about what has been changed, e.g. "14 tiny details were left out."
    notes: List[str] = field(default_factory=list)
    # which of the texts in digitize/remarks.py these are, before numbers were put into them
    remarks: List[str] = field(default_factory=list)
    # How well this picture will sew: "good", "fair" or "poor", and the reason in one plain sentence
    grade: str = "good"
    advice: str = ""
    # there was a background and it is not stitched
    background_removed: bool = False
    # Left, top, right and bottom of the original file which the design covers.  0...1, but a border can reach out of the picture.
    part: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])

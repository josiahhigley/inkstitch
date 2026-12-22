# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Turn a picture into shapes which can be stitched, the way a person would do it: in layers.

Big simple areas come first and go on a bit below what lies on top of them.  Outlines and stripes are followed like pen
strokes and become satin columns or lines on top.
"""

from .convert import digitize

__all__ = ["digitize"]

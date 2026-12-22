# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Turn a picture into shapes which can be stitched.

The picture is divided into areas of a few colors which share their borders.  Narrow areas become lines along their middle:
satin, or single stitches if they are thin.  Everything else is filled.
"""

from .convert import digitize

__all__ = ["digitize"]

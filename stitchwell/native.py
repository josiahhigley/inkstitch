# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What only the computer itself can do: USB sticks, Finder, sharing, and finding the subject of a photo.

Everything works on other systems too, as far as it is possible.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Drive:
    # the path where it can be found, for example /Volumes/BROTHER
    id: str
    name: str
    free_mb: int
    ok: bool = True
    # what is wrong with it, in one sentence for the user
    problem: str = ""


def drives() -> List[Drive]:
    """USB sticks which are plugged in, no hard disks and no network drives."""
    return []


def clean_and_eject(drive: Drive, written: List[str]) -> bool:
    """Remove the hidden "._" files which macOS puts next to the written files and eject the stick.  True: safe to unplug."""
    return False


def reveal(path: str) -> None:
    """Show a file in the Finder."""


def share(path: str) -> bool:
    """Open the share menu (AirDrop, Messages, Mail) for a file.  False if this isn't possible."""
    return False


def trash(path: str) -> bool:
    """Move a file to the trash of the system."""
    return False


def subject_mask(path: str) -> Optional[np.ndarray]:
    """The subject of a photo as a mask with the size of the (upright) picture, 0 to 255.  None if the system can't do this."""
    return None

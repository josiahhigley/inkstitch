# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What slow code tells the user while it works."""

from threading import current_thread

from lib.utils.threading import check_stop_flag


def stage(text: str, fraction: float) -> None:
    """Call this before every slow step of converting a picture, for example stage("Finding the colors of {name}", 0.3).

    The page shows the text and how much of the conversion is done (0...1).  If nobody waits for the picture any more this raises
    ExitThread, so don't catch that.  Outside of the app nothing happens.
    """
    check_stop_flag()
    listener = getattr(current_thread(), "on_stage", None)
    if listener is not None:
        listener(text, fraction)

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Remember what was found in a picture: every style, every size and every change of a setting asks the same questions about it."""

import hashlib
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Generic, TypeVar

import numpy as np

T = TypeVar("T")


class Memory(Generic[T]):
    """The answers for the pictures which were looked at last.  Nobody may change an answer.  None isn't remembered."""

    def __init__(self, size: int):
        self.size = size
        self._answers: "OrderedDict[Any, T]" = OrderedDict()
        self._lock = Lock()

    def ask_about_file(self, path: str, question: Any, find: Callable[[], T]) -> T:
        """Like ask, for something which is found in the file itself."""
        file = Path(path).stat()
        return self.ask(np.array([file.st_mtime_ns, file.st_size]), (path, question), find)

    def ask(self, image: np.ndarray, question: Any, find: Callable[[], T]) -> T:
        """question: everything besides the image which changes the answer"""
        key = hashlib.blake2b(np.ascontiguousarray(image).data, digest_size=16).digest(), image.shape, question
        with self._lock:
            if key in self._answers:
                self._answers.move_to_end(key)
                return self._answers[key]
        answer = find()
        if answer is None:
            # perhaps it is possible the next time
            return answer
        with self._lock:
            self._answers[key] = answer
            while len(self._answers) > self.size:
                self._answers.popitem(last=False)
        return answer

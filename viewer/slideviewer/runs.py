"""One run at a time on the graphics card; a new run cancels the one in progress."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

from slideviewer.tiling import Cancelled

T = TypeVar("T")


class RunManager:
    """Serialises runs and tells an older run to stop as soon as a newer one is asked for."""

    def __init__(self) -> None:
        self._counter_lock = threading.Lock()
        self._device_lock = threading.Lock()
        self._latest = 0

    def run(self, work: Callable[[Callable[[], bool]], T]) -> T:
        """Run work(cancel) once the device is free. Raises Cancelled if a newer run arrives.

        cancel() returns True as soon as a newer run has been requested; work should check it
        between batches and raise Cancelled.
        """
        with self._counter_lock:
            self._latest += 1
            mine = self._latest

        def cancel() -> bool:
            return self._latest != mine

        with self._device_lock:
            if cancel():
                raise Cancelled()
            return work(cancel)

"""One run at a time on the graphics card; a new run, or a cancel, stops the one in progress.

The run in progress reports what it is doing (its stage, and how many patches of how many are
done), so that the page can show real progress instead of a stopwatch.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

from slideviewer.tiling import Cancelled

T = TypeVar("T")


class Ticket:
    """Handed to a run as its cancel function: call it to learn whether the run should stop.

    It also carries stage() and progress(), which the run calls to report what it is doing.
    """

    def __init__(self, manager: RunManager, number: int) -> None:
        self._manager, self.number = manager, number

    def __call__(self) -> bool:
        """True once a newer run or a cancel has been asked for."""
        return self._manager._latest != self.number

    def stage(self, name: str, detail: str = "") -> None:
        """Report a new stage, such as "loading", "reading" or "finding"; resets the progress."""
        self._manager._report(self.number, {"stage": name, "detail": detail, "done": 0, "total": 0})

    def progress(self, done: int, total: int) -> None:
        """Report how many units of the current stage are done."""
        self._manager._report(self.number, {"done": done, "total": total})


class RunManager:
    """Serialises runs and tells an older run to stop as soon as a newer one is asked for."""

    def __init__(self) -> None:
        self._counter_lock = threading.Lock()
        self._device_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._latest = 0
        self._status: dict = {"run": 0, "stage": "idle", "detail": "", "done": 0, "total": 0}

    def run(self, work: Callable[[Ticket], T], stage: str = "waiting") -> T:
        """Run work(ticket) once the device is free. Raises Cancelled if a newer run arrives.

        Calling the ticket returns True as soon as a newer run or a cancel has been asked for;
        work should check it between batches and raise Cancelled.
        """
        with self._counter_lock:
            self._latest += 1
            ticket = Ticket(self, self._latest)
        ticket.stage(stage)
        try:
            with self._device_lock:
                if ticket():
                    raise Cancelled()
                ticket.stage("running")
                return work(ticket)
        finally:
            self._report(ticket.number, {"stage": "idle", "detail": "", "done": 0, "total": 0})

    def cancel(self) -> None:
        """Stop the run in progress, if any, at its next check."""
        with self._counter_lock:
            self._latest += 1

    def status(self) -> dict:
        """What the current run is doing: {"run", "stage", "detail", "done", "total"}."""
        with self._status_lock:
            return dict(self._status)

    def _report(self, number: int, fields: dict) -> None:
        """Update the status, unless a newer run has already taken it over."""
        with self._status_lock:
            if number >= self._status["run"]:
                self._status = {**self._status, **fields, "run": number}

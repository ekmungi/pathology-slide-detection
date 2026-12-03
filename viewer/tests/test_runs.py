"""Run progress, cancelling a run, and the order in which models are offered."""

import json
import threading

import numpy as np
import pytest

from slideviewer.adapters import list_models
from slideviewer.runs import RunManager
from slideviewer.tiling import Cancelled, detect_in_patches


def test_a_run_reports_its_stage_and_progress_then_goes_idle():
    manager, seen = RunManager(), []

    def work(ticket):
        ticket.stage("finding", "a model")
        ticket.progress(3, 8)
        seen.append(manager.status())
        return "done"

    assert manager.run(work) == "done"
    assert seen[0]["stage"] == "finding" and seen[0]["detail"] == "a model"
    assert (seen[0]["done"], seen[0]["total"]) == (3, 8)
    assert manager.status()["stage"] == "idle"


def test_cancel_stops_the_run_at_its_next_check():
    manager, started = RunManager(), threading.Event()

    def work(ticket):
        started.set()
        while not ticket():
            pass
        raise Cancelled()

    thread_result = {}
    thread = threading.Thread(target=lambda: thread_result.setdefault("error", _run_and_catch(manager, work)))
    thread.start()
    started.wait(5)
    manager.cancel()
    thread.join(5)
    assert thread_result["error"] == "cancelled"


def _run_and_catch(manager, work):
    try:
        manager.run(work)
    except Cancelled:
        return "cancelled"
    return "finished"


def test_patches_report_progress_through_the_cancel_function():
    reports = []

    class Ticket:
        def __call__(self):
            return False

        def progress(self, done, total):
            reports.append((done, total))

    region = np.zeros((600, 600, 3), np.uint8)
    detect_in_patches(region, lambda batch: [[] for _ in batch], patch=256, margin=16, batch_size=4, cancel=Ticket())
    assert reports[-1][0] == reports[-1][1] and len(reports) == -(-reports[-1][1] // 4)


def test_own_models_come_first_and_the_classical_finder_last(tmp_path):
    folder = tmp_path / "aaa-own"
    folder.mkdir()
    (folder / "model.json").write_text(json.dumps({"adapter": "classic", "mpp": 0.5, "classes": ["nucleus"]}))
    ids = [spec.id for spec in list_models(tmp_path)]
    assert ids[0] == "aaa-own" and ids[-1] == "classic"
    assert ids.index("kongnet-conic") < ids.index("hovernet-pannuke")  # HoVer-Net is marked slow


@pytest.mark.parametrize("path", ["/api/progress"])
def test_progress_endpoint_starts_idle(path, tmp_path):
    from fastapi.testclient import TestClient

    from slideviewer.server import create_app

    client = TestClient(create_app(tmp_path, tmp_path, device="cpu"), base_url="http://127.0.0.1:8000")
    assert client.get(path).json()["stage"] == "idle"
    assert client.post("/api/cancel").json() == {"cancelled": True}


def test_runs_of_one_group_queue_in_order_and_the_status_lists_the_waiting_ones():
    import threading
    import time

    from slideviewer.runs import RunManager

    runs, release, order, statuses = RunManager(), threading.Event(), [], []

    def slow(ticket):
        release.wait(2)
        order.append("a")

    def quick(name):
        return lambda ticket: order.append(name)

    threads = [threading.Thread(target=runs.run, args=(slow,), kwargs={"group": "g1", "label": "a"})]
    threads[0].start()
    time.sleep(0.05)
    for name in ("b", "c"):
        threads.append(threading.Thread(target=runs.run, args=(quick(name),), kwargs={"group": "g1", "label": name}))
        threads[-1].start()
        time.sleep(0.05)
    statuses.append(runs.status())
    release.set()
    for t in threads:
        t.join(3)
    assert order == ["a", "b", "c"]  # every pane of one selection runs, first come first served
    assert statuses[0]["model"] == "a" and statuses[0]["waiting"] == ["b", "c"]
    assert runs.status()["stage"] == "idle" and runs.status()["waiting"] == []


def test_a_new_group_stops_the_older_groups_runs_waiting_or_running():
    import threading
    import time

    from slideviewer.runs import RunManager
    from slideviewer.tiling import Cancelled

    runs, outcomes = RunManager(), {}

    def until_cancelled(ticket):
        while not ticket():
            time.sleep(0.01)
        raise Cancelled()

    def record(name, work, group):
        try:
            runs.run(work, group=group, label=name)
            outcomes[name] = "done"
        except Cancelled:
            outcomes[name] = "cancelled"

    old = [threading.Thread(target=record, args=(n, until_cancelled, "g1")) for n in ("a", "b")]
    for t in old:
        t.start()
        time.sleep(0.05)
    new = threading.Thread(target=record, args=("c", lambda ticket: None, "g2"))
    new.start()
    for t in [*old, new]:
        t.join(3)
    assert outcomes == {"a": "cancelled", "b": "cancelled", "c": "done"}


def test_a_background_run_neither_stops_nor_is_stopped_by_a_selections_runs():
    import threading
    import time

    from slideviewer.runs import RunManager
    from slideviewer.tiling import Cancelled

    runs, outcomes, release = RunManager(), {}, threading.Event()

    def record(name, work, **options):
        try:
            runs.run(work, label=name, **options)
            outcomes[name] = "done"
        except Cancelled:
            outcomes[name] = "cancelled"

    def warm(ticket):  # a start-up warm-up, which loads a model and never checks the ticket
        release.wait(2)

    first = threading.Thread(target=record, args=("warm-1", warm), kwargs={"background": True})
    first.start()
    time.sleep(0.05)
    pane = threading.Thread(target=record, args=("pane", lambda ticket: None), kwargs={"group": "g1"})
    pane.start()
    time.sleep(0.05)
    second = threading.Thread(target=record, args=("warm-2", lambda ticket: None), kwargs={"background": True})
    second.start()  # the next model's warm-up, asked for while the pane's run waits
    time.sleep(0.05)
    assert runs.status()["waiting"] == ["pane", "warm-2"]
    release.set()
    for t in (first, pane, second):
        t.join(3)
    assert outcomes == {"warm-1": "done", "pane": "done", "warm-2": "done"}

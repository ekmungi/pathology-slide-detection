"""Tests for the count of earlier test readings in rundata.py: by the items a test run shares with earlier ones.

A test run counts every earlier test run on the same dataset that read at least one of its items, whatever its split
or part name, and the readings listed by hand for its dataset.

Reads: only temporary folders the tests build (run.json and items.jsonl files of earlier runs).
Writes or returns: nothing outside the temporary folders.
Used by: pytest, as part of the template's test suite.
"""
import json

import pytest

import rundata


def keys(dataset, ids):
    """Returns the item keys of the item ids of a dataset, as a set."""
    return {rundata.item_key(dataset, item_id) for item_id in ids}


def write_run(experiments, relative, *, ids=(), dataset="virus", kind="test", started="2026-12-11T09:00:00+00:00",
              run_format=2, items=True):
    """Writes <experiments>/<relative>/run.json and its items.jsonl, whose test items are `ids` of `dataset`.

    `items=False` leaves items.jsonl out. A run that reads no part of `dataset` names no test part.
    """
    folder = experiments / relative
    folder.mkdir(parents=True)
    test_parts = [{"dataset": dataset, "part": "test", "fingerprint": "f"}] if kind == "test" else []
    run = {"format": run_format, "kind": kind, "started": started,
           "data": {"training": [], "validation": [], "test": test_parts}}
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    if items:
        part = rundata.Part(dataset, "test", "test" if kind == "test" else "training",
                            tuple((key, None) for key in sorted(keys(dataset, ids))), "cannot be identified", None)
        rundata.write_items(folder / "items.jsonl", [part])
    return folder


def test_new_split_sharing_items_counts_the_earlier_run(tmp_path):
    experiments = tmp_path / "experiments"
    write_run(experiments, "exp-002/run-001", ids=[f"test/{n}" for n in range(6)])
    mine = keys("virus", [f"test/{n}" for n in range(2, 6)] + ["test/40", "test/41"])
    found = rundata.earlier_readings(experiments, "virus", mine)
    assert found == [{"run": "exp-002/run-001", "date": "2026-12-11", "recorded_in": None, "shared": 4}]
    assert len(found) + 1 == 2   # the new test part's reading


def test_crashed_earlier_run_is_counted(tmp_path):
    experiments = tmp_path / "experiments"
    crashed = write_run(experiments, "viruses/exp-003/run-001", ids=["a", "b"], started="2026-12-09T09:00:00+00:00")
    assert not (crashed / "metrics.json").exists()
    write_run(experiments, "exp-004/run-001", ids=["b"], started="2026-12-10T09:00:00+00:00")
    found = rundata.earlier_readings(experiments, "virus", keys("virus", ["a", "b"]))
    assert [(reading["run"], reading["shared"]) for reading in found] == [("viruses/exp-003/run-001", 2),
                                                                         ("exp-004/run-001", 1)]
    before = rundata.earlier_readings(experiments, "virus", keys("virus", ["a", "b"]),
                                      before="2026-12-10T08:00:00+00:00")
    assert [reading["run"] for reading in before] == ["viruses/exp-003/run-001"]


def test_runs_that_share_no_item_are_not_counted(tmp_path):
    experiments = tmp_path / "experiments"
    write_run(experiments, "exp-001/run-001", ids=["a", "b"])
    write_run(experiments, "exp-001/run-002", kind="training", ids=["c"])
    assert rundata.earlier_readings(experiments, "virus", keys("virus", ["c", "d"])) == []


def test_missing_items_file_refuses(tmp_path):
    experiments = tmp_path / "experiments"
    write_run(experiments, "exp-001/run-001", ids=["a"], items=False)
    with pytest.raises(SystemExit) as refusal:
        rundata.earlier_readings(experiments, "virus", keys("virus", ["a"]))
    assert "exp-001/run-001" in str(refusal.value) and "items.jsonl" in str(refusal.value)


def test_unreadable_items_file_refuses(tmp_path):
    experiments = tmp_path / "experiments"
    folder = write_run(experiments, "exp-001/run-001", ids=["a"])
    (folder / "items.jsonl").write_text("{not json\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="exp-001/run-001"):
        rundata.earlier_readings(experiments, "virus", keys("virus", ["a"]))


def test_a_test_run_on_another_dataset_needs_no_items_file(tmp_path):
    experiments = tmp_path / "experiments"
    write_run(experiments, "exp-001/run-001", dataset="plates", ids=["a"], items=False)
    assert rundata.earlier_readings(experiments, "virus", keys("virus", ["a"])) == []


def test_an_unreadable_run_file_is_refused_not_skipped(tmp_path):
    experiments = tmp_path / "experiments"
    folder = experiments / "exp-001" / "run-001"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as refusal:
        rundata.earlier_readings(experiments, "virus", keys("virus", ["a"]))
    assert "exp-001/run-001" in str(refusal.value)


def test_other_dataset_with_same_ids_is_not_counted(tmp_path):
    experiments = tmp_path / "experiments"
    write_run(experiments, "exp-001/run-001", dataset="plates", ids=["test/1", "test/2"])
    assert rundata.earlier_readings(experiments, "virus", keys("virus", ["test/1", "test/2"])) == []
    assert rundata.earlier_readings(experiments, "plates", keys("plates", ["test/1"]))[0]["shared"] == 1


def test_format_1_earlier_run_is_counted(tmp_path):
    experiments = tmp_path / "experiments"
    write_run(experiments, "exp-001/run-001", ids=["a", "b", "c"], run_format=1)
    found = rundata.earlier_readings(experiments, "virus", keys("virus", ["b", "c", "d"]))
    assert [(reading["run"], reading["shared"]) for reading in found] == [("exp-001/run-001", 2)]


def test_no_experiments_folder_gives_no_readings(tmp_path):
    assert rundata.earlier_readings(tmp_path / "experiments", "virus", keys("virus", ["a"])) == []


def test_hand_reading_counts_for_every_test_part_of_its_dataset():
    hand = [{"date": "2026-12-07", "dataset": "virus", "part": "test", "recorded_in": "lab book"},
            {"date": "2026-12-08", "dataset": "virus", "part": "specimens-test", "recorded_in": "notes"},
            {"date": "2026-12-09", "dataset": "plates", "part": "test", "recorded_in": "notes"}]
    assert rundata.hand_readings_for(hand, "virus") == [
        {"run": None, "date": "2026-12-07", "recorded_in": "lab book", "shared": None},
        {"run": None, "date": "2026-12-08", "recorded_in": "notes", "shared": None}]
    assert rundata.hand_readings_for(hand, "other") == []

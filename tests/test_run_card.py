"""Tests that both trainings ask for the experiment's card before they read data or make the run folder.

Reads: the project's measures.toml.
Writes or returns: temporary folders only.
Used by: pytest.
"""
import json

import pytest

import cards
import expcard
import measures
import paths
import rungate
import train
from plaques import train as plaque_train

TASKS = {train.TARGET: train.TASK, plaque_train.TARGET: plaque_train.TASK}


def write_card(root, target, task, exp="exp-090"):
    """Writes a valid, open card for one experiment of a target below `root`."""
    card = {**cards.card(), "project": paths.PROJECT, "experiment": exp, "task": task, "measures_fingerprint": None}
    assert expcard.problems(card) == []
    path = root / "experiments" / target / exp / "card.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(card), encoding="utf-8")


def test_the_measures_file_is_valid_and_holds_the_task_of_each_training():
    document = measures.read(paths.project_root() / measures.FILE_NAME)
    assert measures.problems(document) == []
    for target, task in TASKS.items():
        assert measures.find_task(document, task, target) is not None
    assert {task["target"] for task in document["task"]} <= set(paths.TARGETS)


@pytest.mark.parametrize("exp, target", [("exp-090", "cells"), ("plaques/exp-090", "plaques")])
def test_a_run_without_a_card_stops_before_any_data_is_read(tmp_path, exp, target):
    with pytest.raises(SystemExit, match="card"):
        train.main(["--exp", exp, "--run-id", "run-001", "--artifact-root", str(tmp_path), "--data-dir", str(tmp_path / "none")])
    assert not (tmp_path / "experiments" / target).exists()


@pytest.mark.parametrize("target", sorted(TASKS))
def test_an_open_card_for_the_task_lets_the_run_start(tmp_path, target):
    write_card(tmp_path, target, TASKS[target])
    rungate.check(tmp_path / "experiments" / target / "exp-090" / "run-001", task=TASKS[target], kind="training")


def test_a_card_for_another_task_is_refused(tmp_path):
    write_card(tmp_path, "cells", TASKS["plaques"])
    with pytest.raises(SystemExit, match="viral-plaque counting"):
        rungate.check(tmp_path / "experiments" / "cells" / "exp-090" / "run-001", task=TASKS["cells"], kind="training")


@pytest.mark.parametrize("target", sorted(TASKS))
def test_a_smoke_run_needs_no_card(tmp_path, target):
    assert rungate.check(paths.run_dir("scratch", "smoke-001", tmp_path, target=target), task=TASKS[target], kind="training") == []

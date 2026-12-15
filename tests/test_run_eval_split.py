"""Tests for the test script with splits: each data entry names its split, run.json records it, and a test run counts
every earlier test run that read one of its images, whatever its split or part name.

The tests use the stand-in evaluation module of eval_standin.py, so they need no image, model or graphics card.

Reads: only the files the tests write under pytest's temporary folder.
Writes or returns: nothing outside that folder.
Used by: pytest, as part of the template's test suite.
"""
import json

import pytest

import paths
import run_eval
from eval_standin import StandIn, plates, settings, trained_model


def quiet(message):
    """Swallows the log lines."""


@pytest.fixture(autouse=True)
def code(tmp_path, monkeypatch):
    """Makes tmp_path/code the project's code folder, where the readings listed by hand are kept."""
    folder = tmp_path / "code"
    (folder / "specs").mkdir(parents=True)
    monkeypatch.setattr(paths, "project_root", lambda: folder)
    monkeypatch.delenv("ARTIFACT_ROOT", raising=False)
    return folder


def start(tmp_path, text, project, *, run_id="run-001"):
    """Writes the settings file and runs run_eval.run in exp-002; returns its metrics."""
    spec = tmp_path / "spec.toml"
    spec.write_text(text, encoding="utf-8")
    argv = ["--spec", str(spec), "--exp", "exp-002", "--run-id", run_id, "--artifact-root", str(tmp_path / "art")]
    return run_eval.run(run_eval.parse_args(argv), project, say=quiet)


def saved_test_part(tmp_path, run_id):
    """Returns the one test part of the run.json of exp-002/<run_id>."""
    run = json.loads((paths.run_dir("exp-002", run_id, tmp_path / "art") / "run.json").read_text(encoding="utf-8"))
    [part] = run["data"]["test"]
    return part


def test_entry_without_split_is_refused(tmp_path):
    text = settings([trained_model(tmp_path / "art")]).replace('split = "plates-v1"\n', "")
    with pytest.raises(SystemExit, match=r"\[\[evaluate\.data\]\] entry 1 has no split"):
        start(tmp_path, text, StandIn({("plates", "test"): plates()}))
    assert not paths.run_dir("exp-002", "run-001", tmp_path / "art").exists()


def test_run_json_names_the_split_of_each_test_part(tmp_path):
    start(tmp_path, settings([trained_model(tmp_path / "art")]), StandIn({("plates", "test"): plates()}))
    assert saved_test_part(tmp_path, "run-001")["split"] == "plates-v1"


def test_new_split_sharing_items_counts_the_earlier_run(tmp_path):
    model = trained_model(tmp_path / "art")
    earlier = plates(6)
    start(tmp_path, settings([model]), StandIn({("plates", "test"): earlier}))
    later = earlier[2:] + plates(4, prefix="new")          # 4 of its 8 images were read by the first run
    start(tmp_path, settings([model], data=(("plates", "test-v2"),)), StandIn({("plates", "test-v2"): later}),
          run_id="run-002")
    part = saved_test_part(tmp_path, "run-002")
    assert part["reading"] == 2
    assert part["earlier_readings"] == [{"run": "exp-002/run-001", "date": part["earlier_readings"][0]["date"],
                                         "recorded_in": None, "shared": 4}]


def test_new_split_without_shared_items_is_a_first_reading(tmp_path):
    model = trained_model(tmp_path / "art")
    start(tmp_path, settings([model]), StandIn({("plates", "test"): plates(6)}))
    start(tmp_path, settings([model]), StandIn({("plates", "test"): plates(6, prefix="new")}), run_id="run-002")
    part = saved_test_part(tmp_path, "run-002")
    assert (part["reading"], part["earlier_readings"]) == (1, [])


def test_hand_reading_counts_for_every_test_part_of_its_dataset(tmp_path, code):
    (code / "specs" / "earlier_test_readings.toml").write_text(
        '[[reading]]\ndate = 2026-12-07\ndataset = "plates"\npart = "an older part name"\nrecorded_in = "lab book"\n'
        '\n[[reading]]\ndate = 2026-12-08\ndataset = "other plates"\npart = "test"\nrecorded_in = "lab book"\n',
        encoding="utf-8")
    start(tmp_path, settings([trained_model(tmp_path / "art")]), StandIn({("plates", "test"): plates()}))
    part = saved_test_part(tmp_path, "run-001")
    assert part["reading"] == 2
    assert part["earlier_readings"] == [{"run": None, "date": "2026-12-07", "recorded_in": "lab book", "shared": None}]

"""Tests of rungate.py: a run in an experiment folder needs a valid card that allows it, and the measures it names.

Reads: nothing outside the temporary folders the tests build.
Writes or returns: experiment folders with cards, and measures.toml files, in temporary folders.
Used by: pytest.
"""
import json
import shutil

import pytest

import cards
import expcard
import measures
import paths
import rungate

MEASURES = paths.project_root() / "tests" / "example_measures.toml"     # the template's digit example, not this project's
GATE = [{"name": "accuracy", "group": "all", "value": 0.98, "better": "higher", "decides": True}]


def run_dir(root, experiment="exp-001", target=None):
    """Returns the folder a run would get, without making it."""
    return paths.exp_dir(experiment, root, target=target) / "run-001"


def code(tmp_path, with_measures=True):
    """Returns a code folder that holds a copy of the example measures as measures.toml, or none."""
    folder = tmp_path / "code"
    folder.mkdir(exist_ok=True)
    if with_measures:
        shutil.copy(MEASURES, folder / "measures.toml")
    return folder


def task_fingerprint():
    """Returns the fingerprint of the template's digit task."""
    return measures.fingerprint(measures.find_task(measures.read(MEASURES), "digit recognition", ""))


def check(root, code_dir, *, kind="training", targets=(), experiment="exp-001", target=None):
    """Runs the gate for a run in the experiment, with the template's task."""
    return rungate.check(run_dir(root, experiment, target), task="digit recognition", kind=kind, targets=targets,
                         code_dir=code_dir)


class TestTheCard:
    def test_a_valid_card_lets_the_run_start_and_makes_no_folder(self, tmp_path):
        cards.write(tmp_path, cards.card())
        assert isinstance(check(tmp_path, code(tmp_path)), list)
        assert not run_dir(tmp_path).exists()

    def test_a_missing_card_is_refused_with_what_to_do(self, tmp_path):
        with pytest.raises(SystemExit, match="exp-001 has no card.json.*colabtool card write.*Drive has synced"):
            check(tmp_path, code(tmp_path))
        assert not paths.exp_dir("exp-001", tmp_path).exists()

    def test_a_scratch_run_needs_no_card(self, tmp_path):
        folder = paths.scratch_dir(tmp_path) / "smoke-001"
        assert rungate.check(folder, task="digit recognition", kind="training", code_dir=code(tmp_path)) == []

    @pytest.mark.parametrize("value,words", [
        (cards.card(mode="fast"), "mode must be one of"),
        (cards.card(experiment="exp-009"), "belongs to exp-009"),
        (cards.card(task="plate counting"), "'plate counting'"),
        (cards.card(project="another"), "for the project 'another'"),
        (cards.card(outcome={"verdict": "measured", "summary": "Done.", "runs": ["run-001"],
                             "closed": "2026-12-13T09:00:00+00:00"}), "was closed on 2026-12-13"),
        (cards.test_reading(experiment="exp-001"), "only the test script makes"),
    ])
    def test_a_card_that_does_not_allow_the_run_is_refused(self, tmp_path, value, words):
        folder = paths.exp_dir("exp-001", tmp_path)      # the card sits in this run's folder, whatever it names
        folder.mkdir(parents=True)
        (folder / expcard.FILE_NAME).write_text(json.dumps(value), encoding="utf-8")
        with pytest.raises(SystemExit, match=words):
            check(tmp_path, code(tmp_path))

    @staticmethod
    def recorded_afterwards(**changes):
        """Returns a valid card recorded afterwards by colabtool card backfill: closed, measured, one old run."""
        moment = "2026-12-14T09:00:00+00:00"
        recorded = {"recorded": moment, "first_run_started": None, "written_before": None, "measures_fingerprint": None,
                    "runs": [{"run": "run-001", "had_run_json": False, "started": None, "files": []}],
                    "measured": [], "other_folders": [], "notes": []}
        outcome = {"verdict": "measured", "summary": "Accuracy was 0.97.", "runs": ["run-001"], "closed": moment}
        return cards.card(**{"hypothesis": None, "expected": None, "agreed": {"by": "the owner", "date": "2026-12-14"},
                             "written": moment, "outcome": outcome, "recorded_afterwards": recorded, **changes})

    @pytest.mark.parametrize("kind", ["training", "validation"])
    def test_a_card_recorded_afterwards_is_closed_and_refuses_every_new_run(self, tmp_path, kind):
        """An old experiment's card, written after its runs by colabtool card backfill, takes no new run."""
        value = self.recorded_afterwards()
        assert expcard.problems(value) == []
        cards.write(tmp_path, value)
        with pytest.raises(SystemExit, match="was closed on 2026-12-14, when its card was recorded afterwards"):
            check(tmp_path, code(tmp_path), kind=kind)

    def test_a_test_reading_recorded_afterwards_refuses_a_test_run(self, tmp_path):
        """A test reading recorded afterwards is closed too, so the test script starts no new reading under it."""
        value = self.recorded_afterwards(mode="systematic", purpose="test reading", change=None)
        assert expcard.problems(value) == []
        cards.write(tmp_path, value)
        with pytest.raises(SystemExit, match="was closed on 2026-12-14, when its card was recorded afterwards"):
            check(tmp_path, code(tmp_path), kind="test", targets=GATE)

    def test_a_test_run_needs_a_test_reading_card(self, tmp_path):
        cards.write(tmp_path, cards.card())
        with pytest.raises(SystemExit, match="needs a card whose purpose is a test reading"):
            check(tmp_path, code(tmp_path), kind="test", targets=GATE)

    def test_a_card_in_a_target_folder_is_found_and_its_target_level_used(self, tmp_path, monkeypatch):
        monkeypatch.setattr(paths, "TARGETS", ("plates",))
        cards.write(tmp_path, cards.test_reading(experiment="exp-001"), target="plates")
        with pytest.raises(SystemExit, match="has no task 'digit recognition' with the target plates"):
            check(tmp_path, code(tmp_path), kind="test", targets=GATE, target="plates")


class TestTheMeasures:
    def test_a_card_that_names_the_measures_needs_the_same_ones_in_the_code(self, tmp_path):
        cards.write(tmp_path, cards.card(measures_fingerprint=task_fingerprint()))
        assert check(tmp_path, code(tmp_path)) == []

    def test_changed_measures_are_refused(self, tmp_path):
        cards.write(tmp_path, cards.card(measures_fingerprint="0" * 64))
        with pytest.raises(SystemExit, match="differ from the version the card names"):
            check(tmp_path, code(tmp_path))

    def test_a_card_that_names_measures_is_refused_when_the_code_has_none(self, tmp_path):
        cards.write(tmp_path, cards.card(measures_fingerprint=task_fingerprint()))
        with pytest.raises(SystemExit, match="the code has no measures.toml"):
            check(tmp_path, code(tmp_path, with_measures=False))

    def test_a_card_without_a_fingerprint_gets_a_note_when_the_code_has_the_task(self, tmp_path):
        cards.write(tmp_path, cards.card())
        assert "names no version of the measures" in check(tmp_path, code(tmp_path))[0]

    def test_an_invalid_measures_file_is_refused(self, tmp_path):
        folder = code(tmp_path)
        (folder / "measures.toml").write_text("format = 1\n", encoding="utf-8")
        cards.write(tmp_path, cards.card())
        with pytest.raises(SystemExit, match="measures.toml is not valid"):
            check(tmp_path, folder)


class TestATestRun:
    def test_the_agreed_targets_pass(self, tmp_path):
        cards.write(tmp_path, cards.test_reading(experiment="exp-001"))
        assert check(tmp_path, code(tmp_path), kind="test", targets=GATE) == [
            "the card names no version of the measures, and the code's measures.toml holds this task"]

    def test_a_target_that_differs_is_refused(self, tmp_path):
        cards.write(tmp_path, cards.test_reading(experiment="exp-001"))
        with pytest.raises(SystemExit, match="is 0.97, and the agreed target is 0.98"):
            check(tmp_path, code(tmp_path), kind="test", targets=[{**GATE[0], "value": 0.97}])

    def test_a_task_missing_from_the_file_is_refused(self, tmp_path):
        cards.write(tmp_path, cards.test_reading(experiment="exp-001", task="plate counting"))
        with pytest.raises(SystemExit, match="has no task 'plate counting'"):
            rungate.check(run_dir(tmp_path), task="plate counting", kind="test", targets=GATE, code_dir=code(tmp_path))

    def test_a_project_without_the_file_gets_a_note_only(self, tmp_path):
        cards.write(tmp_path, cards.test_reading(experiment="exp-001"))
        notes = check(tmp_path, code(tmp_path, with_measures=False), kind="test", targets=GATE)
        assert "no measures.toml" in notes[0]

    def test_the_card_helper_writes_json(self, tmp_path):
        assert json.loads(cards.write(tmp_path, cards.card()).read_text(encoding="utf-8"))["mode"] == "quick"

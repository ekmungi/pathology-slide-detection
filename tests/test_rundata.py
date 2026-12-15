"""Tests for rundata.py: item and unit keys, data parts, the shared-item count, the hand readings and predictions.

The count of earlier test readings is tested in test_rundata_readings.py.

Reads: only temporary folders the tests build (source notes, a hand-readings file, items and predictions files).
Writes or returns: nothing outside the temporary folders.
Used by: pytest, as part of the template's test suite.
"""
import json

import pytest

import rundata


# --- Keys and fingerprints ---


def test_same_image_same_key_in_every_run():
    first = rundata.item_key("MNIST", "test/5")
    second = rundata.item_key("MNIST", "test/5")
    assert first == second
    assert len(first) == 16
    assert all(character in "0123456789abcdef" for character in first)
    assert "test/5" not in first


def test_mnist_parts_do_not_collide():
    assert rundata.item_key("MNIST", "train/5") != rundata.item_key("MNIST", "test/5")
    assert rundata.item_key("MNIST", "test/5") != rundata.item_key("OTHER", "test/5")
    assert rundata.unit_key("plate", "7") == rundata.item_key("plate", "7")


def test_fingerprint_ignores_order():
    keys = [rundata.item_key("d", str(number)) for number in range(5)]
    assert rundata.fingerprint(keys) == rundata.fingerprint(list(reversed(keys)))
    assert rundata.fingerprint(keys) != rundata.fingerprint(keys[:-1])


def test_dataset_version_covers_the_file_lines_only(tmp_path):
    digest_a, digest_b = "a" * 64, "b" * 64
    note = tmp_path / "source.md"
    note.write_text(f"# MNIST\n\n- source: x\n\n## Files\n\n- b.gz  sha256={digest_b}  size=3\n"
                    f"- a.gz  sha256={digest_a}\n", encoding="utf-8")
    first = rundata.dataset_version(note)
    note.write_text(f"# Another title\n\n- source: y\n\n## Files\n\n- a.gz  sha256={digest_a}  size=9\n"
                    f"- b.gz  sha256={digest_b}\n", encoding="utf-8")
    assert rundata.dataset_version(note) == first
    note.write_text(f"## Files\n\n- a.gz  sha256={digest_a}\n- b.gz  sha256={'c' * 64}\n", encoding="utf-8")
    assert rundata.dataset_version(note) != first


def test_dataset_version_of_a_missing_note_is_none(tmp_path):
    assert rundata.dataset_version(tmp_path / "source.md") is None


# --- Parts ---


def make_part(units, role="test", items=("a", "b", "c")):
    """Builds a Part whose items are a, b, c and whose unit keys come from `units` (None for unknown)."""
    pairs = tuple((rundata.item_key("d", name), None if unit is None else rundata.unit_key("d", unit))
                  for name, unit in zip(items, units))
    return rundata.Part(dataset="d", part="test", role=role, items=pairs,
                        unit_kind="plate" if None not in units else "cannot be identified", version="v1")


def test_part_entry_describes_the_part():
    part = make_part(["u1", "u1", "u2"])
    entry = part.entry()
    assert entry["dataset"] == "d" and entry["part"] == "test" and entry["version"] == "v1"
    assert entry["items"] == 3 and entry["units"] == 2 and entry["unit_kind"] == "plate"
    assert entry["fingerprint"] == rundata.fingerprint([key for key, _ in part.items])
    assert set(entry) == {"dataset", "part", "split", "version", "fingerprint", "items", "unit_kind", "units"}


def test_part_entry_names_its_split():
    assert make_part(["u1"]).entry()["split"] is None
    named = rundata.Part(dataset="d", part="test", role="test", items=(("k", None),),
                         unit_kind="cannot be identified", version=None, split="mnist-v1")
    assert named.entry()["split"] == "mnist-v1"


def test_units_unknown_gives_null():
    assert make_part(["u1", None, "u2"]).entry()["units"] is None
    assert make_part([None, None, None]).entry()["units"] is None


def test_overlap_counts_items_and_units():
    first = make_part(["u1", "u1", "u2"], role="training", items=("a", "b", "c"))
    second = make_part(["u1", "u3", "u4"], role="test", items=("c", "d", "e"))
    assert rundata.overlap(first, second) == {"items": 1, "units": 1}
    assert rundata.overlap(first.items, second.items) == {"items": 1, "units": 1}
    unknown = make_part([None, None, None], role="test", items=("c", "d", "e"))
    assert rundata.overlap(first, unknown) == {"items": 1, "units": None}
    assert rundata.overlap(unknown, first) == {"items": 1, "units": None}


def test_items_file_round_trip(tmp_path):
    part = make_part(["u2", "u1", None], role="validation")
    path = tmp_path / "items.jsonl"
    rundata.write_items(path, [part])
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {"role", "dataset", "item", "unit"} == set(lines[0])
    assert [line["item"] for line in lines] == sorted(key for key, _ in part.items)
    assert all(line["role"] == "validation" and line["dataset"] == "d" for line in lines)
    assert {line["unit"] for line in lines} >= {None}
    assert rundata.read_items(path) == lines
    pairs = rundata.role_items(rundata.read_items(path), "validation")
    assert sorted(pairs) == sorted(part.items, key=lambda pair: pair[0])
    assert rundata.role_items(rundata.read_items(path), "test") == ()


# --- Readings listed by hand ---


def test_a_missing_hand_readings_file_gives_an_empty_list(tmp_path):
    assert rundata.load_hand_readings(tmp_path / "earlier_test_readings.toml") == []


def test_hand_readings_are_read_with_their_date_as_text(tmp_path):
    path = tmp_path / "earlier_test_readings.toml"
    path.write_text('[[reading]]\ndate = 2026-12-07\ndataset = "virus"\npart = "test"\n'
                    'recorded_in = "experiment log"\n', encoding="utf-8")
    assert rundata.load_hand_readings(path) == [
        {"date": "2026-12-07", "dataset": "virus", "part": "test", "recorded_in": "experiment log"}]


@pytest.mark.parametrize("missing", ["date", "dataset", "part", "recorded_in"])
def test_hand_reading_without_key_is_refused(tmp_path, missing):
    entry = {"date": "2026-12-07", "dataset": "virus", "part": "test", "recorded_in": "log"}
    good = "[[reading]]\n" + "".join(f'{key} = "{value}"\n' for key, value in entry.items())
    bad = "[[reading]]\n" + "".join(f'{key} = "{value}"\n' for key, value in entry.items() if key != missing)
    path = tmp_path / "earlier_test_readings.toml"
    path.write_text(good + "\n" + bad, encoding="utf-8")
    with pytest.raises(SystemExit) as refusal:
        rundata.load_hand_readings(path)
    message = str(refusal.value)
    assert "Entry 2" in message and missing in message


# --- Predictions ---


def test_predictions_round_trip_sorted(tmp_path):
    rows = [{"item": "bb", "unit": "u", "groups": ["x"], "truth": "a", "predictions": [{"label": "a", "confidence": 0.9}]},
            {"item": "aa", "unit": None, "groups": [], "truth": "b", "predictions": []}]
    path = tmp_path / "predictions" / "test.net-1.jsonl.gz"
    rundata.write_predictions(path, rows)
    read = rundata.read_predictions(path)
    assert [row["item"] for row in read] == ["aa", "bb"]
    assert read[1] == rows[0]
    assert [row["item"] for row in rows] == ["bb", "aa"]

"""Tests for splitfolder.py and paths.split_dir: building a split, writing its folder once, and reading it back checked.

Reads: only the temporary folders the tests write split folders into.
Writes or returns: nothing outside the temporary folders.
Used by: pytest, as part of the template's test suite.
"""
import copy
import dataclasses
import datetime
import hashlib
import json

import pytest

import paths
import rundata
import splitfolder
from splitting import Item, SplitError

MADE = datetime.date(2026, 12, 12)
REPORT = "# Split report\n\nA stand-in report for the tests.\n"
CHANGED = "a changed split is a new split with a new name"


def make_items():
    """Returns seven items: three plates of two photographs, and one photograph whose plate is not known."""
    return [Item("p1/a.png", "plate-1", {"round": 3, "flat": 1}, "d-1a"),
            Item("p1/b.png", "plate-1", {"round": 2}, "d-1b"),
            Item("p2/a.png", "plate-2", {}, "d-2a"),
            Item("p2/b.png", "plate-2", {"flat": 4}, "d-2b"),
            Item("p3/a.png", "plate-3", {"round": 1}, "d-3a"),
            Item("p3/b.png", "plate-3", {"round": 1}, None),
            Item("loose.png", None, {"wrinkled colony": 2}, "d-loose")]


def make_assignment():
    """Returns a whole-unit assignment of make_items: plate 1 and the loose item train, plate 2 validates, plate 3 tests."""
    return {"p1/a.png": "training", "p1/b.png": "training", "loose.png": "training",
            "p2/a.png": "validation", "p2/b.png": "validation", "p3/a.png": "test", "p3/b.png": "test"}


def make_split(name="plates-v1", shown=frozenset({"p1/a.png", "p3/b.png"})):
    """Returns the Split that build_split makes of make_items and make_assignment, with two shown items."""
    return splitfolder.build_split("colonies", name, make_items(), make_assignment(), way="supplied", seed=None,
                                   target=40, made=MADE, shown=shown)


# --- Building a split ---


def test_build_split_puts_every_item_in_its_part_sorted_by_id():
    split = make_split()
    assert (split.dataset, split.name, split.way, split.seed, split.target, split.made, split.items) == (
        "colonies", "plates-v1", "supplied", None, 40, MADE, 7)
    assert [row.id for row in split.parts["training"]] == ["loose.png", "p1/a.png", "p1/b.png"]
    assert [row.id for row in split.parts["validation"]] == ["p2/a.png", "p2/b.png"]
    assert split.parts["test"] == (splitfolder.SplitRow("p3/a.png", "plate-3", {"round": 1}, False, "d-3a"),
                                   splitfolder.SplitRow("p3/b.png", "plate-3", {"round": 1}, True, None))
    assert split.parts["training"][0].unit is None
    assert [row.shown for row in split.parts["training"]] == [False, True, False]


def test_the_order_of_the_item_list_does_not_change_the_split():
    reordered = splitfolder.build_split("colonies", "plates-v1", list(reversed(make_items())), make_assignment(),
                                        way="supplied", seed=None, target=40, made=MADE,
                                        shown=frozenset({"p1/a.png", "p3/b.png"}))
    assert reordered == make_split()


def test_build_split_refuses_an_item_without_a_part_or_outside_the_list_with_counts_only():
    without_two = {item_id: part for item_id, part in make_assignment().items() if not item_id.startswith("p2/")}
    with pytest.raises(SplitError) as refusal:
        splitfolder.build_split("colonies", "v1", make_items(), without_two, way="draw", seed=0, target=40, made=MADE)
    assert "2 items of the list have no part" in str(refusal.value) and "p2" not in str(refusal.value)
    with pytest.raises(SplitError) as refusal:
        splitfolder.build_split("colonies", "v1", make_items(), make_assignment() | {"stray.png": "test"},
                                way="draw", seed=0, target=40, made=MADE)
    assert "1 item in the assignment is not in the item list" in str(refusal.value)
    assert "stray" not in str(refusal.value)


def test_build_split_refuses_a_unit_in_two_parts_with_its_key():
    with pytest.raises(SplitError) as refusal:
        splitfolder.build_split("colonies", "v1", make_items(), make_assignment() | {"p1/b.png": "test"},
                                way="supplied", seed=None, target=40, made=MADE)
    message = str(refusal.value)
    assert "1 unit has" in message and rundata.unit_key("colonies", "plate-1") in message
    assert "plate-1" not in message and "p1/" not in message


@pytest.mark.parametrize("changes", [{"way": "guess"}, {"target": 0}, {"target": 2.5}, {"seed": "zero"},
                                     {"made": "2026-12-12"}, {"shown": frozenset({"elsewhere.png"})}])
def test_build_split_refuses_details_it_could_not_write(changes):
    details = {"way": "draw", "seed": 0, "target": 40, "made": MADE} | changes
    with pytest.raises(SplitError):
        splitfolder.build_split("colonies", "v1", make_items(), make_assignment(), **details)


@pytest.mark.parametrize("name", ["../elsewhere", "a/b", ".hidden", "", "with space", "C:name"])
def test_a_split_name_must_be_one_plain_folder_name(name, tmp_path):
    with pytest.raises(SplitError, match="plain folder name"):
        make_split(name=name)
    with pytest.raises(SplitError, match="plain folder name"):
        splitfolder.write_split(tmp_path, dataclasses.replace(make_split(), name=name), REPORT)
    assert list(tmp_path.iterdir()) == []


def test_build_split_changes_none_of_its_arguments():
    items, assignment = make_items(), make_assignment()
    before_items, before_assignment = copy.deepcopy(items), dict(assignment)
    split = splitfolder.build_split("colonies", "v1", items, assignment, way="draw", seed=0, target=40, made=MADE)
    assert items == before_items and assignment == before_assignment
    assert split.parts["training"][1].classes is not items[0].classes


# --- Writing the folder ---


def test_the_folder_holds_three_part_files_split_json_and_the_report(tmp_path):
    split = make_split()
    folder = splitfolder.write_split(tmp_path / "splits", split, REPORT)
    assert folder == tmp_path / "splits" / "plates-v1"
    assert sorted(path.name for path in folder.iterdir()) == ["report.md", "split.json", "test.tsv", "training.tsv",
                                                              "validation.tsv"]
    assert (folder / "report.md").read_bytes() == REPORT.encode("utf-8")
    details = json.loads((folder / "split.json").read_text(encoding="utf-8"))
    assert {key: details[key] for key in ("dataset", "name", "way", "seed", "target", "made", "items")} == {
        "dataset": "colonies", "name": "plates-v1", "way": "supplied", "seed": None, "target": 40,
        "made": "2026-12-12", "items": 7}
    for part, count in (("training", 3), ("validation", 2), ("test", 2)):
        data = (folder / f"{part}.tsv").read_bytes()
        assert details["parts"][part] == {"file": f"{part}.tsv", "sha256": hashlib.sha256(data).hexdigest(),
                                          "items": count}
        assert b"\r" not in data and data.endswith(b"\n")


def test_a_part_file_has_one_line_per_item_after_its_header(tmp_path):
    folder = splitfolder.write_split(tmp_path, make_split(), REPORT)
    assert (folder / "training.tsv").read_bytes().decode("utf-8") == (
        "item\tunit\tclasses\tshown\tdigest\n"
        "loose.png\t\twrinkled colony=2\tno\td-loose\n"
        "p1/a.png\tplate-1\tflat=1;round=3\tyes\td-1a\n"
        "p1/b.png\tplate-1\tround=2\tno\td-1b\n")
    assert (folder / "validation.tsv").read_bytes().decode("utf-8").splitlines()[1] == "p2/a.png\tplate-2\t\tno\td-2a"
    assert (folder / "test.tsv").read_bytes().decode("utf-8").splitlines()[2] == "p3/b.png\tplate-3\tround=1\tyes\t"


def test_existing_split_folder_is_refused(tmp_path):
    folder = splitfolder.write_split(tmp_path, make_split(), REPORT)
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    with pytest.raises(SplitError) as refusal:
        splitfolder.write_split(tmp_path, make_split(shown=frozenset()), "Another report.\n")
    assert "already exists" in str(refusal.value) and CHANGED in str(refusal.value)
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["plates-v1"]


def test_crash_leaves_no_folder_under_the_name(tmp_path, monkeypatch):
    real_write, calls = splitfolder._write_bytes, []

    def failing_write(path, data):
        """Writes the first file and fails at the second, as a full disk or a stopped process would."""
        calls.append(path.name)
        if len(calls) == 2:
            raise OSError("the disk is full")
        real_write(path, data)

    monkeypatch.setattr(splitfolder, "_write_bytes", failing_write)
    with pytest.raises(OSError):
        splitfolder.write_split(tmp_path, make_split(), REPORT)
    assert calls == ["training.tsv", "validation.tsv"]
    assert not (tmp_path / "plates-v1").exists()
    monkeypatch.setattr(splitfolder, "_write_bytes", real_write)
    folder = splitfolder.write_split(tmp_path, make_split(), REPORT)
    assert splitfolder.read_split(folder) == make_split()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["plates-v1"]


def test_a_leftover_half_written_folder_is_replaced(tmp_path):
    leftover = tmp_path / ".plates-v1.partial"
    leftover.mkdir()
    (leftover / "training.tsv").write_text("half a file", encoding="utf-8")
    (leftover / "stray.txt").write_text("from the crashed attempt", encoding="utf-8")
    folder = splitfolder.write_split(tmp_path, make_split(), REPORT)
    assert not leftover.exists() and not (folder / "stray.txt").exists()
    assert splitfolder.read_split(folder) == make_split()


# --- Reading the folder ---


def test_write_then_read_gives_the_same_split(tmp_path):
    split = make_split()
    folder = splitfolder.write_split(tmp_path, split, REPORT)
    assert splitfolder.read_split(folder) == split
    assert splitfolder.read_part(folder, "test") == split.parts["test"]
    # A tool that turns the line ends into CRLF changes no item, so the split still reads the same.
    for part in ("training", "validation", "test"):
        path = folder / f"{part}.tsv"
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert splitfolder.read_split(folder) == split


def test_part_file_changed_by_hand_is_refused(tmp_path):
    folder = splitfolder.write_split(tmp_path, make_split(), REPORT)
    path = folder / "test.tsv"
    path.write_bytes(path.read_bytes().replace(b"p3/b.png\tplate-3\tround=1\tyes", b"p3/b.png\tplate-3\tround=1\tno"))
    with pytest.raises(SplitError) as refusal:
        splitfolder.read_part(folder, "test")
    assert CHANGED in str(refusal.value) and "test.tsv" in str(refusal.value)
    assert "p3" not in str(refusal.value)
    with pytest.raises(SplitError, match=CHANGED):
        splitfolder.read_split(folder)
    assert splitfolder.read_part(folder, "training") == make_split().parts["training"]


def test_a_line_added_or_removed_by_hand_is_refused(tmp_path):
    folder = splitfolder.write_split(tmp_path, make_split(), REPORT)
    path = folder / "training.tsv"
    lines = path.read_bytes().split(b"\n")
    path.write_bytes(b"\n".join(lines[:2] + lines[3:]))
    with pytest.raises(SplitError, match=CHANGED):
        splitfolder.read_part(folder, "training")
    path.write_bytes(b"\n".join(lines) + b"extra.png\t\t\tno\t\n")
    with pytest.raises(SplitError, match=CHANGED):
        splitfolder.read_part(folder, "training")


def test_read_part_opens_only_its_own_file(tmp_path):
    split = make_split()
    folder = splitfolder.write_split(tmp_path, split, REPORT)
    (folder / "test.tsv").unlink()
    (folder / "validation.tsv").write_bytes(b"not a part file")
    assert splitfolder.read_part(folder, "training") == split.parts["training"]
    with pytest.raises(SplitError, match="test.tsv is missing"):
        splitfolder.read_part(folder, "test")


def test_read_part_refuses_a_name_that_is_not_a_part(tmp_path):
    folder = splitfolder.write_split(tmp_path, make_split(), REPORT)
    with pytest.raises(SplitError, match="not a part"):
        splitfolder.read_part(folder, "holdout")


def test_a_folder_without_a_readable_split_json_is_not_a_split_folder(tmp_path):
    assert splitfolder.is_split_folder(tmp_path) is False
    with pytest.raises(SplitError, match="not a split folder"):
        splitfolder.read_split(tmp_path)
    folder = splitfolder.write_split(tmp_path, make_split(), REPORT)
    assert splitfolder.is_split_folder(folder) is True
    (folder / "split.json").write_text('{"dataset": "colonies"}', encoding="utf-8")
    with pytest.raises(SplitError, match="split.json"):
        splitfolder.read_part(folder, "training")
    (folder / "split.json").write_text("not json", encoding="utf-8")
    with pytest.raises(SplitError, match="split.json"):
        splitfolder.read_split(folder)


# --- Where a split folder lives ---


def test_split_dir_is_below_the_datasets_splits_folder(tmp_path):
    assert paths.split_dir(tmp_path, "MNIST", "published-test") == tmp_path / "data" / "MNIST" / "splits" / "published-test"


@pytest.mark.parametrize("dataset, name", [("MNIST", "../raw"), ("MNIST", "a/b"), ("MNIST", ""), ("../x", "v1")])
def test_split_dir_refuses_a_name_that_is_not_a_plain_folder_name(tmp_path, dataset, name):
    with pytest.raises(ValueError):
        paths.split_dir(tmp_path, dataset, name)

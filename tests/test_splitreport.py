"""Tests for splitreport.py: the numbers of a split's report and the markdown that report.md holds.

Reads: nothing from disk, except the one test that writes a large split into a temporary folder and reads it back.
Writes or returns: nothing outside the temporary folder.
Used by: pytest, as part of the template's test suite.
"""
import datetime
import hashlib
import json
import time

import splitfolder
import splitreport
import splitting
from splitting import Item

MADE = datetime.date(2026, 12, 12)


def build(items, assignment, shown=frozenset(), target=40):
    """Returns the Split of the given items and assignment for the dataset "colonies", as build_split makes it."""
    return splitfolder.build_split("colonies", "plates-v1", items, assignment, way="supplied", seed=None,
                                   target=target, made=MADE, shown=shown)


def plates():
    """Returns nine photographs of five plates with the classes "round" and "flat", and their whole-unit assignment.

    Plates A and B train, plate C validates, plates D and E test. "flat" is on one training and one test photograph.
    """
    items = [Item("A/1", "A", {"round": 2, "flat": 1}), Item("A/2", "A", {"round": 2}), Item("B/1", "B", {"round": 1}),
             Item("C/1", "C", {"round": 1}), Item("C/2", "C", {"round": 1}),
             Item("D/1", "D", {"round": 1}), Item("D/2", "D", {"round": 1, "flat": 5}), Item("D/3", "D", {"round": 1}),
             Item("E/1", "E", {"round": 4})]
    part_of_plate = {"A": "training", "B": "training", "C": "validation", "D": "test", "E": "test"}
    return items, {item.id: part_of_plate[item.unit] for item in items}


def test_units(counts):
    """Returns items and an assignment with `counts[name]` test plates of one photograph for each class name."""
    items = [Item(f"{name}-{number}", f"plate-{name}-{number}", {name: 1})
             for name, count in counts.items() for number in range(count)]
    items.append(Item("train-1", "plate-train", {name: 1 for name in counts}))
    return items, {item.id: "training" if item.id == "train-1" else "test" for item in items}


test_units.__test__ = False   # a helper whose name starts with "test"; pytest must not collect it


def test_counts_independent_images_and_instances_per_class_and_part():
    numbers = splitreport.numbers(build(*plates()))
    assert numbers["units_known"] is True
    assert numbers["classes"]["round"] == {
        "training": {"independent": 2, "images": 3, "instances": 5},
        "validation": {"independent": 1, "images": 2, "instances": 2},
        "test": {"independent": 2, "images": 4, "instances": 7}}
    assert numbers["classes"]["flat"] == {
        "training": {"independent": 1, "images": 1, "instances": 1},
        "validation": {"independent": 0, "images": 0, "instances": 0},
        "test": {"independent": 1, "images": 1, "instances": 5}}
    assert numbers["parts"] == {"training": {"items": 3, "units": 2}, "validation": {"items": 2, "units": 1},
                                "test": {"items": 4, "units": 2}}
    assert (numbers["dataset"], numbers["name"], numbers["way"], numbers["seed"], numbers["made"],
            numbers["target"]) == ("colonies", "plates-v1", "supplied", None, "2026-12-12", 40)
    text = splitreport.render(numbers)
    assert "| round | 2 | 5 | 1 | 2 | 2 | 7 |" in text
    assert "| flat | 1 | 1 | 0 | 0 | 1 | 5 |" in text
    assert "training: independent images" in text and "test: instances" in text
    assert "units unknown" not in text


def test_an_item_without_a_unit_counts_as_its_own_unit_beside_plates():
    items = [Item("A/1", "A", {"round": 1}), Item("A/2", "A", {"round": 1}), Item("loose-1", None, {"round": 1}),
             Item("loose-2", None, {"round": 1}), Item("B/1", "B", {"round": 1})]
    numbers = splitreport.numbers(build(items, {"A/1": "test", "A/2": "test", "loose-1": "test",
                                                "loose-2": "test", "B/1": "training"}))
    assert numbers["units_known"] is True
    assert numbers["classes"]["round"]["test"] == {"independent": 3, "images": 4, "instances": 4}
    assert numbers["parts"]["test"] == {"items": 4, "units": 3}


def test_classes_below_target_are_named():
    numbers = splitreport.numbers(build(*plates()), target=2)
    assert numbers["below_target"] == ["flat"]
    text = splitreport.render(numbers)
    assert "1 of 2 classes has fewer than 2 independent images in the test part: flat (1)." in text
    numbers = splitreport.numbers(build(*plates()))
    assert numbers["below_target"] == ["flat", "round"]
    assert "2 of 2 classes have fewer than 40 independent images in the test part: flat (1), round (2)." in (
        splitreport.render(numbers))


def test_a_class_that_only_training_holds_is_below_the_target():
    items = [Item("A/1", "A", {"rare": 1, "round": 1}), Item("B/1", "B", {"round": 1})]
    numbers = splitreport.numbers(build(items, {"A/1": "training", "B/1": "test"}), target=1)
    assert numbers["below_target"] == ["rare"]


def test_target_changes_the_count():
    split = build(*test_units({"common": 12, "rare": 3}))
    assert splitreport.DEFAULT_TARGET == 40
    default = splitreport.numbers(split)
    assert (default["target"], default["below_target"], default["supported_classes"]) == (40, ["common", "rare"], 0)
    lower = splitreport.numbers(split, target=10)
    assert (lower["target"], lower["below_target"], lower["supported_classes"]) == (10, ["rare"], 1)
    assert "fewer than 10 independent images" in splitreport.render(lower)
    assert "Every class has at least 3 independent images" in splitreport.render(splitreport.numbers(split, target=3))


def test_supported_classes_is_test_units_over_target():
    numbers = splitreport.numbers(build(*test_units({"a": 25, "b": 35})), target=40)
    assert numbers["parts"]["test"]["units"] == 60
    assert numbers["supported_classes"] == 1
    assert "holds 60 units" in splitreport.render(numbers)
    assert "it can support 1 class (60 divided by 40, rounded down)" in splitreport.render(numbers)


def test_units_unknown_label():
    items = [Item(f"train/{n}", None, {str(n % 2): 1}) for n in range(6)] + [
        Item(f"test/{n}", None, {str(n % 2): 1}) for n in range(5)]
    assignment = {item.id: item.id.split("/")[0].replace("train", "training") for item in items}
    numbers = splitreport.numbers(build(items, assignment), target=2)
    assert numbers["units_known"] is False
    assert numbers["classes"]["0"]["test"] == {"independent": None, "images": 3, "instances": 3}
    assert numbers["parts"]["test"] == {"items": 5, "units": None}
    assert numbers["below_target"] == [] and numbers["supported_classes"] == 2
    assert splitreport.numbers(build(items, assignment), target=3)["below_target"] == ["1"]
    text = splitreport.render(numbers)
    assert text.index("cannot be identified") < text.index("## ")
    assert "training: images (units unknown)" in text and "test: images (units unknown)" in text
    assert "independent images |" not in text
    assert "holds 5 images (units unknown)" in text


def test_report_names_the_three_choices():
    assert len(splitreport.CHOICES) == 3
    for numbers in (splitreport.numbers(build(*plates())), splitreport.numbers(build(*plates()), target=1)):
        text = splitreport.render(numbers)
        for choice in splitreport.CHOICES:
            assert choice in text
        for words in ("a weaker claim", "merged classes", "more data"):
            assert words in text.lower()


def test_shown_validation_and_test_counted_apart():
    items, assignment = plates()
    numbers = splitreport.numbers(build(items, assignment, shown=frozenset({"A/1", "C/1", "C/2", "D/3"})))
    assert numbers["shown"] == {"training": 1, "validation": 2, "test": 1}
    section = splitreport.render(numbers).split("## Items already shown")[1].split("## ")[0]
    assert "| training | 1 |" in section and "| validation | 2 |" in section and "| test | 1 |" in section
    assert "only shown test items limit what a test can claim" in section


def test_repeats_not_searched_without_digests():
    numbers = splitreport.numbers(build(*plates()))
    assert numbers["repeats"] == "repeats not searched"
    assert numbers["repeat_items"] == {}
    assert "repeats not searched" in splitreport.render(numbers)


def test_repeats_are_counted_for_each_pair_of_parts_and_listed_by_item_id():
    items = [Item("a", None, {"round": 1}, "same"), Item("b", None, {"round": 1}, "same"),
             Item("c", None, {"round": 1}, "other"), Item("d", None, {"round": 1}, "third")]
    numbers = splitreport.numbers(build(items, {"a": "training", "b": "test", "c": "validation", "d": "test"}))
    assert numbers["repeats"] == {"test-training": 1, "test-validation": 0, "training-validation": 0}
    assert numbers["repeat_items"] == {"test-training": [["b", "a"]], "test-validation": [], "training-validation": []}
    text = splitreport.render(numbers)
    assert "test and training: 1 repeat" in text and "`b` (test) and `a` (training)" in text
    assert "test and validation: 0 repeats" in text
    assert "repeats not searched" not in text


def test_the_numbers_are_plain_json_and_leave_the_split_unchanged():
    split = build(*plates())
    numbers = splitreport.numbers(split)
    assert json.loads(json.dumps(numbers)) == numbers
    assert split == build(*plates())
    assert splitreport.render(numbers) == splitreport.render(json.loads(json.dumps(numbers)))
    assert splitreport.render(numbers).endswith("\n") and "\r" not in splitreport.render(numbers)


def test_the_report_names_the_split_and_how_it_was_made():
    text = splitreport.render(splitreport.numbers(build(*plates())))
    assert text.startswith("# Split report: colonies, split plates-v1\n")
    assert "2026-12-12" in text and "a list supplied with the dataset" in text
    drawn = splitfolder.build_split("colonies", "drawn", *plates(), way="draw", seed=7, target=40, made=MADE)
    assert "seed 7" in splitreport.render(splitreport.numbers(drawn))


def test_a_split_of_70000_items_without_units_is_made_and_reported_in_seconds(tmp_path):
    started = time.perf_counter()
    items = [Item(f"train/{n}", None, {str(n % 10): 1}, hashlib.sha256(b"train %d" % n).hexdigest())
             for n in range(60000)]
    items += [Item(f"test/{n}", None, {str(n % 10): 1}, hashlib.sha256(b"test %d" % n).hexdigest())
              for n in range(10000)]
    fixed = {item.id: "test" for item in items[60000:]}
    assignment = splitting.around_fixed(items, fixed, dataset="MNIST", seed=0,
                                        counts={"training": 55000, "validation": 5000})
    split = splitfolder.build_split("MNIST", "published-test", items, assignment, way="fixed", seed=0, target=40,
                                    made=MADE)
    numbers = splitreport.numbers(split)
    folder = splitfolder.write_split(tmp_path, split, splitreport.render(numbers))
    assert len(splitfolder.read_part(folder, "training")) == 55000
    assert splitreport.numbers(splitfolder.read_split(folder)) == numbers
    assert time.perf_counter() - started < 10
    assert numbers["parts"] == {"training": {"items": 55000, "units": None}, "validation": {"items": 5000, "units": None},
                                "test": {"items": 10000, "units": None}}
    assert numbers["units_known"] is False and numbers["supported_classes"] == 250
    assert numbers["classes"]["3"]["test"] == {"independent": None, "images": 1000, "instances": 1000}
    assert numbers["repeats"] == {"test-training": 0, "test-validation": 0, "training-validation": 0}

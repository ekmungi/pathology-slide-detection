"""Tests for splitting.py: the item list, the three ways of making a split, whole units, shown items and exact repeats.

Reads: nothing from disk; every test builds its own small list of synthetic items.
Writes or returns: nothing.
Used by: pytest, as part of the template's test suite.
"""
import copy
import random

import pytest

import rundata
import splitting
from splitting import Item, SplitError

UNIT_COUNTS = {"training": 20, "validation": 5, "test": 5}   # 30 units, as make_items builds them


def make_items(units=30, seed=1, digests=False):
    """Returns synthetic items in `units` units of 1 to 4 items each, with unit ids "plate-00", "plate-01", ...

    Item ids are "<unit>/img-<n>", each item has one or two classes, and `digests` gives every item its own digest.
    """
    chooser = random.Random(seed)
    items = []
    for number in range(units):
        unit = f"plate-{number:02d}"
        for index in range(chooser.randint(1, 4)):
            item_id = f"{unit}/img-{index}"
            classes = {"round": chooser.randint(1, 5)} | ({"flat": 1} if chooser.random() < 0.5 else {})
            items.append(Item(item_id, unit, classes, f"digest-{item_id}" if digests else None))
    return items


def units_by_part(items, assignment):
    """Returns {part: set of unit ids} for an assignment, so a test can count the units of each part."""
    found = {part: set() for part in splitting.PARTS}
    for item in items:
        found[assignment[item.id]].add(item.unit)
    return found


# --- The item list is checked before anything else ---


@pytest.mark.parametrize("bad_id", ["a\tb", "a\nb", "a\rb", "a;b", "a=b", ""])
def test_bad_ids_refused_before_anything(bad_id):
    items = [Item("good", None, {"round": 1}), Item(bad_id, None, {"round": 1})]
    with pytest.raises(SplitError) as refusal:
        splitting.draw(items, seed=0, counts={"training": 2})
    assert "1 item id" in str(refusal.value)
    assert "good" not in str(refusal.value)


def test_bad_ids_refused_before_anything_for_a_repeated_id():
    items = [Item("same", None, {"round": 1}), Item("same", None, {"round": 1}), Item("other", None, {})]
    with pytest.raises(SplitError) as refusal:
        splitting.check_items(items)
    assert "1 item id is used by more than one item" in str(refusal.value)
    assert "same" not in str(refusal.value)


@pytest.mark.parametrize("bad_name", ["a\tb", "a\nb", "a;b", "a=b", ""])
def test_bad_class_names_refused_with_a_count(bad_name):
    items = [Item("one", None, {bad_name: 1}), Item("two", None, {"round": 1})]
    with pytest.raises(SplitError) as refusal:
        splitting.check_items(items)
    assert "1 item has a class name" in str(refusal.value)


def test_an_empty_item_list_is_refused():
    with pytest.raises(SplitError, match="empty"):
        splitting.check_items([])


@pytest.mark.parametrize("item", [Item("one", "plate\t1", {"round": 1}), Item("one", "", {"round": 1}),
                                  Item("one", None, {"round": 1}, "ab\ncd"), Item("one", None, {"round": 0}),
                                  Item("one", None, {"round": 1.5}), Item("one", None, {"round": True})])
def test_units_digests_and_counts_that_would_break_a_part_file_are_refused(item):
    with pytest.raises(SplitError, match="1 item"):
        splitting.check_items([item])


def test_a_good_list_passes_the_check():
    assert splitting.check_items(make_items(digests=True)) is None
    assert splitting.check_items([Item("background", None, {})]) is None


# --- A draw of whole units ---


def test_draw_keeps_each_unit_in_one_part():
    items = make_items()
    assignment = splitting.draw(items, seed=3, shares={"training": 0.7, "validation": 0.15, "test": 0.15})
    assert set(assignment) == {item.id for item in items}
    assert set(assignment.values()) == set(splitting.PARTS)
    assert splitting.broken_units(items, assignment) == []


def test_same_seed_same_split():
    items = make_items()
    first = splitting.draw(items, seed=7, counts=UNIT_COUNTS)
    second = splitting.draw(list(reversed(items)), seed=7, counts=UNIT_COUNTS)
    assert first == second


def test_other_seed_other_split():
    items = make_items()
    assert splitting.draw(items, seed=7, counts=UNIT_COUNTS) != splitting.draw(items, seed=8, counts=UNIT_COUNTS)


def test_counts_are_numbers_of_units():
    items = make_items()
    units = units_by_part(items, splitting.draw(items, seed=0, counts=UNIT_COUNTS))
    assert {part: len(found) for part, found in units.items()} == UNIT_COUNTS


def test_shares_give_whole_units_in_proportion():
    items = make_items()
    units = units_by_part(items, splitting.draw(items, seed=0, shares={"training": 0.8, "validation": 0.1, "test": 0.1}))
    assert {part: len(found) for part, found in units.items()} == {"training": 24, "validation": 3, "test": 3}


def test_shares_that_do_not_divide_evenly_still_place_every_unit():
    items = [Item(f"img-{n}", None, {"round": 1}) for n in range(10)]
    assignment = splitting.draw(items, seed=0, shares={"training": 1 / 3, "validation": 1 / 3, "test": 1 / 3})
    sizes = sorted(list(assignment.values()).count(part) for part in splitting.PARTS)
    assert sizes == [3, 3, 4]


def test_an_item_without_a_unit_is_its_own_unit_beside_items_with_units():
    items = [Item("a/1", "a", {}), Item("a/2", "a", {}), Item("loose-1", None, {}), Item("loose-2", None, {})]
    assignment = splitting.draw(items, seed=0, counts={"training": 1, "validation": 1, "test": 1})
    assert assignment["a/1"] == assignment["a/2"]
    assert len({assignment["a/1"], assignment["loose-1"], assignment["loose-2"]}) == 3


def test_a_unit_id_equal_to_an_item_id_stays_a_separate_unit():
    items = [Item("x", None, {}), Item("y", "x", {})]
    assignment = splitting.draw(items, seed=0, counts={"training": 1, "test": 1})
    assert assignment["x"] != assignment["y"]


@pytest.mark.parametrize("arguments", [{}, {"shares": {"training": 1.0}, "counts": {"training": 30}},
                                       {"shares": {"training": 0.5, "test": 0.4}},
                                       {"shares": {"training": 1.5, "test": -0.5}},
                                       {"counts": {"training": 20, "test": 5}},
                                       {"counts": {"training": 31, "test": -1}},
                                       {"counts": {"training": 29, "holdout": 1}},
                                       {"shares": {"training": 0.5, "holdout": 0.5}}])
def test_a_draw_needs_shares_that_sum_to_one_or_counts_that_sum_to_the_units(arguments):
    with pytest.raises(SplitError):
        splitting.draw(make_items(), seed=0, **arguments)


def test_shown_items_go_to_training_with_their_unit():
    items = make_items()
    shown = frozenset({"plate-03/img-0", "plate-17/img-0", "plate-29/img-0"})
    for seed in range(20):
        assignment = splitting.draw(items, seed=seed, counts=UNIT_COUNTS, shown=shown)
        in_training = {item.id for item in items if item.unit in ("plate-03", "plate-17", "plate-29")}
        assert {assignment[item_id] for item_id in in_training} == {"training"}
        units = units_by_part(items, assignment)
        assert {part: len(found) for part, found in units.items()} == UNIT_COUNTS


def test_more_shown_units_than_training_has_room_for_is_refused_with_counts():
    items = make_items()
    shown = frozenset(f"plate-{n:02d}/img-0" for n in range(6))
    with pytest.raises(SplitError) as refusal:
        splitting.draw(items, seed=0, counts={"training": 5, "validation": 5, "test": 20}, shown=shown)
    assert "6 units" in str(refusal.value) and "5" in str(refusal.value)
    assert "plate" not in str(refusal.value)


def test_a_shown_id_that_is_not_in_the_list_is_refused_with_a_count():
    with pytest.raises(SplitError) as refusal:
        splitting.draw(make_items(), seed=0, counts=UNIT_COUNTS, shown=frozenset({"elsewhere/img-9"}))
    assert "1 shown item" in str(refusal.value)
    assert "elsewhere" not in str(refusal.value)


def test_a_draw_changes_none_of_its_arguments():
    items = make_items()
    before, counts = copy.deepcopy(items), dict(UNIT_COUNTS)
    splitting.draw(items, seed=0, counts=counts)
    assert items == before and counts == UNIT_COUNTS


# --- A supplied split ---


def supplied_list(items):
    """Returns a whole-unit assignment as a dataset might ship it: units take turns through the three parts."""
    units = sorted({item.unit for item in items})
    part_of_unit = {unit: splitting.PARTS[number % 3] for number, unit in enumerate(units)}
    return {item.id: part_of_unit[item.unit] for item in items}


def test_supplied_keeps_each_unit_in_one_part():
    items = make_items()
    given = supplied_list(items)
    assignment = splitting.supplied(items, given, dataset="colonies")
    assert assignment == given
    assert splitting.broken_units(items, assignment) == []


def test_supplied_split_that_breaks_a_unit_fails_with_count_and_keys():
    items = [Item("p1/a", "plate-one", {}), Item("p1/b", "plate-one", {}), Item("p2/a", "plate-two", {}),
             Item("p2/b", "plate-two", {}), Item("p3/a", "plate-three", {}), Item("p3/b", "plate-three", {})]
    given = {"p1/a": "training", "p1/b": "test", "p2/a": "validation", "p2/b": "test",
             "p3/a": "training", "p3/b": "training"}
    with pytest.raises(SplitError) as refusal:
        splitting.supplied(items, given, dataset="colonies")
    message = str(refusal.value)
    assert "2 units" in message
    for unit in ("plate-one", "plate-two"):
        key = rundata.unit_key("colonies", unit)
        assert len(key) == 16 and key in message
        assert unit not in message
    assert rundata.unit_key("colonies", "plate-three") not in message
    assert "draw a new split" in message and "supply a corrected list" in message
    assert "p1/" not in message and "p2/" not in message


def test_broken_units_are_listed_sorted_and_skip_items_without_a_unit():
    items = [Item("b/1", "b", {}), Item("b/2", "b", {}), Item("a/1", "a", {}), Item("a/2", "a", {}),
             Item("loose", None, {}), Item("c/1", "c", {})]
    assignment = {"b/1": "training", "b/2": "test", "a/1": "test", "a/2": "validation", "loose": "test"}
    assert splitting.broken_units(items, assignment) == ["a", "b"]


def test_a_supplied_list_must_name_every_item_once_with_a_known_part():
    items = make_items(units=3)
    given = supplied_list(items)
    without_one = {item_id: part for item_id, part in given.items() if item_id != items[0].id}
    with pytest.raises(SplitError, match="1 item of the list has no part"):
        splitting.supplied(items, without_one, dataset="colonies")
    with pytest.raises(SplitError, match="2 items in the assignment are not in the item list"):
        splitting.supplied(items, given | {"extra-1": "test", "extra-2": "test"}, dataset="colonies")
    with pytest.raises(SplitError, match="1 item has a part that is not one of"):
        splitting.supplied(items, given | {items[0].id: "holdout"}, dataset="colonies")


def test_unit_keys_are_the_keys_a_run_writes():
    assert splitting.unit_keys("colonies", ["plate-one", "plate-two"]) == [
        rundata.unit_key("colonies", "plate-one"), rundata.unit_key("colonies", "plate-two")]
    assert splitting.unit_keys("colonies", []) == []


# --- A draw around a fixed part ---


def test_around_fixed_keeps_each_unit_in_one_part():
    items = make_items()
    fixed = {item.id: "test" for item in items if item.unit in ("plate-00", "plate-01", "plate-02")}
    assignment = splitting.around_fixed(items, fixed, dataset="colonies", seed=5,
                                        shares={"training": 0.8, "validation": 0.2})
    assert set(assignment) == {item.id for item in items}
    assert splitting.broken_units(items, assignment) == []
    units = units_by_part(items, assignment)
    assert units["test"] == {"plate-00", "plate-01", "plate-02"}
    assert (len(units["training"]), len(units["validation"])) == (22, 5)


def test_around_fixed_same_seed_same_split_and_other_seed_other_split():
    items = make_items()
    fixed = {item.id: "test" for item in items if item.unit < "plate-05"}
    counts = {"training": 20, "validation": 5}
    first = splitting.around_fixed(items, fixed, dataset="colonies", seed=1, counts=counts)
    assert first == splitting.around_fixed(items, fixed, dataset="colonies", seed=1, counts=counts)
    assert first != splitting.around_fixed(items, fixed, dataset="colonies", seed=2, counts=counts)


def test_a_unit_with_one_fixed_item_goes_to_that_part_whole():
    items = [Item("a/1", "a", {}), Item("a/2", "a", {}), Item("a/3", "a", {}), Item("b/1", "b", {}),
             Item("c/1", "c", {})]
    assignment = splitting.around_fixed(items, {"a/2": "test"}, dataset="colonies", seed=0,
                                        counts={"training": 1, "validation": 1})
    assert [assignment[item_id] for item_id in ("a/1", "a/2", "a/3")] == ["test", "test", "test"]
    assert {assignment["b/1"], assignment["c/1"]} == {"training", "validation"}


def test_a_unit_whose_fixed_items_sit_in_two_parts_is_refused_with_its_key():
    items = [Item("a/1", "plate-one", {}), Item("a/2", "plate-one", {}), Item("b/1", "plate-two", {})]
    with pytest.raises(SplitError) as refusal:
        splitting.around_fixed(items, {"a/1": "test", "a/2": "validation"}, dataset="colonies", seed=0,
                               counts={"training": 1})
    message = str(refusal.value)
    assert "1 unit has" in message and rundata.unit_key("colonies", "plate-one") in message
    assert "plate-one" not in message and "a/1" not in message


def test_a_draw_around_a_fixed_part_cannot_add_units_to_it():
    items = make_items()
    fixed = {item.id: "test" for item in items if item.unit == "plate-00"}
    with pytest.raises(SplitError, match="fixed"):
        splitting.around_fixed(items, fixed, dataset="colonies", seed=0,
                               counts={"training": 20, "validation": 5, "test": 4})


def test_fixed_entries_must_name_items_of_the_list_and_known_parts():
    items = make_items(units=4)
    with pytest.raises(SplitError, match="1 fixed item is not in the item list"):
        splitting.around_fixed(items, {"elsewhere": "test"}, dataset="colonies", seed=0, counts={"training": 4})
    with pytest.raises(SplitError, match="1 fixed item has a part that is not one of"):
        splitting.around_fixed(items, {items[0].id: "holdout"}, dataset="colonies", seed=0, counts={"training": 3})


def test_shown_item_in_a_fixed_part_is_not_moved():
    items = make_items()
    fixed = {item.id: "test" for item in items if item.unit in ("plate-00", "plate-01")}
    shown = frozenset({"plate-00/img-0", "plate-10/img-0"})
    assignment = splitting.around_fixed(items, fixed, dataset="colonies", seed=4,
                                        counts={"training": 23, "validation": 5}, shown=shown)
    assert assignment["plate-00/img-0"] == "test"
    assert assignment["plate-10/img-0"] == "training"
    assert splitting.broken_units(items, assignment) == []


def test_around_fixed_changes_none_of_its_arguments():
    items = make_items()
    fixed = {item.id: "test" for item in items if item.unit == "plate-00"}
    before_items, before_fixed = copy.deepcopy(items), dict(fixed)
    splitting.around_fixed(items, fixed, dataset="colonies", seed=0, shares={"training": 0.5, "validation": 0.5})
    assert items == before_items and fixed == before_fixed


# --- Exact repeats ---


def test_repeats_found_across_parts_and_not_moved():
    items = [Item("a", None, {}, "same-1"), Item("b", None, {}, "same-1"), Item("c", None, {}, "same-2"),
             Item("d", None, {}, "same-2"), Item("e", None, {}, "same-1"), Item("f", None, {}, "alone"),
             Item("g", None, {}, "same-3"), Item("h", None, {}, "same-3")]
    assignment = {"a": "training", "b": "test", "c": "validation", "d": "training", "e": "validation",
                  "f": "test", "g": "training", "h": "training"}
    before = dict(assignment)
    found = splitting.repeats(items, assignment)
    assert found == {"test-training": [("b", "a")], "test-validation": [("b", "e")],
                     "training-validation": [("a", "e"), ("d", "c")]}
    assert assignment == before


def test_digests_do_not_change_where_a_draw_puts_an_item():
    plain, with_digests = make_items(), make_items(digests=True)
    assert splitting.draw(plain, seed=2, counts=UNIT_COUNTS) == splitting.draw(with_digests, seed=2, counts=UNIT_COUNTS)


def test_repeats_none_without_digests():
    items = [Item("a", None, {}, "same"), Item("b", None, {}, "same"), Item("c", None, {})]
    assert splitting.repeats(items, {"a": "training", "b": "test", "c": "test"}) is None


def test_no_repeats_gives_an_empty_list_for_every_pair_of_parts():
    items = make_items(digests=True)
    found = splitting.repeats(items, splitting.draw(items, seed=0, counts=UNIT_COUNTS))
    assert found == {"test-training": [], "test-validation": [], "training-validation": []}

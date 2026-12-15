"""Tests for the logic checks of checks.py: the whole-unit check of the split at stage 2 and the checks of stage 4.

Reads: nothing on disk except the split folders the tests write below pytest's temporary folder.
Writes or returns: nothing.
Used by: pytest, as part of the template's test suite.
"""
import datetime

import pytest

torch = pytest.importorskip("torch")

import checks  # noqa: E402
import small_model as models  # noqa: E402
import splitfolder  # noqa: E402
from synthetic import make_dataset, make_split_folder  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def loader(n_classes=10):
    return DataLoader(make_dataset(64, n_classes=n_classes), batch_size=32)


def test_initial_loss_passes_for_a_fresh_model_and_fails_for_an_overconfident_one():
    torch.manual_seed(0)
    assert checks.check_initial_loss(models.MLP(), loader(), 10, "cpu").ok
    bad = models.MLP()
    for p in bad.parameters():
        p.data.mul_(40.0)  # huge logits make the first loss far above ln(10)
    assert not checks.check_initial_loss(bad, loader(), 10, "cpu").ok


def test_overfit_one_batch_passes_normally_and_fails_when_given_too_few_steps():
    torch.manual_seed(0)
    assert checks.check_overfit_batch(models.MLP, loader(), "cpu", steps=80, target=0.05).ok
    assert not checks.check_overfit_batch(models.MLP, loader(), "cpu", steps=1, target=0.01).ok


def test_loss_decreases_compares_the_first_and_last_tenth():
    assert checks.check_loss_decreases({"step_loss": [2.0] * 10 + [1.0] * 80 + [0.5] * 10}).ok
    assert not checks.check_loss_decreases({"step_loss": [1.0] * 100}).ok


def test_finite_catches_nan_and_infinity():
    assert checks.check_finite({"step_loss": [1.0, 0.5], "val_acc": [0.9]}).ok
    assert not checks.check_finite({"step_loss": [1.0, float("nan")], "val_acc": [float("inf")]}).ok


def test_above_chance_uses_the_last_validation_accuracy():
    assert checks.check_above_chance({"val_acc": [0.2, 0.8]}, 10).ok
    assert not checks.check_above_chance({"val_acc": [0.8, 0.11]}, 10).ok


def test_all_passed_and_format_results():
    results = [checks.CheckResult("a", True, "fine"), checks.CheckResult("b", False, "broken")]
    assert not checks.all_passed(results) and checks.all_passed(results[:1])
    assert checks.format_results(results).splitlines() == ["PASS  a: fine", "FAIL  b: broken"]


def hand_split(tmp_path, parts):
    """Writes a split folder from {part: [(item id, unit id)]} without the whole-unit check, as a hand-built split."""
    rows = {part: tuple(splitfolder.SplitRow(item, unit, {"a": 1}, False, None) for item, unit in parts.get(part, ()))
            for part in ("training", "validation", "test")}
    count = len({row.id for found in rows.values() for row in found})
    split = splitfolder.Split("plates", "hand-v1", "supplied", None, 40, datetime.date(2026, 12, 12), count, rows)
    return splitfolder.write_split(tmp_path / "splits", split, "# report\n")


def test_whole_units_passes_when_every_unit_is_in_one_part(tmp_path):
    result = checks.check_whole_units(make_split_folder(tmp_path, unit=lambda item: item.replace("/", "-")))
    assert result.ok and "; 0 units and 0 items" in result.detail and checks.format_results([result]).startswith("PASS")


def test_whole_units_counts_items_as_units_when_the_units_are_unknown(tmp_path):
    assert checks.check_whole_units(make_split_folder(tmp_path)).ok


def test_whole_units_fails_and_counts_a_unit_in_two_parts(tmp_path):
    folder = hand_split(tmp_path, {"training": [("a1", "plate-1"), ("a2", "plate-2")], "validation": [("b1", "plate-3")],
                                   "test": [("c1", "plate-1")]})
    result = checks.check_whole_units(folder)
    assert not result.ok and "; 1 units and 0 items" in result.detail and "plate-1" not in result.detail


def test_whole_units_fails_for_an_item_in_two_parts(tmp_path):
    folder = hand_split(tmp_path, {"training": [("a1", None)], "validation": [("b1", None)], "test": [("a1", None)]})
    result = checks.check_whole_units(folder)
    assert not result.ok and "; 1 units and 1 items" in result.detail and "a1" not in result.detail

"""Tests for stopping.py: when the written rules end a training run, checked with plain numbers and no training."""
import json
import math

import pytest

import stopping


def lower_rule(wait=5, min_change=0.0):
    """Returns a stopping rule on the validation loss, where lower is better."""
    return stopping.StopRule("val_loss", "lower", wait, min_change)


def test_best_at_measurement_12_ends_after_17():
    # The loss falls until measurement 12 and rises after it.
    values = [1.0 / m if m <= 12 else 1.0 / 12 + 0.01 * (m - 12) for m in range(1, 31)]
    rule, ended_at = lower_rule(wait=5), None
    for measurement, value in enumerate(values, start=1):
        rule = rule.update(measurement, measurement * 10, value)
        if rule.wait_over:
            ended_at = measurement
            break
    assert ended_at == 17
    assert rule.best_epoch == 12 and rule.best_step == 120 and rule.since_best == 5


def test_val_every_10_ends_50_epochs_after_best():
    rule, reason = lower_rule(wait=5), None
    for epoch in range(1, 201):
        if stopping.is_measured(epoch, 200, 10):
            rule = rule.update(epoch, epoch * 4, abs(epoch - 30) + 1.0)  # the lowest loss is at epoch 30
        reason = stopping.end_reason(epoch, 200, rule)
        if reason:
            break
    assert (epoch, reason, rule.best_epoch) == (80, "no improvement", 30)


def test_is_measured_counts_from_one_and_always_measures_the_last_epoch():
    measured = [epoch for epoch in range(1, 26) if stopping.is_measured(epoch, 25, 10)]
    assert measured == [10, 20, 25]
    assert all(stopping.is_measured(epoch, 3, 1) for epoch in (1, 2, 3))


def test_val_every_below_one_is_refused():
    with pytest.raises(ValueError):
        stopping.is_measured(1, 10, 0)


def test_wait_zero_never_ends():
    rule = lower_rule(wait=0)
    for epoch in range(1, 101):
        rule = rule.update(epoch, epoch, float(epoch))  # the loss rises at every measurement
        assert not rule.wait_over
        assert stopping.end_reason(epoch, 101, rule) is None
    assert stopping.end_reason(101, 101, rule) == "maximum epochs"


def test_equal_value_is_not_an_improvement():
    rule = lower_rule().update(1, 10, 0.5).update(2, 20, 0.5)
    assert rule.best_epoch == 1 and rule.best_step == 10
    assert rule.since_best == 1 and not rule.last_was_best


def test_min_change_ignores_small_gains():
    rule = lower_rule(min_change=0.01).update(1, 10, 0.5)
    rule = rule.update(2, 20, 0.495)  # better by 0.005 only
    assert rule.best_epoch == 1 and rule.since_best == 1 and not rule.last_was_best
    rule = rule.update(3, 30, 0.48)  # better than the best by 0.02
    assert rule.best_epoch == 3 and rule.best_value == 0.48 and rule.since_best == 0 and rule.last_was_best


def test_first_measurement_is_always_the_best():
    rule = lower_rule(min_change=100.0).update(4, 40, 7.0)
    assert (rule.best_value, rule.best_epoch, rule.best_step, rule.since_best) == (7.0, 4, 40, 0)
    assert rule.last_was_best


def test_higher_is_better_for_val_acc():
    better = stopping.check_watch("val_acc", stopping.VALIDATION_MEASURES)
    assert better == "higher"
    rule = stopping.StopRule("val_acc", better, wait=5, min_change=0.0)
    rule = rule.update(1, 10, 0.8).update(2, 20, 0.9).update(3, 30, 0.85)
    assert rule.best_value == 0.9 and rule.best_epoch == 2 and rule.since_best == 1


def test_maximum_wins_when_both_reached():
    rule = lower_rule(wait=1).update(1, 10, 0.5).update(2, 20, 0.6)
    assert rule.wait_over
    assert stopping.end_reason(2, 2, rule) == "maximum epochs"
    assert stopping.end_reason(2, 5, rule) == "no improvement"
    assert stopping.end_reason(1, 5, None) is None


def test_update_returns_a_new_rule_and_leaves_the_old_one():
    first = lower_rule()
    second = first.update(1, 10, 0.5)
    assert first.best_value is None and second.best_value == 0.5
    with pytest.raises(Exception):
        first.since_best = 3  # frozen


def test_non_finite_value_is_refused():
    rule = lower_rule().update(1, 10, 0.5)
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            rule.update(2, 20, value)


def test_unknown_watch_lists_known_measures():
    with pytest.raises(SystemExit) as refused:
        stopping.check_watch("val_map", stopping.VALIDATION_MEASURES)
    message = str(refused.value)
    assert "val_map" in message
    assert "val_acc, val_loss" in message  # alphabetical order


def test_reasons_are_the_three_written_ones():
    assert stopping.REASONS == ("maximum epochs", "no improvement", "step limit")
    assert stopping.VALIDATION_MEASURES == {"val_loss": "lower", "val_acc": "higher"}


def test_restored_rule_continues_the_count():
    values = [0.9, 0.7, 0.8, 0.85]
    original = lower_rule(wait=3)
    for epoch, value in enumerate(values, start=1):
        original = original.update(epoch, epoch * 10, value)
    saved = json.loads(json.dumps(original.to_dict()))  # a checkpoint keeps the count as plain numbers
    assert set(saved) == {"best_value", "best_epoch", "best_step", "since_best", "last_was_best"}
    restored = lower_rule(wait=3).restored(saved)
    assert restored == original
    assert restored.since_best == 2 and not restored.wait_over
    assert restored.update(5, 50, 0.95).wait_over  # the third measurement without a gain ends the wait
    assert lower_rule(wait=3).restored(None) == lower_rule(wait=3)

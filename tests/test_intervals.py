"""Tests for intervals.py: the Wilson interval, the resampling of whole units, the interval record and the verdict.

Reads: nothing; every test builds its own small rows.
Writes or returns: nothing.
Used by: pytest, as part of the template's test suite.
"""
import pytest

import intervals


def make_rows(units, per_unit, wrong_units=()):
    """Builds rows in `units` units of `per_unit` items; every item of a unit in `wrong_units` is predicted wrongly."""
    rows = []
    for unit in range(units):
        for k in range(per_unit):
            guess = "b" if unit in wrong_units else "a"
            rows.append({"item": f"i{unit}-{k}", "unit": f"u{unit}", "groups": [], "truth": "a",
                         "predictions": [{"label": guess, "confidence": 0.9}]})
    return rows


def share_correct(rows):
    """Scores a list of rows as the share whose first prediction equals the truth; fails on a split unit when asked."""
    return sum(1 for row in rows if row["predictions"][0]["label"] == row["truth"]) / len(rows)


def test_wilson_matches_the_known_interval_for_50_of_100():
    # The textbook Wilson 95% interval for 50 of 100 is about 0.4038 to 0.5962.
    low, high = intervals.wilson(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3)
    assert high == pytest.approx(0.5962, abs=1e-3)


def test_wilson_stays_inside_zero_and_one():
    low, high = intervals.wilson(10, 10)
    assert 0.0 <= low < high <= 1.0


def test_lower_end_equal_to_target_passes():
    assert intervals.verdict(0.8, 0.9, 0.8, "higher") == "passed"
    assert intervals.verdict(0.7, 0.8, 0.8, "lower") == "passed"


def test_whole_interval_below_fails():
    assert intervals.verdict(0.60, 0.79, 0.8, "higher") == "failed"


def test_interval_across_target_is_not_shown():
    assert intervals.verdict(0.7, 0.9, 0.8, "higher") == "not shown either way"
    assert intervals.verdict(0.7, 0.9, 0.8, "lower") == "not shown either way"


def test_lower_is_better_swaps_directions():
    # The same interval above the target passes when higher is better and fails when lower is better.
    assert intervals.verdict(0.85, 0.95, 0.8, "higher") == "passed"
    assert intervals.verdict(0.85, 0.95, 0.8, "lower") == "failed"
    # And an interval wholly below the target fails when higher is better and passes when lower is better.
    assert intervals.verdict(0.5, 0.7, 0.8, "higher") == "failed"
    assert intervals.verdict(0.5, 0.7, 0.8, "lower") == "passed"


def test_resampling_repeats_with_the_seed():
    rows = make_rows(units=12, per_unit=3, wrong_units=(1, 4, 7))
    first = intervals.resample_units(rows, share_correct, seed=7)
    assert first == intervals.resample_units(rows, share_correct, seed=7)
    assert first[0] < share_correct(rows) < first[1]

    # The interval takes only a few distinct values, so two seeds may agree on it; the draws themselves must differ.
    def draws(seed):
        """Returns every score that one run of the resampling computed."""
        seen = []
        intervals.resample_units(rows, lambda part: seen.append(share_correct(part)) or seen[-1], seed, resamples=60)
        return seen

    assert draws(7) == draws(7)
    assert draws(7) != draws(8)


def test_shared_units_are_drawn_whole():
    # Every unit holds 3 items, so every draw must hold a multiple of 3 rows.
    seen = []

    def score(rows):
        """Notes how many rows each resample holds, then returns their share of correct answers."""
        seen.append(len(rows))
        return share_correct(rows)

    intervals.resample_units(make_rows(units=6, per_unit=3, wrong_units=(2,)), score, seed=1, resamples=50)
    assert seen and all(size % 3 == 0 for size in seen)


def test_one_unit_has_no_interval_and_shows_nothing_either_way():
    rows = make_rows(units=1, per_unit=4)
    assert intervals.resample_units(rows, share_correct, seed=1) == (None, None)
    assert intervals.resample_units_mean({"one": rows, "two": rows}, share_correct, seed=1) == (None, None)
    record = intervals.interval(rows, share_correct, 1, unit_kind="plate")
    assert (record["low"], record["high"], record["number"], record["level"]) == (None, None, 1, 0.95)
    for target, better in ((0.5, "higher"), (2.0, "higher"), (0.5, "lower")):
        assert intervals.verdict(None, None, target, better) == "not shown either way"


def test_identical_draws_return_the_score():
    # Every unit is right, so every draw scores 1.0 and the interval collapses onto it.
    rows = make_rows(units=5, per_unit=2)
    assert intervals.resample_units(rows, share_correct, seed=3) == (1.0, 1.0)


def test_mean_resampling_scores_every_model_on_the_same_draw():
    # Model "one" is right on units 0 to 5 and wrong on 6 to 9; model "two" is the reverse, so each draw of units
    # gives the two models scores that add to 1.0 and their mean is always 0.5.
    one = make_rows(units=10, per_unit=2, wrong_units=(6, 7, 8, 9))
    two = make_rows(units=10, per_unit=2, wrong_units=(0, 1, 2, 3, 4, 5))
    low, high = intervals.resample_units_mean({"one": one, "two": two}, share_correct, seed=5)
    assert (low, high) == pytest.approx((0.5, 0.5))


def test_rate_with_items_as_their_own_units_uses_wilson():
    rows = [{"item": f"i{k}", "unit": f"i{k}", "groups": [], "truth": "a",
             "predictions": [{"label": "a" if k < 8 else "b", "confidence": 1.0}]} for k in range(10)]
    result = intervals.interval(rows, share_correct, seed=1, unit_kind="image", is_rate=True)
    assert result["method"] == "Wilson"
    assert (result["counted"], result["number"], result["level"]) == ("image", 10, 0.95)
    assert (result["low"], result["high"]) == pytest.approx(intervals.wilson(8, 10))


def test_shared_units_resample_whole_units_and_count_them():
    rows = make_rows(units=8, per_unit=3, wrong_units=(2, 5))
    result = intervals.interval(rows, share_correct, seed=1, unit_kind="micrograph", is_rate=True)
    assert result["method"] == "resampling whole units"
    assert (result["counted"], result["number"]) == ("micrograph", 8)


def test_unknown_units_resample_items():
    # With no unit given, each item is drawn on its own; a score that is not a rate is resampled and the record says
    # that the units are unknown, with the number of items behind it.
    rows = [{**row, "unit": None} for row in make_rows(units=6, per_unit=3, wrong_units=(1, 4))]
    result = intervals.interval(rows, share_correct, seed=1, unit_kind="cannot be identified", is_rate=False)
    assert result["method"] == "resampling items"
    assert result["counted"] == "images, units unknown"
    assert result["number"] == 18
    assert result["low"] <= share_correct(rows) <= result["high"]


def test_unknown_units_with_a_rate_resample_items_and_say_so():
    # Wilson assumes that every item is its own unit; with unknown units that is not known, so the items are drawn.
    rows = [{**row, "unit": None} for row in make_rows(units=5, per_unit=4, wrong_units=(0,))]
    result = intervals.interval(rows, share_correct, seed=1, unit_kind="cannot be identified", is_rate=True)
    assert result["method"].startswith("resampling items")
    assert (result["counted"], result["number"]) == ("images, units unknown", 20)


def test_mean_interval_counts_units_of_the_first_model():
    one = make_rows(units=4, per_unit=2, wrong_units=(0,))
    two = make_rows(units=4, per_unit=2, wrong_units=(1,))
    result = intervals.interval({"one": one, "two": two}, share_correct, seed=2, unit_kind="slide", is_rate=True)
    assert result["method"].startswith("resampling whole units")
    assert (result["counted"], result["number"]) == ("slide", 4)


@pytest.mark.parametrize("known", [True, False], ids=["whole units", "units unknown"])
def test_scoring_a_draw_from_positions_gives_the_same_interval(known):
    # `at` only saves building lists of rows: drawn from the same seed, the draws must hold the same rows.
    rows = make_rows(units=7, per_unit=3, wrong_units=(1, 4))
    rows = rows if known else [{**row, "unit": None} for row in rows]
    right = [row["predictions"][0]["label"] == row["truth"] for row in rows]
    at = lambda positions: sum(right[p] for p in positions) / len(positions)
    assert intervals.resample_units(rows, share_correct, seed=4, at=at) == intervals.resample_units(rows, share_correct, seed=4)
    two = make_rows(units=7, per_unit=3, wrong_units=(2,))
    two = two if known else [{**row, "unit": None} for row in two]
    right_two = [row["predictions"][0]["label"] == row["truth"] for row in two]
    both = {"one": rows, "two": two}
    fast = {"one": at, "two": lambda positions: sum(right_two[p] for p in positions) / len(positions)}
    assert (intervals.resample_units_mean(both, share_correct, seed=4, at=fast)
            == intervals.resample_units_mean(both, share_correct, seed=4))

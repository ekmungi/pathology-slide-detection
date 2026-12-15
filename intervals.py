"""The 95% intervals of scores, and the verdict that an interval gives against a target.

Reads: rows of saved answers, each a dict with "item", "unit" (None when the units cannot be identified), "groups",
"truth" and "predictions"; and a score function that turns a list of such rows into one number.
Writes or returns: (low, high) pairs, the interval record that metrics.json keeps for each result, and one of the three
verdict texts. Nothing is written to disk.
Used by: scoring.py, which scores the rows; run_eval.py and the project's evaluation.py reach it through scoring.py.
SciPy does the arithmetic. A rate over items that are each their own unit uses the Wilson interval; every other score
resamples whole units 1,000 times from the run's seed and takes the 2.5th and 97.5th percentiles. When the units cannot
be identified, the items are resampled one by one, and the record says so. A score that rests on fewer than two
units (or items) has no interval: its low and high are None, written as null, and its verdict shows nothing either way.
Two floors keep an interval honest when the units show no spread. The interval of a rate is never narrower than the
Wilson interval over its items taken as independent, so a model right on every plate still gets an interval; the
method then ends with WIDENED. A score that is not a rate and is the same on every draw has no interval at all: its
low and high are None and the method ends with NO_SPREAD.
"""
import numpy as np
from scipy import stats

import runformat

WILSON = "Wilson"
WIDENED = "widened to the Wilson interval over items"   # ends the method of a rate whose floor moved an end
NO_SPREAD = runformat.NO_SPREAD                         # ends the method of a score with no spread and no interval
RESAMPLING = "resampling whole units"
RESAMPLING_ITEMS = "resampling items"  # used when the units cannot be identified, so each item is drawn on its own
UNITS_UNKNOWN = "images, units unknown"   # what "counted" says when the items themselves are resampled
RESULTS = ("passed", "failed", "not shown either way")


def wilson(successes, n, level=0.95):
    """Returns the (low, high) Wilson interval of a rate of `successes` out of `n` items, at confidence `level`."""
    found = stats.binomtest(int(successes), int(n)).proportion_ci(confidence_level=level, method="wilson")
    return float(found.low), float(found.high)


def _units_known(rows):
    """True when every row names its unit, so that whole units can be drawn."""
    return all(row["unit"] is not None for row in rows)


def _by_unit(rows, known):
    """Groups rows by unit, in order of first appearance; with unknown units every row is a unit of its own."""
    groups = {}
    for position, row in enumerate(rows):
        groups.setdefault(row["unit"] if known else position, []).append(row)
    return groups


def _unit_positions(rows, known):
    """Returns {unit: array of the positions of its rows}, in order of first appearance; with unknown units the key is
    the row's own position."""
    groups = {}
    for position, row in enumerate(rows):
        groups.setdefault(row["unit"] if known else position, []).append(position)
    return {key: np.array(found, dtype=np.intp) for key, found in groups.items()}


def _gather(groups, drawn, known):
    """Returns the row positions of the drawn units, unit after unit, as one array; a unit not in `groups` adds none.

    With unknown units each unit is one row whose key is its position, so the drawn keys are the positions already.
    """
    if not known:
        found = np.asarray(drawn, dtype=np.intp)
        return found[found < len(groups)]
    picked = [groups[key] for key in drawn if key in groups]
    return np.concatenate(picked) if picked else np.array([], dtype=np.intp)


def _percentiles(statistic, count, observed, seed, level, resamples):
    """Draws `count` units with replacement `resamples` times, scoring each draw with `statistic(indices)`.

    Returns the (low, high) percentiles. With fewer than two units there is nothing to draw from, so there is no
    interval and both ends are None; its verdict is then "not shown either way". A score that every draw of two or
    more units repeats has no spread, and SciPy gives no interval for it, so both ends are the score.
    """
    if count < 2:
        return None, None
    drawn = stats.bootstrap((np.arange(count),), statistic, vectorized=False, method="percentile",
                            n_resamples=resamples, confidence_level=level, rng=np.random.default_rng(seed))
    low, high = float(drawn.confidence_interval.low), float(drawn.confidence_interval.high)
    if np.isnan(low) or np.isnan(high):
        return observed, observed
    return low, high


def resample_units(rows, score, seed, level=0.95, resamples=1000, at=None):
    """Returns the (low, high) interval of `score(rows)` from drawing whole units with replacement.

    `rows` is a list of rows and `score` a function from a list of rows to a number. A row whose unit is None is a
    unit of its own, so that items are resampled when the units are unknown. The same seed gives the same interval.
    `at`, when given, scores a draw from the positions of its rows in `rows` and must equal
    score([rows[p] for p in positions]); it only saves building a list of rows for each of the draws.
    """
    known = _units_known(rows)
    groups = _unit_positions(rows, known)
    keys = list(groups)

    def statistic(indices):
        """Scores the rows of the units that one draw picked, unit after unit."""
        drawn = np.asarray(indices, dtype=np.intp) if not known else [keys[int(index)] for index in indices]
        positions = _gather(groups, drawn, known)
        return at(positions) if at is not None else score([rows[position] for position in positions])

    return _percentiles(statistic, len(keys), score(rows), seed, level, resamples)


def resample_units_mean(rows_by_model, score, seed, level=0.95, resamples=1000, at=None):
    """Returns the (low, high) interval of the mean over models of `score`, drawing whole units.

    `rows_by_model` maps a model name to its rows. The models were run on the same units, so one draw of units is
    scored with every model's rows and the scores are averaged before the percentiles are taken. `at`, when given,
    maps each model name to a function that scores that model's rows from their positions, as in resample_units.
    """
    known = all(_units_known(rows) for rows in rows_by_model.values())
    names, grouped = list(rows_by_model), [_unit_positions(rows, known) for rows in rows_by_model.values()]
    keys = list(dict.fromkeys(key for groups in grouped for key in groups))

    def one(name, groups, drawn):
        """Scores one model on the rows of the drawn units."""
        positions = _gather(groups, drawn, known)
        if at is not None:
            return at[name](positions)
        return score([rows_by_model[name][position] for position in positions])

    def statistic(indices):
        """Scores one draw of units with every model and averages; with unknown units the keys are the positions."""
        drawn = np.asarray(indices, dtype=np.intp) if not known else [keys[int(index)] for index in indices]
        return float(np.mean([one(name, groups, drawn) for name, groups in zip(names, grouped)]))

    by_unit = [_by_unit(rows, known) for rows in rows_by_model.values()]
    observed = float(np.mean([score([item for group in groups.values() for item in group]) for groups in by_unit]))
    return _percentiles(statistic, len(keys), observed, seed, level, resamples)


def interval(rows, score, seed, *, unit_kind, is_rate=False, level=0.95, resamples=1000, at=None):
    """Returns the interval record of one result: low, high, level, method, counted and number.

    `rows` is a list of rows, or a dict of model name to rows for a mean over models. `score` turns a list of rows
    into the result's value. `is_rate` says the value is a share of items that are right, which allows Wilson. Wilson
    is used for a rate of one model when every item is known to be its own unit. When the units are unknown, the
    items are resampled one by one and `counted` says so, because the interval is then probably too narrow.
    Everything else resamples whole units. `number` is the number of units behind the result, or of items when the
    units are unknown. `at` is the faster scoring from row positions that resample_units and resample_units_mean
    take (one function, or one per model name); it changes no number.
    """
    models = rows if isinstance(rows, dict) else None
    first = next(iter(models.values())) if models else rows
    known = _units_known(first) and (models is None or all(_units_known(part) for part in models.values()))
    counted = unit_kind if known else UNITS_UNKNOWN
    own_units = known and all(row["unit"] == row["item"] for row in first)
    if models is None and is_rate and own_units:
        # A rate over independent items: the successes follow from the value, and Wilson needs no resampling. One
        # item is one unit, and a score over a single unit has no interval, as when units are resampled.
        low, high = (None, None) if len(first) < 2 else wilson(round(score(first) * len(first)), len(first), level)
        return {"low": low, "high": high, "level": level, "method": WILSON, "counted": counted,
                "number": len(first)}
    # Otherwise draw whole units (or items, when the units are unknown) and take percentiles.
    if models is None:
        low, high = resample_units(first, score, seed, level, resamples, at=at)
    else:
        low, high = resample_units_mean(models, score, seed, level, resamples, at=at)
    number = len(_by_unit(first, known)) if known else len(first)
    method = RESAMPLING if known else RESAMPLING_ITEMS
    low, high, method = _floor(low, high, method, models or {"": first}, score, is_rate, level)
    return {"low": low, "high": high, "level": level, "method": method, "counted": counted, "number": number}


def _floor(low, high, method, rows_by_model, score, is_rate, level):
    """Returns (low, high, method) after the two floors under a resampled interval.

    A rate's interval becomes the union of the resampled interval and the Wilson interval over the items of the first
    model, with the value times the number of items as the successes; for a mean over models the value is the mean.
    The method ends with WIDENED when that moved an end. A score that is not a rate and has an interval of zero width
    gets no interval, and the method ends with NO_SPREAD. An interval that does not exist (fewer than two units) stays
    without one.
    """
    if low is None or high is None:
        return low, high, method
    if is_rate:
        items = len(next(iter(rows_by_model.values())))
        value = float(np.mean([score(rows) for rows in rows_by_model.values()]))
        floor_low, floor_high = wilson(round(value * items), items, level)
        widened = (min(low, floor_low), max(high, floor_high))
        return (*widened, f"{method}, {WIDENED}") if widened != (low, high) else (low, high, method)
    if low == high:
        return None, None, f"{method}, {NO_SPREAD}"
    return low, high, method


def verdict(low, high, target, better):
    """Returns "passed", "failed" or "not shown either way" for an interval against a target.

    Higher is better: passed when the whole interval is at or above the target (`low >= target`), failed when it is
    wholly below (`high < target`). Lower is better: passed when `high <= target`, failed when `low > target`.
    An interval that crosses the target shows neither, and so does a score without an interval (low and high None).
    """
    if low is None or high is None:
        return RESULTS[2]
    if better == "higher":
        passed, failed = low >= target, high < target
    else:
        passed, failed = high <= target, low > target
    if passed:
        return RESULTS[0]
    return RESULTS[1] if failed else RESULTS[2]

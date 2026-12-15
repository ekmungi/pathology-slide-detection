"""Tests for the rules of runformat.py that keep each kind of run to its own data and its own fields.

Reads: the examples of the run format in run_examples.py.
Writes or returns: nothing; every test works on copies of the examples.
Used by: pytest, as part of the template's test suite.
"""
import copy

import pytest

import runformat
from run_examples import TEST_METRICS, TEST_RUN, TRAINING_METRICS, TRAINING_RUN

EXAMPLES = [("run.json", TEST_RUN, None), ("run.json", TRAINING_RUN, None),
            ("metrics.json", TEST_METRICS, TEST_RUN), ("metrics.json", TRAINING_METRICS, TRAINING_RUN)]


def objects_of(value, path=()):
    """Yields the path of every object (dict) in a nested example, the whole document first, depth first."""
    if isinstance(value, dict):
        yield path
        for key, inner in value.items():
            yield from objects_of(inner, path + (key,))
    elif isinstance(value, list):
        for position, inner in enumerate(value):
            yield from objects_of(inner, path + (position,))


def dotted(path):
    """Writes a path of keys and positions the way a problem names it: data.test[0].fingerprint."""
    text = ""
    for part in path:
        text += f"[{part}]" if isinstance(part, int) else (f".{part}" if text else part)
    return text


def changed(document, path, value):
    """Returns a deep copy of `document` with the value at `path` replaced (or added, for a new key)."""
    copied = copy.deepcopy(document)
    holder = copied
    for part in path[:-1]:
        holder = holder[part]
    holder[path[-1]] = value
    return copied


def check(document, run):
    """Returns the problems of a run.json (run is None) or of a metrics.json judged against `run`."""
    return runformat.check_run(document) if run is None else runformat.check_metrics(document, run)


def evaluation_run(**data):
    """Returns a passing evaluation run (run_eval.py on validation data), with some of its data roles replaced."""
    run = {**copy.deepcopy(TEST_RUN), "kind": "evaluation", "targets": [], "cutoffs": []}
    run["data"] = {"training": [], "validation": [copy.deepcopy(TRAINING_RUN["data"]["validation"][0])], "test": []}
    run["data"].update(copy.deepcopy(data))
    run["headline"] = {"name": "accuracy", "role": "validation", "group": "all"}
    return run


def plain_part(part):
    """Returns a test part's entry without the reading fields, as a part of another role holds it."""
    return {key: value for key, value in part.items() if key not in ("reading", "earlier_readings")}


# --- Each kind of run reads only its own roles of data ---


def test_a_test_run_that_also_lists_validation_data_is_refused():
    run = copy.deepcopy(TEST_RUN)
    run["data"]["validation"] = copy.deepcopy(TRAINING_RUN["data"]["validation"])
    assert any("data.validation" in problem and "test run" in problem for problem in runformat.check_run(run))


def test_an_evaluation_run_whose_validation_part_is_named_test_is_refused():
    assert runformat.check_run(evaluation_run()) == []
    run = evaluation_run(validation=[plain_part(TEST_RUN["data"]["test"][0])])   # the part named "test"
    assert any("data.validation[0].part" in problem and "'test'" in problem for problem in runformat.check_run(run))


def test_a_test_run_whose_test_part_is_named_validation_is_refused():
    run = copy.deepcopy(TEST_RUN)
    run["data"]["test"][0]["part"] = "validation"
    assert any("data.test[0].part" in problem and "'validation'" in problem for problem in runformat.check_run(run))


def test_an_evaluation_run_with_training_data_is_refused():
    run = evaluation_run(training=copy.deepcopy(TRAINING_RUN["data"]["training"]))
    assert any("data.training" in problem and "evaluation run" in problem for problem in runformat.check_run(run))


# --- Closed shapes: a field the format does not define is named, at every level ---


@pytest.mark.parametrize("label, document, run", EXAMPLES,
                         ids=["test run", "training run", "test metrics", "training metrics"])
def test_a_field_the_format_does_not_define_is_named_at_every_level(label, document, run):
    for path in objects_of(document):
        problems = check(changed(document, path + ("surplus",), 1), run)
        assert f"{label}: {dotted(path + ('surplus',))} is not a field of {label}" in problems, dotted(path)


def test_training_metrics_with_a_test_score_fail():
    metrics = changed(TRAINING_METRICS, ("test_accuracy",), 0.99)
    assert "metrics.json: test_accuracy is not a field of metrics.json" in runformat.check_metrics(metrics, TRAINING_RUN)
    metrics = changed(TRAINING_METRICS, ("results", 0, "role"), "test")
    assert any("results[0].role" in problem for problem in runformat.check_metrics(metrics, TRAINING_RUN))


# --- Rules the specification fixes ---


def test_a_test_run_names_no_kept_model_and_no_steps():
    metrics = changed(TEST_METRICS, ("model",), {"file": "best.pt", "sha256": "x", "epoch": 3})
    assert any("model must be null" in problem for problem in runformat.check_metrics(metrics, TEST_RUN))
    for key in ("steps", "epochs_completed"):
        problems = runformat.check_metrics(changed(TEST_METRICS, (key,), 10), TEST_RUN)
        assert any(f"{key} must be null" in problem for problem in problems), key


def test_the_interval_level_is_95_percent():
    metrics = changed(TEST_METRICS, ("results", 0, "interval", "level"), 0.5)
    assert any("results[0].interval.level" in problem and "0.95" in problem
               for problem in runformat.check_metrics(metrics, TEST_RUN))


def test_a_training_run_has_no_targets_or_cutoffs():
    run = changed(TRAINING_RUN, ("targets",), copy.deepcopy(TEST_RUN["targets"]))
    assert any("targets" in problem and "training run" in problem for problem in runformat.check_run(run))
    run = changed(TRAINING_RUN, ("cutoffs",), [{"model": "model", "group": "all", "value": 0.5}])
    assert any("cutoffs" in problem and "training run" in problem for problem in runformat.check_run(run))


def test_a_run_without_a_model_is_refused():
    assert any("models is empty" in problem for problem in runformat.check_run(changed(TEST_RUN, ("models",), [])))


def test_several_models_are_judged_by_their_mean_and_one_model_by_itself():
    metrics = changed(TEST_METRICS, ("verdicts", 0, "model"), "net-1")   # one of three networks, judged alone
    assert any("verdicts[0].model" in problem and "mean" in problem
               for problem in runformat.check_metrics(metrics, TEST_RUN))
    single = changed(TEST_RUN, ("models",), TEST_RUN["models"][:1])
    assert any("verdicts[0].model" in problem and "net-1" in problem
               for problem in runformat.check_metrics(TEST_METRICS, single))


# --- A score that rests on fewer than two units has no interval ---


def bounds(metrics, position, low, high, number):
    """Returns a copy of `metrics` whose result at `position` has the given interval bounds and number of units."""
    copied = copy.deepcopy(metrics)
    copied["results"][position]["interval"].update(low=low, high=high, number=number)
    return copied


def test_a_score_on_one_unit_has_null_bounds_and_its_verdict_shows_nothing_either_way():
    metrics = bounds(TEST_METRICS, 2, None, None, 1)   # the mean over all images, which verdicts[1] judges
    assert runformat.check_metrics(metrics, TEST_RUN) == []
    passed = changed(metrics, ("verdicts", 1, "result"), "passed")
    assert any("verdicts[1].result" in problem and "not shown either way" in problem
               for problem in runformat.check_metrics(passed, TEST_RUN))


def test_null_bounds_with_two_units_are_accepted_when_the_units_showed_no_spread():
    metrics = bounds(TEST_METRICS, 0, None, None, 14)
    metrics["results"][0]["interval"]["method"] = f"resampling whole units, {runformat.NO_SPREAD}"
    assert not [problem for problem in runformat.check_metrics(metrics, TEST_RUN)
                if problem.startswith("metrics.json: results[0].interval")]


def test_null_bounds_come_together_and_only_below_two_units():
    for low, high, number in ((None, 0.9, 1), (0.8, None, 1), (None, None, 14)):
        problems = runformat.check_metrics(bounds(TEST_METRICS, 0, low, high, number), TEST_RUN)
        assert any(problem.startswith("metrics.json: results[0].interval") for problem in problems), (low, high, number)


# --- An earlier test run counts its shared items; a reading listed by hand has none ---


@pytest.mark.parametrize("position, shared", [(1, None), (1, 0), (0, 5)], ids=["run without", "run with 0", "hand with"])
def test_shared_items_go_with_an_earlier_run_and_never_with_a_hand_reading(position, shared):
    run = changed(TEST_RUN, ("data", "test", 0, "earlier_readings", position, "shared"), shared)
    problems = runformat.check_run(run)
    assert any(f"earlier_readings[{position}].shared" in problem for problem in problems), problems

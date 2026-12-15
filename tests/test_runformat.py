"""Tests for runformat.py: the checks on run.json and metrics.json, and the comparison used when a run starts again.

Reads: the examples of the run format in run_examples.py.
Writes or returns: nothing; every test works on copies of the examples.
Used by: pytest, as part of the template's test suite.
"""
import copy
import json
from pathlib import Path

import pytest

import runformat
from run_examples import TEST_METRICS, TEST_RUN, TRAINING_METRICS, TRAINING_RUN

# The run.json and metrics.json of the two example runs that Jeeves 3.42 saved, in format 1, kept byte for byte.
FORMAT_1 = Path(__file__).parent / "format-1"


def format_1(name):
    """Returns one saved format 1 document, such as "test-run", as a dict."""
    return json.loads((FORMAT_1 / f"{name}.json").read_text(encoding="utf-8"))


def paths_of(value, prefix=()):
    """Yields every dict key of a nested example as a tuple of keys and list positions, depth first."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield prefix + (key,)
            yield from paths_of(inner, prefix + (key,))
    elif isinstance(value, list):
        for position, inner in enumerate(value):
            yield from paths_of(inner, prefix + (position,))


def dotted(path):
    """Writes a path of keys and positions the way a problem names it: data.test[0].fingerprint."""
    text = ""
    for part in path:
        text += f"[{part}]" if isinstance(part, int) else (f".{part}" if text else part)
    return text


def without(document, path):
    """Returns a deep copy of `document` with the key at `path` removed."""
    copied = copy.deepcopy(document)
    holder = copied
    for part in path[:-1]:
        holder = holder[part]
    del holder[path[-1]]
    return copied


def changed(document, path, value):
    """Returns a deep copy of `document` with the value at `path` replaced."""
    copied = copy.deepcopy(document)
    holder = copied
    for part in path[:-1]:
        holder = holder[part]
    holder[path[-1]] = value
    return copied


# --- The examples ---


def test_examples_from_the_specification_pass():
    assert runformat.check_run(TEST_RUN) == []
    assert runformat.check_run(TRAINING_RUN) == []
    assert runformat.check_metrics(TEST_METRICS, TEST_RUN) == []
    assert runformat.check_metrics(TRAINING_METRICS, TRAINING_RUN) == []


def test_the_checks_leave_their_arguments_alone():
    run, metrics = copy.deepcopy(TEST_RUN), copy.deepcopy(TEST_METRICS)
    runformat.check_run(run)
    runformat.check_metrics(metrics, run)
    assert run == TEST_RUN and metrics == TEST_METRICS


def test_constants_match_the_format():
    assert runformat.FORMAT == 2 and runformat.FORMATS == (1, 2)
    assert runformat.KINDS == ("training", "test", "evaluation")
    assert runformat.RESULTS == ("passed", "failed", "not shown either way")
    assert runformat.REASONS == ("maximum epochs", "no improvement", "step limit")


# --- Missing fields ---


@pytest.mark.parametrize("run", [TEST_RUN, TRAINING_RUN], ids=["test run", "training run"])
def test_each_removed_field_is_named(run):
    for path in paths_of(run):
        problems = runformat.check_run(without(run, path))
        assert f"run.json: {dotted(path)} is missing" in problems, dotted(path)


@pytest.mark.parametrize("metrics, run", [(TEST_METRICS, TEST_RUN), (TRAINING_METRICS, TRAINING_RUN)],
                         ids=["test metrics", "training metrics"])
def test_each_removed_result_field_is_named(metrics, run):
    for path in paths_of(metrics):
        problems = runformat.check_metrics(without(metrics, path), run)
        assert f"metrics.json: {dotted(path)} is missing" in problems, dotted(path)


def test_null_is_not_a_missing_field():
    run = changed(TEST_RUN, ("uncommitted_changes",), None)
    run = changed(run, ("data", "test", 0, "units"), None)
    run = changed(run, ("models", 0, "sha256"), None)
    assert runformat.check_run(run) == []


def test_null_where_a_value_is_required_is_named():
    problems = runformat.check_run(changed(TEST_RUN, ("project",), None))
    assert any(problem.startswith("run.json: project must be text") for problem in problems)


def test_a_wrong_type_is_named_with_the_value():
    problems = runformat.check_run(changed(TEST_RUN, ("data", "test", 0, "items"), "870"))
    assert any("data.test[0].items must be a whole number" in problem and "'870'" in problem for problem in problems)
    assert any("kind must be one of" in problem
               for problem in runformat.check_run(changed(TEST_RUN, ("kind",), "tests")))


def test_a_document_that_is_not_an_object_is_refused():
    assert runformat.check_run([]) == ["run.json: is not an object"]
    assert runformat.check_metrics("x", TEST_RUN) == ["metrics.json: is not an object"]


# --- Rules across fields ---


def test_two_deciding_targets_are_refused():
    run = changed(TEST_RUN, ("targets", 1, "decides"), True)
    assert any("exactly one target must decide" in problem for problem in runformat.check_run(run))
    none = changed(changed(TEST_RUN, ("targets", 0, "decides"), False), ("targets", 1, "decides"), False)
    assert any("exactly one target must decide" in problem for problem in runformat.check_run(none))


def test_a_test_run_needs_its_targets():
    problems = runformat.check_run(changed(TEST_RUN, ("targets",), []))
    assert any("a test run needs targets" in problem for problem in problems)


def test_training_run_with_test_data_is_refused():
    run = changed(TRAINING_RUN, ("data", "test"), copy.deepcopy(TEST_RUN["data"]["test"]))
    assert any("data.test" in problem and "training run" in problem for problem in runformat.check_run(run))


def test_test_run_with_training_data_is_refused():
    run = changed(TEST_RUN, ("data", "training"), copy.deepcopy(TRAINING_RUN["data"]["training"]))
    assert any("data.training" in problem and "test run" in problem for problem in runformat.check_run(run))


def test_test_run_without_test_data_is_refused():
    run = changed(TEST_RUN, ("data", "test"), [])
    assert any("data.test" in problem and "test run" in problem for problem in runformat.check_run(run))


def test_an_evaluation_run_reads_validation_data_only():
    evaluation = {**copy.deepcopy(TEST_RUN), "kind": "evaluation"}
    evaluation["data"] = {"training": [], "validation": [{**TRAINING_RUN["data"]["validation"][0]}], "test": []}
    evaluation["headline"] = {"name": "accuracy", "role": "validation", "group": "all"}
    evaluation["targets"], evaluation["cutoffs"] = [], []
    assert runformat.check_run(evaluation) == []
    evaluation["data"]["test"] = copy.deepcopy(TEST_RUN["data"]["test"])
    assert any("evaluation run" in problem and "data.test" in problem for problem in runformat.check_run(evaluation))


def test_the_reading_is_the_count_of_earlier_readings_plus_one():
    run = changed(TEST_RUN, ("data", "test", 0, "reading"), 2)
    assert any("data.test[0].reading" in problem and "3" in problem for problem in runformat.check_run(run))


def test_a_test_model_names_where_it_comes_from():
    run = changed(changed(TEST_RUN, ("models", 0, "run"), None), ("models", 0, "source"), None)
    assert any("models[0]" in problem and "run or a source" in problem for problem in runformat.check_run(run))


def test_a_target_group_must_be_all_or_a_named_group():
    run = changed(TEST_RUN, ("targets", 1, "group"), "unnamed")
    assert any("targets[1].group" in problem and "'unnamed'" in problem for problem in runformat.check_run(run))
    run = changed(TEST_RUN, ("cutoffs", 0, "model"), "net-9")
    assert any("cutoffs[0].model" in problem for problem in runformat.check_run(run))


# --- Results ---


def test_the_reason_a_training_run_ended_is_one_of_the_three():
    metrics = changed(TRAINING_METRICS, ("reason",), "got bored")
    assert any("reason must be one of" in problem for problem in runformat.check_metrics(metrics, TRAINING_RUN))
    metrics = changed(TRAINING_METRICS, ("reason",), None)
    assert any("reason" in problem for problem in runformat.check_metrics(metrics, TRAINING_RUN))
    assert any("reason must be null" in problem
               for problem in runformat.check_metrics(changed(TEST_METRICS, ("reason",), "step limit"), TEST_RUN))


def test_a_training_run_names_its_kept_model():
    metrics = changed(TRAINING_METRICS, ("model",), None)
    assert any("model" in problem and "training run" in problem
               for problem in runformat.check_metrics(metrics, TRAINING_RUN))
    metrics = changed(TRAINING_METRICS, ("verdicts",), copy.deepcopy(TEST_METRICS["verdicts"]))
    assert any("verdicts" in problem for problem in runformat.check_metrics(metrics, TRAINING_RUN))


def test_every_target_gets_one_verdict():
    metrics = changed(TEST_METRICS, ("verdicts",), TEST_METRICS["verdicts"][:1])
    problems = runformat.check_metrics(metrics, TEST_RUN)
    assert any("verdicts" in problem and "map50" in problem and "all" in problem for problem in problems)


def test_a_verdict_must_be_one_of_the_three_results():
    metrics = changed(TEST_METRICS, ("verdicts", 0, "result"), "unclear")
    assert any("verdicts[0].result must be one of" in problem
               for problem in runformat.check_metrics(metrics, TEST_RUN))


def test_a_result_in_a_role_the_run_did_not_use_is_named():
    metrics = changed(TEST_METRICS, ("results", 0, "role"), "training")
    assert any("results[0].role" in problem for problem in runformat.check_metrics(metrics, TEST_RUN))


def test_a_mean_has_its_lowest_and_highest():
    metrics = changed(TEST_METRICS, ("results", 1, "lowest"), None)
    assert any("results[1].lowest" in problem for problem in runformat.check_metrics(metrics, TEST_RUN))


def test_results_are_not_compared_with_a_run_that_has_problems():
    problems = runformat.check_metrics(TEST_METRICS, without(TEST_RUN, ("targets",)))
    assert len(problems) == 1 and "run.json" in problems[0]


# --- Comparing a second start with the first ---


def test_differences_name_the_setting():
    saved = {"lr": 0.1, "model": "cnn", "data": {"training": [{"fingerprint": "a"}]}, "max_steps": 10}
    new = {"lr": 0.01, "model": "cnn", "data": {"training": [{"fingerprint": "b"}]}, "max_steps": 20}
    assert runformat.differences(saved, new, runformat.RESUME_IGNORED) == ["data.training[0].fingerprint", "lr"]


def test_differences_ignore_what_may_change():
    saved = {"started": "a", "uncommitted_changes": True, "spec": "x", "lr": 0.1}
    new = {"started": "b", "uncommitted_changes": False, "spec": "y", "lr": 0.1}
    assert runformat.differences(saved, new, runformat.RESUME_IGNORED) == []
    assert runformat.differences(saved, new, ()) == ["spec", "started", "uncommitted_changes"]


def test_differences_see_added_and_removed_keys_and_list_lengths():
    assert runformat.differences({"a": 1}, {"b": 1}, ()) == ["a", "b"]
    assert runformat.differences({"a": [1, 2]}, {"a": [1]}, ()) == ["a[1]"]
    assert runformat.differences({"a": True}, {"a": 1}, ()) == ["a"]
    assert runformat.differences({"a": 1}, {"a": 1.0}, ()) == []


def test_differences_ignore_a_dotted_path_and_everything_below_it():
    saved = {"train": {"max_steps": 5, "lr": 1}, "extra": {"x": 1}}
    new = {"train": {"max_steps": 9, "lr": 1}, "extra": {"x": 2}}
    assert runformat.differences(saved, new, ("max_steps", "extra")) == []
    assert runformat.differences(saved, new, ("train.max_steps",)) == ["extra.x"]


def test_resume_ignored_holds_the_settings_that_only_control_trials_and_saving():
    for name in ("started", "uncommitted_changes", "spec", "artifact_root", "max_steps", "step_sleep",
                 "checkpoint_every", "keep_checkpoints", "heartbeat_every_s", "code_version"):
        assert name in runformat.RESUME_IGNORED


# --- Format 2: the split of each part and the items an earlier reading shares ---


def test_format_2_run_with_split_passes():
    assert TEST_RUN["data"]["test"][0]["split"] == "specimens-v1"
    assert runformat.check_run(TEST_RUN) == []
    assert runformat.check_run(changed(TEST_RUN, ("data", "test", 0, "split"), None)) == []


def test_format_2_part_without_split_fails():
    assert runformat.check_run(without(TEST_RUN, ("data", "test", 0, "split"))) == [
        "run.json: data.test[0].split is missing"]
    assert runformat.check_run(without(TRAINING_RUN, ("data", "validation", 0, "split"))) == [
        "run.json: data.validation[0].split is missing"]


def test_format_2_earlier_reading_without_shared_fails():
    problems = runformat.check_run(without(TEST_RUN, ("data", "test", 0, "earlier_readings", 1, "shared")))
    assert problems == ["run.json: data.test[0].earlier_readings[1].shared is missing"]


def test_format_1_run_from_3_42_still_passes():
    run, metrics = format_1("test-run"), format_1("test-metrics")
    assert run["format"] == 1 and "split" not in run["data"]["test"][0]
    assert runformat.check_run(run) == [] and runformat.check_metrics(metrics, run) == []
    training = format_1("training-run")
    assert runformat.check_run(training) == [] and runformat.check_metrics(format_1("training-metrics"), training) == []


def test_format_1_run_with_a_split_fails():
    run = format_1("test-run")
    run["data"]["test"][0]["split"] = "mnist-v1"
    assert runformat.check_run(run) == ["run.json: data.test[0].split is not a field of run.json"]


def test_unknown_format_fails():
    assert runformat.check_run(changed(TEST_RUN, ("format",), 3)) == [
        "run.json: format must be 2, or 1 for a run made before runs named their split, found 3"]


def test_metrics_format_must_match_run():
    problems = runformat.check_metrics(changed(TEST_METRICS, ("format",), 1), TEST_RUN)
    assert problems == ["metrics.json: format must be 2, the format of its run.json, found 1"]
    assert runformat.check_metrics(changed(format_1("test-metrics"), ("format",), 2), format_1("test-run")) == [
        "metrics.json: format must be 1, the format of its run.json, found 2"]

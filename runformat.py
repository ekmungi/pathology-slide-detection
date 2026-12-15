"""The run format: what run.json and metrics.json must hold, the checks on both, and the comparison for a second start.

run.json is written once, before any training or scoring, and says what the run is: its kind, models, data parts,
targets and settings. metrics.json is written at the end, in one shape in every project: a list of results with an
interval each, the confusion matrices and one verdict per target. Each file is described below by a table of its
fields and their types, and one function walks the table, so a missing or wrong field is named by its path, for
example "run.json: data.test[0].fingerprint is missing". A null value is a value and is accepted only where the table
says "?" after the type; a missing field is always a problem, and so is a field the table does not define. The rules
that cross fields (each kind of run reads only its own roles of data, one deciding target, no target in a training
run, the 95% level, one verdict per target for the right model) are checked once the tables pass. Format 2 adds the
split folder of each data part and the number of items each earlier reading shares; a format 1 run, made by Jeeves
3.42, is still checked against its own shapes, and a metrics.json has the format of its run.json. This file uses only
Python's standard library, so `colabtool runcheck` can load the same code that the scripts run.

Reads: nothing; every function works on dicts that the caller loaded.
Writes or returns: a list of problems (empty when the document is right), or the dotted paths that differ between two
documents.
Used by: train.py and run_eval.py before they write a file, `colabtool runcheck` on any run folder, and
tests/test_runformat.py.
"""
from dataclasses import dataclass

FORMAT = 2                                           # the value of the "format" field in both files of a new run
FORMATS = (1, 2)                                     # the formats the checks accept: 1 is a run made by Jeeves 3.42
KINDS = ("training", "test", "evaluation")           # an evaluation is a run of run_eval.py on validation data
RESULTS = ("passed", "failed", "not shown either way")   # the three verdicts of a target
REASONS = ("maximum epochs", "no improvement", "step limit")   # why a training run ended
ROLES = ("training", "validation", "test")           # the roles that data can have in a run
BETTER = ("lower", "higher")                         # which direction of a measure is an improvement
LEVEL = 0.95                                         # the confidence level of every interval, fixed by the format
# How the method of an interval ends when a score that is not a rate showed no spread between two or more units: its
# low and high are then null. intervals.py writes it, and a format 2 run may hold it.
NO_SPREAD = "the units showed no spread"

# Settings that only control trials and saving, plus what changes with every start. A second start under the same
# run number may differ in these and nothing else. The code version is not a field of run.json or config.json: it
# is listed so a caller that adds it to the documents it compares can leave it out.
RESUME_IGNORED = ("started", "uncommitted_changes", "spec", "artifact_root", "max_steps", "step_sleep",
                  "checkpoint_every", "keep_checkpoints", "heartbeat_every_s", "code_version")

_MISSING = object()                                  # marks a key or list position that one document lacks


@dataclass(frozen=True)
class _Maybe:
    """A shape that may also be null, for an object such as `model` that exists only in some runs."""
    shape: object


# A shape is a type name ("str", "int", "number", "bool", "list", "dict", with "?" after it when null is allowed),
# a tuple of the allowed values, a dict (a closed object: every key is required and no other key is allowed), a
# one-item list (a list whose every element has that shape) or a _Maybe. No field of either file is an object keyed
# by names the user chooses: groups, models and datasets are named inside list entries, so every object is closed.
# A part entry names the split folder its items come from (null for a part that comes from none), and an earlier
# reading counts the items it shares with this run's test part (null for a reading listed by hand).
_PART = {"dataset": "str", "part": "str", "split": "str?", "version": "str?", "fingerprint": "str", "items": "int",
         "unit_kind": "str", "units": "int?"}
_EARLIER = {"run": "str?", "date": "str", "recorded_in": "str?", "shared": "int?"}
_TEST_PART = {**_PART, "reading": "int", "earlier_readings": [_EARLIER]}
_MODEL = {"name": "str", "architecture": "str", "run": "str?", "source": "str?", "file": "str?", "sha256": "str?"}
RUN_SHAPE = {
    "format": "int", "project": "str", "task": "str", "experiment": "str", "run": "str", "kind": KINDS,
    "started": "str", "uncommitted_changes": "bool?", "models": [_MODEL],
    "data": {"training": [_PART], "validation": [_PART], "test": [_TEST_PART]},
    "overlap": [{"model": "str", "role": "str", "items": "int?", "units": "int?"}],
    "headline": {"name": "str", "role": ROLES, "group": "str"},
    "confidence_limit": "number", "groups": ["str"],
    "targets": [{"name": "str", "group": "str", "value": "number", "better": BETTER, "decides": "bool"}],
    "cutoffs": [{"model": "str", "group": "str", "value": "number"}],
    "epoch_measures": [{"name": "str", "role": ROLES, "better": BETTER}],
}


def _older(shape, added):
    """Returns a copy of `shape` without the keys in `added` at any depth: the shape of the format before them."""
    if isinstance(shape, dict):
        return {key: _older(inner, added) for key, inner in shape.items() if key not in added}
    if isinstance(shape, list):
        return [_older(shape[0], added)]
    if isinstance(shape, _Maybe):
        return _Maybe(_older(shape.shape, added))
    return shape


# Format 1, written by Jeeves 3.42, had neither the split of a part nor the shared items of an earlier reading.
RUN_SHAPE_1 = _older(RUN_SHAPE, ("split", "shared"))
RUN_SHAPES = {1: RUN_SHAPE_1, 2: RUN_SHAPE}
# low and high are null together when the score rests on fewer than two units: there is then no interval.
_INTERVAL = {"low": "number?", "high": "number?", "level": "number", "method": "str", "counted": "str",
             "number": "int"}
_RESULT = {"name": "str", "value": "number", "role": ROLES, "group": "str", "model": "str", "better": BETTER,
           "interval": _INTERVAL, "lowest": "number?", "highest": "number?", "items": "int", "units": "int?",
           "library": "str", "library_version": "str"}
METRICS_SHAPE = {
    "format": "int", "status": ("finished",), "reason": (None,) + REASONS, "ended": "str", "seconds": "number",
    "steps": "int?", "epochs_completed": "int?",
    "model": _Maybe({"file": "str", "sha256": "str", "epoch": "int"}),
    "results": [_RESULT],
    "confusion": [{"role": ROLES, "model": "str", "labels": ["str"], "counts": [["int"]]}],
    "verdicts": [{"name": "str", "group": "str", "model": "str", "target": "number", "decides": "bool",
                  "result": RESULTS}],
}

_WORDS = {"str": "text", "int": "a whole number", "number": "a number", "bool": "true or false",
          "list": "a list", "dict": "an object"}


def _join(path, key):
    """Appends a key to a dotted path: ("data", "test") gives "data.test"."""
    return f"{path}.{key}" if path else key


def _type_ok(name, value):
    """Tells whether value has the named type; true and false are not whole numbers or numbers."""
    if name == "bool":
        return isinstance(value, bool)
    if name in ("int", "number"):
        return isinstance(value, int if name == "int" else (int, float)) and not isinstance(value, bool)
    return isinstance(value, {"str": str, "list": list, "dict": dict}[name])


def _walk(value, shape, path, label, problems):
    """Checks `value` against `shape` and appends one sentence to `problems` for each field that is wrong.

    `path` is where the value sits ("" for the whole document) and `label` is the file name that starts a sentence.
    """
    where = f"{label}: {path}" if path else f"{label}:"
    if isinstance(shape, _Maybe):
        if value is not None:
            _walk(value, shape.shape, path, label, problems)
    elif isinstance(shape, str):
        nullable = shape.endswith("?")
        if not (value is None and nullable) and not _type_ok(shape.rstrip("?"), value):
            problems.append(f"{where} must be {_WORDS[shape.rstrip('?')]}{' or null' if nullable else ''}, "
                            f"found {value!r}")
    elif isinstance(shape, tuple):
        if value not in shape:
            allowed = ", ".join("null" if option is None else str(option) for option in shape)
            problems.append(f"{where} must be one of: {allowed} (found {value!r})")
    elif isinstance(shape, dict):
        if not isinstance(value, dict):
            problems.append(f"{where} must be an object, found {value!r}")
            return
        for key, inner in shape.items():
            if key not in value:
                problems.append(f"{label}: {_join(path, key)} is missing")
            else:
                _walk(value[key], inner, _join(path, key), label, problems)
        # Every object is closed: a field the format does not define is named, so nothing is added unnoticed.
        problems.extend(f"{label}: {_join(path, key)} is not a field of {label}" for key in value if key not in shape)
    else:
        if not isinstance(value, list):
            problems.append(f"{where} must be a list, found {value!r}")
            return
        for position, element in enumerate(value):
            _walk(element, shape[0], f"{path}[{position}]", label, problems)


def check_run(run):
    """Returns the problems of a run.json document, one sentence for each missing or wrong field (none if right).

    The fields and types are checked first, against the shape of the run's own format (format 2 when the format
    is unknown); the rules across fields follow only when those pass, so one mistake does not produce a list of
    consequences.
    """
    if not isinstance(run, dict):
        return ["run.json: is not an object"]
    problems = []
    _walk(run, RUN_SHAPES.get(run.get("format"), RUN_SHAPE), "", "run.json", problems)
    return problems or _run_rules(run)


def _run_rules(run):
    """Checks the rules that cross the fields of a run.json whose fields and types are already right."""
    problems = []
    kind, data = run["kind"], run["data"]
    names = [model["name"] for model in run["models"]]
    # 1. The format number and the roles of data: only the test script reads test data.
    if run["format"] not in FORMATS:
        problems.append(f"run.json: format must be {FORMAT}, or 1 for a run made before runs named their split, "
                        f"found {run['format']!r}")
    needs, forbids = {"training": ("training", ("test",)), "test": ("test", ("training", "validation")),
                      "evaluation": ("validation", ("training", "test"))}[kind]
    if not data[needs]:
        problems.append(f"run.json: data.{needs} must hold the data in a {kind} run")
    problems.extend(f"run.json: data.{role} must be empty in a {kind} run" for role in forbids if data[role])
    # A part named "test" is test data, read only in a test run where it is counted; a test part is never "validation".
    for role, name in (("training", "test"), ("validation", "test"), ("test", "validation")):
        problems.extend(f"run.json: data.{role}[{position}].part is {name!r}, which names {name} data; it belongs "
                        f"in data.{name} of a {'test' if name == 'test' else 'training or evaluation'} run"
                        for position, part in enumerate(data[role]) if part["part"] == name)
    # 2. Targets: a test run has them, and exactly one decides; the training script never reads a target.
    targets = run["targets"]
    if kind == "test" and not targets:
        problems.append("run.json: targets is empty, but a test run needs targets, one of which decides")
    problems.extend(f"run.json: {table} must be empty in a training run, because the training script never reads "
                    f"a target" for table in ("targets", "cutoffs") if kind == "training" and run[table])
    deciding = sum(1 for target in targets if target["decides"])
    if targets and deciding != 1:
        problems.append(f"run.json: targets: exactly one target must decide the result, found {deciding}")
    # 3. Every target and cut-off points at a group and model that the run names.
    allowed = ("all",) + tuple(run["groups"])
    for table, items in (("targets", targets), ("cutoffs", run["cutoffs"])):
        for position, item in enumerate(items):
            if item["group"] not in allowed:
                problems.append(f"run.json: {table}[{position}].group {item['group']!r} is not 'all' or one of "
                                f"the groups named in groups")
    for position, cutoff in enumerate(run["cutoffs"]):
        if cutoff["model"] not in names:
            problems.append(f"run.json: cutoffs[{position}].model {cutoff['model']!r} is not one of the models")
    # 4. Every run has a model, a tested one says where it comes from, and a reading is one more than the earlier ones.
    if not run["models"]:
        problems.append("run.json: models is empty, but every run trains or scores at least one model")
    for position, model in enumerate(run["models"]):
        if kind == "test" and model["run"] is None and model["source"] is None:
            problems.append(f"run.json: models[{position}] needs a run or a source, and names neither")
    for position, part in enumerate(data["test"]):
        expected = len(part["earlier_readings"]) + 1
        if part["reading"] != expected:
            problems.append(f"run.json: data.test[{position}].reading is {part['reading']}, but "
                            f"{expected - 1} earlier readings are listed, so it must be {expected}")
        # 5. In format 2 an earlier test run shares at least one item, and a reading listed by hand has no item list.
        problems.extend(f"run.json: data.test[{position}].earlier_readings[{number}].shared must be a whole number of "
                        f"at least 1 for an earlier test run and null for a reading listed by hand"
                        for number, earlier in enumerate(part["earlier_readings"])
                        if run["format"] != 1 and not _shared_ok(earlier))
    return problems


def _shared_ok(earlier):
    """True when an earlier reading's `shared` fits its kind: null when listed by hand, at least 1 for a test run."""
    if earlier["run"] is None:
        return earlier["shared"] is None
    return isinstance(earlier["shared"], int) and earlier["shared"] >= 1


def check_metrics(metrics, run):
    """Returns the problems of a metrics.json document, judged against the run.json of the same run.

    Fields and types come first. The rules across fields (reason, kept model, one verdict per target) follow
    when those pass, and only when run.json itself passes `check_run`; otherwise one sentence says so.
    """
    if not isinstance(metrics, dict):
        return ["metrics.json: is not an object"]
    problems = []
    _walk(metrics, METRICS_SHAPE, "", "metrics.json", problems)
    if problems:
        return problems
    if check_run(run):
        return ["metrics.json: not compared with run.json, because run.json has problems; check it first"]
    return _metrics_rules(metrics, run)


def _metrics_rules(metrics, run):
    """Checks the rules that cross the fields of a metrics.json whose fields and types are already right."""
    problems = []
    kind = run["kind"]
    names = [model["name"] for model in run["models"]]
    roles = [role for role in ROLES if run["data"][role]]
    # 1. The format, and how the run ended: only a training run has a reason and a kept model.
    if metrics["format"] != run["format"]:
        problems.append(f"metrics.json: format must be {run['format']}, the format of its run.json, "
                        f"found {metrics['format']!r}")
    if kind == "training":
        if metrics["reason"] is None:
            problems.append(f"metrics.json: reason must be one of: {', '.join(REASONS)} in a training run")
        if metrics["model"] is None:
            problems.append("metrics.json: model must name the kept model in a training run")
        for key in ("steps", "epochs_completed"):
            if metrics[key] is None:
                problems.append(f"metrics.json: {key} must be a whole number in a training run")
    else:
        problems.extend(f"metrics.json: {key} must be null in a {kind} run, which trains nothing"
                        for key in ("reason", "model", "steps", "epochs_completed") if metrics[key] is not None)
    # 2. Each result belongs to a role and a model of the run, at the fixed level; only a mean has a lowest and highest.
    for position, result in enumerate(metrics["results"]):
        interval = result["interval"]
        if interval["level"] != LEVEL:
            problems.append(f"metrics.json: results[{position}].interval.level must be {LEVEL}, the level of every "
                            f"interval, found {interval['level']!r}")
        missing = [end for end in ("low", "high") if interval[end] is None]
        no_spread = run.get("format") != 1 and str(interval["method"]).endswith(NO_SPREAD)
        if missing and (len(missing) == 1 or (interval["number"] >= 2 and not no_spread)):
            problems.append(f"metrics.json: results[{position}].interval: low and high are null together, and only "
                            f"when the score rests on fewer than two units (number is {interval['number']}) or its "
                            f"method ends with '{NO_SPREAD}'")
        if result["role"] not in roles:
            problems.append(f"metrics.json: results[{position}].role {result['role']!r} is not a role this run "
                            f"has data for")
        if result["model"] not in names + ["mean"]:
            problems.append(f"metrics.json: results[{position}].model {result['model']!r} is not one of the "
                            f"models or 'mean'")
        is_mean = result["model"] == "mean"
        for key in ("lowest", "highest"):
            if is_mean != (result[key] is not None):
                needed = "a number for the mean over models" if is_mean else "null for a single model"
                problems.append(f"metrics.json: results[{position}].{key} must be {needed}")
    # 3. One verdict per target.
    problems.extend(_verdict_problems(metrics, run))
    return problems


def _verdict_problems(metrics, run):
    """Checks that each target of run.json has one verdict, agreeing in value and decision, with a result behind it.

    With several models only their mean is judged, and with one model that model. A result without an interval
    (fewer than two units) can only be "not shown either way".
    """
    problems = []
    judged = "mean" if len(run["models"]) > 1 else run["models"][0]["name"]
    wanted = {(target["name"], target["group"]): target for target in run["targets"]}
    results = {(result["name"], result["group"], result["model"]): result for result in metrics["results"]}
    seen = set()
    for position, verdict in enumerate(metrics["verdicts"]):
        key = (verdict["name"], verdict["group"])
        target = wanted.get(key)
        where = f"metrics.json: verdicts[{position}]"
        if target is None or key in seen:
            reason = "which run.json does not have" if target is None else "which already has a verdict"
            problems.append(f"{where} names target {key[0]} ({key[1]}), {reason}")
            continue
        seen.add(key)
        if verdict["model"] != judged:
            problems.append(f"{where}.model is {verdict['model']!r}, but this run judges {judged!r}: the mean when "
                            f"it has several models, else its one model")
        if verdict["target"] != target["value"] or verdict["decides"] != target["decides"]:
            problems.append(f"{where} differs from the target in run.json in its value or in whether it decides")
        result = results.get(key + (verdict["model"],))
        if result is None:
            problems.append(f"{where} has no matching entry in results")
        elif result["interval"]["low"] is None and verdict["result"] != RESULTS[2]:
            problems.append(f"{where}.result must be '{RESULTS[2]}', because its result has no interval")
    for name, group in wanted:
        if (name, group) not in seen:
            problems.append(f"metrics.json: verdicts has none for target {name} ({group})")
    if wanted and sum(1 for verdict in metrics["verdicts"] if verdict["decides"]) != 1:
        problems.append("metrics.json: verdicts: exactly one verdict must decide")
    return problems


def _dotted(trail):
    """Writes a trail of keys and list positions as a dotted path: ("data", "training", 0) gives data.training[0]."""
    text = ""
    for part in trail:
        text += f"[{part}]" if isinstance(part, int) else (f".{part}" if text else part)
    return text


def _is_ignored(trail, ignore):
    """Tells whether a trail is named by `ignore`: a key anywhere in it, or a dotted path that begins it."""
    keys = [part for part in trail if isinstance(part, str)]
    return any(entry in keys or any(_dotted(trail[:end]) == entry for end in range(1, len(trail) + 1))
               for entry in ignore)


def _same(saved, new):
    """Tells whether two leaves are equal; true is not equal to 1, but 1 equals 1.0."""
    return isinstance(saved, bool) == isinstance(new, bool) and saved == new


def _compare(saved, new, trail, ignore, found):
    """Adds the dotted path of every leaf under `trail` that differs between saved and new to `found`."""
    if _is_ignored(trail, ignore):
        return
    if isinstance(saved, dict) and isinstance(new, dict):
        for key in set(saved) | set(new):
            _compare(saved.get(key, _MISSING), new.get(key, _MISSING), trail + (key,), ignore, found)
    elif isinstance(saved, (list, tuple)) and isinstance(new, (list, tuple)):
        for position in range(max(len(saved), len(new))):
            _compare(saved[position] if position < len(saved) else _MISSING,
                     new[position] if position < len(new) else _MISSING, trail + (position,), ignore, found)
    elif saved is _MISSING or new is _MISSING or not _same(saved, new):
        found.add(_dotted(trail) or "(whole document)")


def differences(saved, new, ignore):
    """Returns the sorted dotted paths at which `saved` and `new` differ, for the check on a second start.

    Dicts and lists are compared leaf by leaf, so the path names the setting, for example
    "data.training[0].fingerprint". A key or list position that only one side has differs. `ignore` lists the
    keys that may change (see RESUME_IGNORED); an entry matches a key at any depth, or a dotted path from the top,
    and everything below it.
    """
    found = set()
    _compare(saved, new, (), tuple(ignore), found)
    return sorted(found)

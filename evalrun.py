"""What the test script knows before it opens any data: the checked settings, the models, the readings and run.json.

The [evaluate] table says role = "test" or "validation". A test run names, before it starts, each model with its
file and checksum, the groups that get a score of their own, the targets (one of which decides) and the detection
cut-offs (an empty list when the task has none). Every reading of a test part is counted here, from the readings
listed by hand and the earlier test runs below experiments/, and the items are compared with each model's training
run. This file imports no torch and no scoring library, so the refusals work without them.

Reads: the settings file's [experiment] and [evaluate] tables, the model files (for their checksums), the readings
listed by hand, the run.json files below experiments/ and each model's items.jsonl.
Writes or returns: the checked [evaluate] table, the run.json of a test or evaluation run, and one verdict per
target; refusals as SystemExit naming the key, the model, the entry or a part described in another role than the
table's.
Used by: run_eval.py, and tests/test_run_eval.py.
"""
import math
import re
from pathlib import Path

import paths
import rundata
import runformat
import runstart

ROLES = ("test", "validation")
CONFIDENCE_LIMIT = 0.01    # predictions below it are not saved, unless the settings say otherwise
MODEL_RUN = re.compile(r"^([a-z0-9][a-z0-9-]*/)?exp-\d{3}/run-\d{3}$")   # [<target>/]exp-NNN/run-NNN
TARGET_KEYS = ("name", "group", "value", "better", "decides")


def _need(table, key, kinds, where):
    """Returns table[key] when it has one of the given types; refuses a missing or wrong value, naming the key."""
    value = table.get(key) if isinstance(table, dict) else None
    if value is None:
        raise SystemExit(f"{where} has no {key}. See the settings of a test run in specs/exp-002_test-run.toml.")
    if isinstance(value, bool) != (bool in kinds) or not isinstance(value, kinds):
        raise SystemExit(f"{where}: {key} = {value!r} has the wrong type.")
    return value


def read_table(spec):
    """Returns (task, the [evaluate] table with its optional keys filled in) after checking both by the role.

    Raises SystemExit naming the key when [experiment] has no task, [evaluate] has no role (as in the older shape
    with model and eval_split), or a model, data entry (its dataset, split and part), target or cut-off lacks a key.
    With role = "validation", targets and cutoffs are optional.
    """
    # 1. The task and the role, which decides the rest of the shape
    task = _need(spec.get("experiment", {}), "task", (str,), "[experiment]")
    table = spec.get("evaluate")
    if not isinstance(table, dict):
        raise SystemExit("The settings file has no [evaluate] table; check it with `colabtool speccheck`.")
    if "role" not in table:
        raise SystemExit('[evaluate] has no role. Write role = "test" or "validation", with the tables data, models '
                         'and targets; the older shape (model, eval_split, target) is not read by this script.')
    role = table["role"]
    if role not in ROLES:
        raise SystemExit(f'[evaluate] role = {role!r} must be "test" or "validation".')
    # 2. The headline, the data and the models
    _need(table, "metric", (str,), "[evaluate]")
    for number, entry in enumerate(_need(table, "data", (list,), "[evaluate]"), start=1):
        for key in ("dataset", "split", "part"):
            _need(entry, key, (str,), f"[[evaluate.data]] entry {number}")
    for number, model in enumerate(_need(table, "models", (list,), "[evaluate]"), start=1):
        _check_model(model, number)
    # 3. Targets and cut-offs: required in a test run, optional for validation data
    filled = {"groups": [], "confidence_limit": CONFIDENCE_LIMIT, "seed": 0, "targets": [], "cutoffs": [], **table}
    if role == "test":
        if not _need(table, "targets", (list,), "[evaluate]"):
            raise SystemExit("[evaluate] lists no targets; a test run names them before it starts, and one decides.")
        _need(table, "cutoffs", (list,), "[evaluate]")
    for number, target in enumerate(filled["targets"], start=1):
        for key in TARGET_KEYS:
            if not isinstance(target, dict) or key not in target:
                raise SystemExit(f"[[evaluate.targets]] entry {number} has no {key}.")
    return task, filled


def _check_model(model, number):
    """Refuses a model entry without a plain name, an architecture, a run or source, or with an unsafe file path."""
    where = f"[[evaluate.models]] entry {number}"
    name = _need(model, "name", (str,), where)
    if not paths.PLAIN_NAME.match(name):
        raise SystemExit(f"{where}: name {name!r} must be one plain name, because it becomes part of a file name.")
    _need(model, "architecture", (str,), where)
    if (model.get("run") is None) == (model.get("source") is None):
        raise SystemExit(f"{where} ({name}) needs either run (a training run of this project) or source (where a "
                         f"model from elsewhere comes from), and exactly one of them.")
    if model.get("run") is not None and not MODEL_RUN.match(str(model["run"])):
        raise SystemExit(f"{where} ({name}): run {model['run']!r} must look like exp-NNN/run-NNN.")
    file = model.get("file")
    if model.get("run") is not None and file is None:
        raise SystemExit(f"{where} ({name}) names a training run, so it needs the file of the kept model.")
    if file is not None:
        if Path(file).is_absolute() or ".." in Path(file).parts:
            raise SystemExit(f"{where} ({name}): file must be a path inside the run or artifacts folder.")
        _need(model, "sha256", (str,), where)


def model_folder(model, root):
    """Returns the folder that holds a model's file: its training run's folder, or the artifacts folder."""
    return paths.experiments_dir(root) / model["run"] if model.get("run") else Path(root)


def check_models(models, root):
    """Refuses a model whose file is missing or has another checksum than the settings say."""
    for model in models:
        if model.get("file") is None:
            continue  # a model that a library downloads by itself, named by its exact version in source
        path = model_folder(model, root) / model["file"]
        if not path.is_file():
            raise SystemExit(f"The file of model {model['name']} is missing from {model.get('run') or 'the artifacts folder'}.")
        found = runstart.sha256_of(path)
        if found != model["sha256"]:
            raise SystemExit(f"The file of model {model['name']} has the checksum {found}, but the settings say "
                             f"{model['sha256']}. Test the file the settings name, or correct the settings.")


def check_roles(parts, role):
    """Refuses a part that the project's describe gives another role than the [evaluate] table's role.

    Test data is read only in a test run, where the reading is counted, and a test run reads nothing else. A part
    described as test data in a validation run would otherwise be read without being counted.
    """
    for part in parts:
        if part.role != role:
            raise SystemExit(f'[evaluate] role = "{role}", but evaluation.py describes the part {part.part!r} of '
                             f"dataset {part.dataset!r} as {part.role} data. A part is read only in its own role, so "
                             f"test data is read only in a test run, where the reading is counted.")


def test_entries(parts, root, hand):
    """Returns the run.json entries of the test parts, each with its reading count and the earlier readings.

    The earlier readings are those listed by hand for the same dataset, whatever their part (with run and shared null),
    then the earlier test runs below experiments/ that read at least one of the part's items, oldest first, each with
    the number of items it shares, whatever its split or part name.
    """
    entries = []
    for part in parts:
        by_hand = rundata.hand_readings_for(hand, part.dataset)
        runs = rundata.earlier_readings(paths.experiments_dir(root), part.dataset, [key for key, _ in part.items])
        entries.append({**part.entry(), "reading": len(by_hand) + len(runs) + 1, "earlier_readings": by_hand + runs})
    return entries


def overlap(models, parts, root):
    """Returns the overlap entries: for each model, the items and units its training run shares with this run's items.

    A model from elsewhere, or a training run without items.jsonl, has unknown training items, so both numbers are null.
    """
    mine = tuple(pair for part in parts for pair in part.items)
    entries = []
    for model in models:
        path = model_folder(model, root) / "items.jsonl" if model.get("run") else None
        known = rundata.read_items(path) if path is not None and path.is_file() else None
        for role in ("training", "validation"):
            numbers = {"items": None, "units": None} if known is None else rundata.overlap(mine, rundata.role_items(known, role))
            entries.append({"model": model["name"], "role": role, **numbers})
    return entries


def build_run(*, task, table, args, parts, entries, overlaps, started, uncommitted):
    """Returns the run.json of a test run (role "test") or an evaluation run (role "validation")."""
    role = table["role"]
    models = [{key: model.get(key) for key in ("name", "architecture", "run", "source", "file", "sha256")}
              for model in table["models"]]
    data = {"training": [], "validation": [], "test": []}
    data[role] = entries if role == "test" else [part.entry() for part in parts]
    return {
        "format": runformat.FORMAT, "project": paths.PROJECT, "task": task, "experiment": args.exp, "run": args.run_id,
        "kind": "test" if role == "test" else "evaluation", "started": started, "uncommitted_changes": uncommitted,
        "models": models, "data": data, "overlap": overlaps,
        "headline": {"name": table["metric"], "role": role, "group": "all"},
        "confidence_limit": table["confidence_limit"], "groups": list(table["groups"]),
        "targets": [{key: target[key] for key in TARGET_KEYS} for target in table["targets"]],
        "cutoffs": list(table["cutoffs"]), "epoch_measures": [],
    }


def verdicts(run, results):
    """Returns one verdict per target: the mean over the models when there are several, else the one model.

    A score without an interval (low and high None, because it rests on fewer than two units) gives "not shown either
    way". Raises ValueError when a target has no result to compare, or an end of its interval is not a finite number,
    which makes the run a failed one.
    """
    if not run["targets"]:
        return []
    from intervals import verdict  # SciPy is needed only when there is something to judge

    model = "mean" if len(run["models"]) > 1 else run["models"][0]["name"]
    role = run["headline"]["role"]
    found = {(r["name"], r["group"], r["model"]): r for r in results if r["role"] == role}
    judged = []
    for target in run["targets"]:
        result = found.get((target["name"], target["group"], model))
        ends = [] if result is None else [result["interval"][end] for end in ("low", "high")]
        if result is None or not all(end is None or math.isfinite(end) for end in ends):
            raise ValueError(f"no score with an interval for target {target['name']} ({target['group']}) of {model}")
        judged.append({"name": target["name"], "group": target["group"], "model": model, "target": target["value"],
                       "decides": target["decides"],
                       "result": verdict(result["interval"]["low"], result["interval"]["high"], target["value"],
                                         target["better"])})
    return judged

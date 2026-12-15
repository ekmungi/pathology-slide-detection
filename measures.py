"""The measures a research project agreed: measures.toml at the root of its repository, checked, and copied for readers.

The file states how a result is judged, in two layers for each task: the standard measures of the technology, which
are compared with published work, and the measures of the use, which say what people need from the output, with one
sentence that links the two. Exactly one measure of each task is the gate, which decides the single test reading.
The copy for readers, measures.json in the artifacts folder, holds the same content as JSON, with a fingerprint of
the whole file and one of each task, so that a reader can tell under which version of the measures a card was
written. This file imports only Python's standard library, so the scripts on Colab and colabtool on this computer
use the same check.

Reads: measures.toml, a path given by the caller.
Writes or returns: the checked document, its errors and warnings, the fingerprints, the copy for readers, and the
differences between a test run's targets and the agreed measures; it writes no file.
Used by: rungate.py (the check before a run, called by train.py and run_eval.py), expcard.py (the text rule),
and colabtool on this computer (colabtool measures and colabtool card write).
"""
import copy
import hashlib
import json
import math
import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:     # Python 3.10 has no TOML reader; the check of a read document still works there
    tomllib = None

FILE_NAME = "measures.toml"     # at the root of the research repository, beside the settings files
COPY_NAME = "measures.json"     # at the top of the artifacts folder, where the viewers read it
FORMAT = 1
KINDS = ("classification", "detection", "segmentation", "regression", "other")
LAYERS = ("technology", "use")
BETTER = ("higher", "lower")
TOP_KEYS = {"format", "agreed", "task"}
TASK_KEYS = {"name", "target", "kind", "gate", "link", "measure", "class_group"}
MEASURE_KEYS = {"name", "group", "layer", "better", "target", "compared_with", "meaning"}
GATE_KEYS = {"measure", "group"}
GROUP_KEYS = {"name", "classes"}
TOLERANCE = 1e-9                # two target values closer than this are the same value
# A vault record number, as colabtool's lint finds it in a repository; no file that leaves the vault holds one.
RECORD_NUMBER = re.compile(r"(?<![A-Za-z0-9_])(?:R|F|DEC|ISS|SPEC|P|T)-\d{3}(?!\d)(?:_[A-Za-z0-9]+)?", re.ASCII)
TARGET = re.compile(r"^[a-z0-9][a-z0-9-]*$")   # a target level is one lowercase folder name
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class MeasuresError(ValueError):
    """The measures file cannot be read as TOML."""


def read(path):
    """Returns the TOML document of a measures file; raises MeasuresError naming the file when it cannot be read."""
    if tomllib is None:
        raise MeasuresError(f"{Path(path).name} cannot be read: reading TOML needs Python 3.11 or later")
    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as problem:
        raise MeasuresError(f"{Path(path).name} cannot be read: {problem}") from problem


def text_problems(value, where):
    """Returns a problem for each text inside `value` that holds a vault record number or a wikilink."""
    if isinstance(value, dict):
        return [p for key, item in value.items() for p in text_problems(item, f"{where}.{key}")]
    if isinstance(value, list):
        return [p for index, item in enumerate(value) for p in text_problems(item, f"{where}[{index}]")]
    if isinstance(value, str) and (RECORD_NUMBER.search(value) or "[[" in value):
        return [f"{where} holds a vault record number or a link into the vault; name the problem in plain words"]
    return []


def _is_number(value):
    """Returns True for an int or a float that is finite, and False for a bool, which Python counts as an int."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _text(value):
    """Returns True for a text that holds more than spaces."""
    return isinstance(value, str) and bool(value.strip())


def _measure_problems(measure, where):
    """Returns the problems of one [[task.measure]] table."""
    if not isinstance(measure, dict):
        return [f"{where} is not a table"]
    found = [f"{where} has the unknown key '{key}'" for key in sorted(set(measure) - MEASURE_KEYS)]
    found += [f"{where}.{key} is missing or empty" for key in ("name", "group", "meaning") if not _text(measure.get(key))]
    if measure.get("layer") not in LAYERS:
        found.append(f"{where}.layer must be one of {', '.join(LAYERS)}")
    if measure.get("better") not in BETTER:
        found.append(f"{where}.better must be one of {', '.join(BETTER)}")
    if "target" in measure and not _is_number(measure["target"]):
        found.append(f"{where}.target must be a number; leave it out for a measure that is compared and not gated")
    if measure.get("layer") == "technology" and not _text(measure.get("compared_with")):
        found.append(f"{where}.compared_with is missing: a technology measure names the published result it is "
                     f"compared with, and its source")
    return found


def _gate_problems(task, where):
    """Returns the problems of a task's gate: it names one measure of the task by name and group, with a target."""
    gate = task.get("gate")
    if not isinstance(gate, dict) or not _text(gate.get("measure")) or not _text(gate.get("group")):
        return [f"{where}.gate must be {{ measure = ..., group = ... }}"]
    if set(gate) - GATE_KEYS:
        return [f"{where}.gate has the unknown key '{key}'" for key in sorted(set(gate) - GATE_KEYS)]
    named = [m for m in task.get("measure", []) if isinstance(m, dict)
             and (m.get("name"), m.get("group")) == (gate["measure"], gate["group"])]
    if not named:
        return [f"{where}.gate names {gate['measure']} ({gate['group']}), which is not a measure of the task"]
    return [] if "target" in named[0] else [f"{where}.gate names a measure without a target"]


def _task_problems(task, where):
    """Returns the problems of one [[task]] table, its measures and its class groups included."""
    if not isinstance(task, dict):
        return [f"{where} is not a table"]
    found = [f"{where} has the unknown key '{key}'" for key in sorted(set(task) - TASK_KEYS)]
    found += [f"{where}.{key} is missing or empty" for key in ("name", "link") if not _text(task.get(key))]
    if not isinstance(task.get("target"), str) or not (task["target"] == "" or TARGET.match(task["target"])):
        found.append(f"{where}.target must be \"\" or a target folder name of lowercase letters, digits and hyphens")
    if task.get("kind") not in KINDS:
        found.append(f"{where}.kind must be one of {', '.join(KINDS)}")
    measures = task.get("measure")
    if not isinstance(measures, list) or not measures:
        return found + [f"{where} lists no [[task.measure]]"]
    for index, measure in enumerate(measures):
        found += _measure_problems(measure, f"{where}.measure[{index}]")
    pairs = [(m.get("name"), m.get("group")) for m in measures if isinstance(m, dict)]
    twice = sorted({p for p in pairs if pairs.count(p) > 1}, key=str)
    found += [f"{where} lists {name} ({group}) twice" for name, group in twice]
    if not any(isinstance(m, dict) and m.get("layer") == "technology" for m in measures):
        found.append(f"{where} has no technology measure; the standard measures of the task are always measured")
    for index, group in enumerate(task.get("class_group", [])):
        if isinstance(group, dict):
            extra = sorted(set(group) - GROUP_KEYS)
            found += [f"{where}.class_group[{index}] has the unknown key '{key}'" for key in extra]
        if not isinstance(group, dict) or not _text(group.get("name")) or not isinstance(group.get("classes"), list) \
                or not group["classes"] or not all(_text(c) for c in group["classes"]):
            found.append(f"{where}.class_group[{index}] must have a name and a list of class names")
    return found + _gate_problems(task, where)


def problems(document):
    """Returns every error of a measures document, each naming the place it was found; an empty list means valid."""
    found = [f"the file has the unknown key '{key}'" for key in sorted(set(document) - TOP_KEYS)]
    if document.get("format") != FORMAT or isinstance(document.get("format"), bool):
        found.append(f"format must be {FORMAT}")
    if not isinstance(document.get("agreed"), str) or not DATE.match(document["agreed"]):
        found.append('agreed must be the date the measures were agreed, written "YYYY-MM-DD" in quotes')
    tasks = document.get("task")
    if not isinstance(tasks, list) or not tasks:
        return found + ["the file lists no [[task]]"]
    for index, task in enumerate(tasks):
        found += _task_problems(task, f"task[{index}]")
    keys = [(t.get("name"), t.get("target")) for t in tasks if isinstance(t, dict)]
    twice = sorted({k for k in keys if keys.count(k) > 1}, key=str)
    found += [f"the task {name!r} with target {target!r} is listed twice" for name, target in twice]
    try:
        json.dumps(document)
    except (TypeError, ValueError):
        found.append("the file holds a value that is not text, a number, true or false, a list or a table, such as "
                     "a date written without quotes")
    return found + text_problems(document, "the file")


def warnings(document):
    """Returns what a person should look at although the file is valid: a task without a measure of the use."""
    return [f"the task {t.get('name')!r} has no measure of the use; a task whose output serves people needs one"
            for t in document.get("task", []) if isinstance(t, dict)
            and not any(isinstance(m, dict) and m.get("layer") == "use" for m in t.get("measure", []))]


def fingerprint(value):
    """Returns the SHA-256 of a value's fixed JSON form: sorted keys, no spaces, UTF-8 text without escapes."""
    fixed = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(fixed.encode("utf-8")).hexdigest()


def copy_for_readers(document):
    """Returns the content of measures.json: the document with its fingerprint, and each task with its own."""
    plain = copy.deepcopy(document)
    tasks = [{**task, "fingerprint": fingerprint(task)} for task in plain["task"]]
    return {**plain, "fingerprint": fingerprint(plain), "task": tasks}


def find_task(document, name, target):
    """Returns the task of the given name and target level ("" for none), or None."""
    return next((t for t in document.get("task", []) if isinstance(t, dict)
                 and (t.get("name"), t.get("target")) == (name, target or "")), None)


def target_differences(task, targets):
    """Returns how a test run's [[evaluate.targets]] differ from the agreed measures of its task.

    Each target must be a measure of the task that has a target, with the same name, group, value and direction,
    and the target marked `decides` must be the task's gate. A measure that the settings leave out is no difference.
    """
    found, agreed = [], {(m["name"], m["group"]): m for m in task["measure"]}
    for target in targets:
        key, shown = (target.get("name"), target.get("group")), f"{target.get('name')} ({target.get('group')})"
        measure = agreed.get(key)
        if measure is None or "target" not in measure:
            found.append(f"the target {shown} is not an agreed measure with a target")
            continue
        value = target.get("value")
        if not _is_number(value) or not math.isclose(value, measure["target"], rel_tol=0, abs_tol=TOLERANCE):
            found.append(f"the target {shown} is {target.get('value')}, and the agreed target is {measure['target']}")
        if target.get("better") != measure["better"]:
            found.append(f"the target {shown} counts {target.get('better')} as better, and the agreed measure "
                         f"counts {measure['better']}")
    gate = (task["gate"]["measure"], task["gate"]["group"])
    deciding = [(t.get("name"), t.get("group")) for t in targets if t.get("decides")]
    if deciding != [gate]:
        found.append(f"the target that decides must be the gate, {gate[0]} ({gate[1]})")
    return found

"""A stand-in evaluation module, settings files and trained-model folders for the tests of the test script.

The stand-in plays the project's evaluation.py on invented data parts, so no image, model or graphics card is needed.
Its score is a share of right answers with a fixed interval, written by hand, so the tests that only check the script
need neither scikit-learn nor SciPy.

Reads: nothing.
Writes or returns: StandIn objects; the text of a settings file (TOML) of a test or validation run; a training run
folder holding model files and items.jsonl, with the [[evaluate.models]] entries that name them.
Used by: tests/test_run_eval.py.
"""
import hashlib
import json

import paths
import rundata


def plates(count=24, units=6, prefix="img"):
    """Returns invented items (item id, unit id, truth, groups): image file names, plates, labels 0 and 1."""
    return [(f"{prefix}_{n:04d}.png", f"plate-{n % units}", n % 2, ["dark"] if n % 3 == 0 else []) for n in range(count)]


class StandIn:
    """Plays evaluation.py on invented data.

    `data` maps (dataset, part) to a list of items (item id, unit id or None, truth, groups). `answers` maps a model
    name to a function (position, truth) -> answer; a model without one is always right. The first `fail` calls of
    score raise, as a scoring library that runs out of memory would.
    """

    def __init__(self, data, answers=None, fail=0, unit_kind="plate"):
        """Keeps the invented data, the answers of each model and the number of score calls that fail."""
        self.data, self.answers, self.fail, self.unit_kind = data, answers or {}, fail, unit_kind
        self.scored, self.loaded = 0, []

    def describe(self, table, root):
        """Returns one rundata.Part per entry of the table's data, from the invented items alone."""
        found = []
        for entry in table["data"]:
            items = self.data[(entry["dataset"], entry["part"])]
            pairs = tuple((rundata.item_key(entry["dataset"], item),
                           None if unit is None else rundata.unit_key(entry["dataset"], unit))
                          for item, unit, _, _ in items)
            kind = self.unit_kind if all(unit is not None for _, unit in pairs) else "cannot be identified"
            found.append(rundata.Part(entry["dataset"], entry["part"], table["role"], pairs, kind, None, entry["split"]))
        return found

    def load_model(self, entry, folder, device):
        """Returns the model's name as the model, and remembers which folder it came from."""
        self.loaded.append((entry["name"], folder))
        return entry["name"]

    def predict(self, table, model, part, progress, *, root=None):
        """Returns one row per item, sorted by key, with the model's one answer at confidence 0.9."""
        answer = self.answers.get(model, lambda position, truth: truth)
        rows = []
        for position, (item, unit, truth, groups) in enumerate(self.data[(part.dataset, part.part)]):
            rows.append({"item": rundata.item_key(part.dataset, item),
                         "unit": None if unit is None else rundata.unit_key(part.dataset, unit),
                         "groups": [group for group in groups if group in table.get("groups", [])], "truth": truth,
                         "predictions": [{"label": answer(position, truth), "confidence": 0.9}]})
        progress(len(rows), len(rows))
        return sorted(rows, key=lambda row: row["item"])

    def score(self, table, rows_by_model, part):
        """Returns the accuracy of each model for all items and each group, the mean over several, and no matrix."""
        self.scored += 1
        if self.scored <= self.fail:
            raise RuntimeError("the scoring library ran out of memory")
        results = []
        for group in ["all"] + list(table.get("groups", [])):
            values = {}
            for name, rows in rows_by_model.items():
                chosen = [row for row in rows if group == "all" or group in row["groups"]]
                right = sum(1 for row in chosen if row["predictions"][0]["label"] == row["truth"])
                values[name] = right / len(chosen)
                results.append(result(group, name, values[name], len(chosen), part))
            if len(values) > 1:
                mean = sum(values.values()) / len(values)
                results.append(result(group, "mean", mean, len(chosen), part, min(values.values()), max(values.values())))
        return {"results": results, "confusion": []}


def result(group, model, value, items, part, lowest=None, highest=None):
    """Returns one accuracy result in the shape of metrics.json, with an interval of 0.05 on each side."""
    return {"name": "accuracy", "value": value, "role": part.role, "group": group, "model": model, "better": "higher",
            "interval": {"low": value - 0.05, "high": value + 0.05, "level": 0.95, "method": "fixed for a test",
                         "counted": part.unit_kind, "number": items},
            "lowest": lowest, "highest": highest, "items": items, "units": None, "library": "own code",
            "library_version": "test"}


def _value(value):
    """Writes a Python value as TOML: text, numbers, true/false and lists as JSON writes them, a dict inline."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key} = {_value(inner)}" for key, inner in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_value(inner) for inner in value) + "]"
    return json.dumps(value)


def settings(models, *, role="test", data=(("plates", "test"),), groups=(), targets=None, cutoffs=(),
             task="plate counting", seed=0):
    """Returns the text of a settings file for run_eval.py; role=None or task=None leaves that key out.

    Each data entry names the split "<dataset>-v1"; the stand-in does not read a split folder.
    """
    lines = ["[experiment]", 'id = "exp-002"', 'pipeline = "evaluate"']
    lines += [f"task = {_value(task)}"] if task else []
    lines += ["", "[evaluate]"] + ([f"role = {_value(role)}"] if role else [])
    lines += ['metric = "accuracy"', f"groups = {_value(list(groups))}", "confidence_limit = 0.01", f"seed = {seed}",
              f"cutoffs = {_value(list(cutoffs))}"]
    for dataset, part in data:
        lines += ["", "[[evaluate.data]]", f"dataset = {_value(dataset)}", f'split = "{dataset}-v1"',
                  f"part = {_value(part)}"]
    for model in models:
        lines += ["", "[[evaluate.models]]"] + [f"{key} = {_value(value)}" for key, value in model.items()]
    default = [{"name": "accuracy", "group": "all", "value": 0.5, "better": "higher", "decides": True}]
    for target in (default if targets is None else targets):
        lines += ["", "[[evaluate.targets]]"] + [f"{key} = {_value(value)}" for key, value in target.items()]
    return "\n".join(lines) + "\n"


def trained_model(root, name="net-1", run="exp-001/run-001", training=(), validation=(), dataset="plates"):
    """Writes a training run folder with the model file <name>.pt and items.jsonl, and returns the model's entry.

    `training` and `validation` are item ids of `dataset`; their units are left unknown.
    """
    folder = paths.experiments_dir(root) / run
    folder.mkdir(parents=True, exist_ok=True)
    weights = f"weights of {name}".encode("utf-8")
    (folder / f"{name}.pt").write_bytes(weights)
    parts = [rundata.Part(dataset, part, role, tuple((rundata.item_key(dataset, item), None) for item in items),
                          "cannot be identified", None)
             for part, role, items in (("train", "training", training), ("validation", "validation", validation))]
    rundata.write_items(folder / "items.jsonl", parts)
    return {"name": name, "architecture": "mlp", "run": run, "file": f"{name}.pt",
            "sha256": hashlib.sha256(weights).hexdigest()}

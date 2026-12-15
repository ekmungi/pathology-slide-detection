"""Experiment cards for tests, so that a test which starts a run through main() has the card a real run needs.

Reads: only its arguments.
Writes or returns: a valid card as a dict, and card.json written into an experiment folder.
Used by: test_rungate.py, test_run_eval.py, test_train_format.py and test_train_split.py.
"""
import json
from pathlib import Path

import expcard
import paths


def card(experiment="exp-001", task="digit recognition", **changes):
    """Returns a valid quick card for the experiment and task, with the given fields changed."""
    base = {"format": 1, "project": paths.PROJECT, "task": task, "experiment": experiment, "mode": "quick",
            "purpose": "first result", "problem": "We want a first accuracy for the digits.",
            "hypothesis": "A small network reads most digits correctly.", "change": "A small network trained once",
            "expected": {"measure": "accuracy", "group": "all", "role": "validation", "from": None, "to": 0.95},
            "pass_mark": None, "agreed": {"by": "Claude", "date": "2026-12-12"}, "deck": None,
            "measures_fingerprint": None, "written": "2026-12-12T09:00:00+00:00", "outcome": None}
    return {**base, **changes}


def test_reading(experiment="exp-002", task="digit recognition", **changes):
    """Returns a valid card of a test reading in the systematic mode, with the given fields changed."""
    systematic = {"mode": "systematic", "purpose": "test reading", "change": None,
                  "expected": {"measure": "accuracy", "group": "all", "role": "test", "from": None, "to": 0.98},
                  "pass_mark": {"measure": "accuracy", "group": "all", "value": 0.98, "better": "higher"}}
    return card(experiment, task, **{**systematic, **changes})


def write(root, value, target=None):
    """Writes the card into <root>/experiments[/<target>]/<its experiment>/card.json and returns the path."""
    folder = paths.exp_dir(value["experiment"], root, target=target)
    folder.mkdir(parents=True, exist_ok=True)
    path = Path(folder) / expcard.FILE_NAME
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return path

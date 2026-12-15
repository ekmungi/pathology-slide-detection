"""The run.json and metrics.json examples of the run format, as Python dicts, for the tests that check the checks.

Reads: nothing.
Writes or returns: TEST_RUN, TRAINING_RUN, TEST_METRICS and TRAINING_METRICS, plain dicts that the tests copy before
changing. The shortened checksums ("80c61c9c...") are ordinary strings. The test run names all three networks of the
virus test, of which the written example shows the first, so its verdicts judge the mean over the models. The test
metrics example adds the result and verdict of the whole set that the written example leaves out, because every target
needs one verdict.
Used by: tests/test_runformat.py.
"""
import copy

TEST_RUN = {
    "format": 2,
    "project": "example-project",
    "task": "virus detection",
    "experiment": "exp-003",
    "run": "run-001",
    "kind": "test",
    "started": "2026-12-12T10:02:11+00:00",
    "uncommitted_changes": False,
    "models": [
        {"name": "net-1", "architecture": "unet_resnet34", "run": "exp-002/run-001", "source": None,
         "file": "final.pt", "sha256": "80c61c9c..."},
        {"name": "net-2", "architecture": "unet_resnet34", "run": "exp-002/run-002", "source": None,
         "file": "final.pt", "sha256": "4b2d07e1..."},
        {"name": "net-3", "architecture": "unet_resnet34", "run": "exp-002/run-003", "source": None,
         "file": "final.pt", "sha256": "e93a5f10..."},
    ],
    "data": {
        "training": [],
        "validation": [],
        "test": [
            {"dataset": "virus-particles", "part": "test", "split": "specimens-v1", "version": "5f1c...",
             "fingerprint": "a90b...", "items": 870, "unit_kind": "micrograph", "units": 38, "reading": 3,
             "earlier_readings": [
                 {"run": None, "date": "2026-12-07", "recorded_in": "experiment log of 7 December 2026",
                  "shared": None},
                 {"run": "exp-001/run-004", "date": "2026-12-11", "recorded_in": None, "shared": 600},
             ]},
        ],
    },
    "overlap": [
        {"model": "net-1", "role": "training", "items": 0, "units": 0},
        {"model": "net-1", "role": "validation", "items": 0, "units": 0},
    ],
    "headline": {"name": "map50", "role": "test", "group": "all"},
    "confidence_limit": 0.01,
    "groups": ["adenovirus", "norovirus", "papillomavirus", "rotavirus"],
    "targets": [
        {"name": "map50", "group": "all", "value": 87.73, "better": "higher", "decides": True},
        {"name": "map50", "group": "adenovirus", "value": 80.25, "better": "higher", "decides": False},
    ],
    "cutoffs": [{"model": "net-1", "group": "adenovirus", "value": 0.818}],
    "epoch_measures": [],
}

TRAINING_RUN = {
    **copy.deepcopy(TEST_RUN),
    "experiment": "exp-002",
    "kind": "training",
    "models": [{"name": "model", "architecture": "cnn", "run": None, "source": None, "file": None, "sha256": None}],
    "data": {
        "training": [{"dataset": "MNIST", "part": "train", "split": "mnist-v1", "version": "77ab...",
                      "fingerprint": "03de...", "items": 55000, "unit_kind": "cannot be identified", "units": None}],
        "validation": [{"dataset": "MNIST", "part": "validation", "split": "mnist-v1", "version": "77ab...",
                        "fingerprint": "c5f1...", "items": 5000, "unit_kind": "cannot be identified", "units": None}],
        "test": [],
    },
    "overlap": [{"model": "model", "role": "training and validation", "items": 0, "units": None}],
    "headline": {"name": "accuracy", "role": "validation", "group": "all"},
    "groups": [],
    "targets": [],
    "cutoffs": [],
    "epoch_measures": [
        {"name": "train_loss", "role": "training", "better": "lower"},
        {"name": "val_loss", "role": "validation", "better": "lower"},
        {"name": "val_acc", "role": "validation", "better": "higher"},
    ],
}

TEST_METRICS = {
    "format": 2,
    "status": "finished",
    "reason": None,
    "ended": "2026-12-12T10:09:40+00:00",
    "seconds": 449.0,
    "steps": None,
    "epochs_completed": None,
    "model": None,
    "results": [
        {"name": "map50", "value": 76.5, "role": "test", "group": "adenovirus", "model": "net-1",
         "better": "higher",
         "interval": {"low": 69.5, "high": 96.9, "level": 0.95, "method": "resampling whole units",
                      "counted": "micrograph", "number": 14},
         "lowest": None, "highest": None, "items": 351, "units": 14,
         "library": "pycocotools", "library_version": "2.0.10"},
        {"name": "map50", "value": 79.6, "role": "test", "group": "adenovirus", "model": "mean",
         "better": "higher",
         "interval": {"low": 71.0, "high": 95.0, "level": 0.95, "method": "resampling whole units",
                      "counted": "micrograph", "number": 14},
         "lowest": 76.5, "highest": 83.3, "items": 351, "units": 14,
         "library": "pycocotools", "library_version": "2.0.10"},
        {"name": "map50", "value": 88.1, "role": "test", "group": "all", "model": "mean",
         "better": "higher",
         "interval": {"low": 85.2, "high": 90.3, "level": 0.95, "method": "resampling whole units",
                      "counted": "micrograph", "number": 38},
         "lowest": 86.9, "highest": 89.0, "items": 870, "units": 38,
         "library": "pycocotools", "library_version": "2.0.10"},
    ],
    "confusion": [
        {"role": "test", "model": "net-1", "labels": ["a", "b"], "counts": [[40, 2], [5, 31]]},
    ],
    "verdicts": [
        {"name": "map50", "group": "adenovirus", "model": "mean", "target": 80.25, "decides": False,
         "result": "not shown either way"},
        {"name": "map50", "group": "all", "model": "mean", "target": 87.73, "decides": True,
         "result": "not shown either way"},
    ],
}

TRAINING_METRICS = {
    "format": 2,
    "status": "finished",
    "reason": "no improvement",
    "ended": "2026-12-10T08:30:00+00:00",
    "seconds": 1200.5,
    "steps": 4200,
    "epochs_completed": 24,
    "model": {"file": "best.pt", "sha256": "9d2e...", "epoch": 19},
    "results": [
        {"name": "accuracy", "value": 0.981, "role": "validation", "group": "all", "model": "model",
         "better": "higher",
         "interval": {"low": 0.977, "high": 0.985, "level": 0.95, "method": "resampling items",
                      "counted": "images, units unknown", "number": 5000},
         "lowest": None, "highest": None, "items": 5000, "units": None,
         "library": "scikit-learn", "library_version": "1.7.0"},
        {"name": "accuracy", "value": 0.995, "role": "training", "group": "all", "model": "model",
         "better": "higher",
         "interval": {"low": 0.993, "high": 0.997, "level": 0.95, "method": "resampling items",
                      "counted": "images, units unknown", "number": 5000},
         "lowest": None, "highest": None, "items": 5000, "units": None,
         "library": "scikit-learn", "library_version": "1.7.0"},
    ],
    "confusion": [],
    "verdicts": [],
}

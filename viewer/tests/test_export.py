"""The export script's rule for which models have seen a CoNIC tile in training."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_tiles.py"


def load_script():
    spec = importlib.util.spec_from_file_location("export_tiles", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_our_detector_has_seen_only_training_tiles_and_kongnet_every_tile():
    seen_by = load_script().seen_by
    assert seen_by("crag", "test")["exp-003-run-001"] == "not seen"
    assert seen_by("crag", "train")["exp-002-run-001"] == "seen"
    assert seen_by("glas", "test")["kongnet-conic"] == "seen"


def test_hovernet_has_not_seen_digestpath_and_may_have_seen_the_rest():
    seen_by = load_script().seen_by
    assert seen_by("dpath", "test")["hovernet-pannuke"] == "not seen"
    assert seen_by("pannuke", "test")["hovernet-pannuke"] == "may have been seen"

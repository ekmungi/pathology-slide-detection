"""Labelled tiles: the split shown, scores that equal the training code's, and the tile endpoints."""

import json
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from slideviewer.labelled import ANY, LabelledTiles, match_flags, score, training_modules
from slideviewer.server import create_app

conic, scoring = training_modules()
LYMPHOCYTE, PLASMA = conic.CLASSES.index("lymphocyte"), conic.CLASSES.index("plasma")


def make_release(folder, names, nuclei):
    """A tiny release: one 256 x 256 tile per name, with 5-pixel square nuclei at (y, x, class index)."""
    folder.mkdir()
    images = np.full((len(names), 256, 256, 3), 220, np.uint8)
    labels = np.zeros((len(names), 256, 256, 2), np.uint16)
    for t, cells in enumerate(nuclei):
        for k, (y, x, c) in enumerate(cells, start=1):
            labels[t, y - 2 : y + 3, x - 2 : x + 3] = (k, c + 1)
    np.save(folder / "images.npy", images)
    np.save(folder / "labels.npy", labels)
    (folder / "patch_info.csv").write_text("patch_info\n" + "\n".join(names) + "\n")


@pytest.fixture
def tiles(tmp_path):
    names = ["crag_1-0000", "crag_2-0000", "crag_3-0000"]
    make_release(tmp_path / "conic", names, [[(50, 50, LYMPHOCYTE), (100, 100, PLASMA)], [(60, 60, LYMPHOCYTE)], []])
    return LabelledTiles(tmp_path / "conic", assignment=dict(zip(names, ["dev", "train", "test"])))


def test_test_split_is_never_listed_or_served(tiles):
    assert tiles.names("dev") == ["crag_1-0000"] and tiles.names("train") == ["crag_2-0000"]
    with pytest.raises(KeyError):
        tiles.image("crag_3-0000")


def test_scores_equal_the_training_codes_own_summary(tiles):
    truth = tiles.truth("crag_1-0000")
    cells = [{"x": 51.0, "y": 50.0, "cls": "lymphocyte"}, {"x": 150.0, "y": 150.0, "cls": "plasma"}]
    result = score([truth], [cells], conic.CLASSES, conic.TARGET_CLASSES)
    direct = scoring.summarise(
        scoring.score_patches([truth], [np.array([[50, 51, LYMPHOCYTE], [150, 150, PLASMA]], float)], n_classes=6),
        conic.CLASSES, conic.TARGET_CLASSES)
    rows = {r["name"]: r for r in result["rows"]}
    for name in ("lymphocyte", "plasma"):
        assert rows[name]["f1"] == pytest.approx(direct["per_class"][name]["f1"])
    assert rows[ANY]["true"] == 2 and rows[ANY]["found"] == 2 and rows[ANY]["tp"] == 1  # the plasma cell is 70 px off
    expected = direct["mean_f1_target"]  # NaN here: two target classes have no cells, and JSON has no NaN
    assert result["mean_f1_target"] == (None if math.isnan(expected) else pytest.approx(expected))


def test_match_flags_pair_within_six_pixels_and_by_class(tiles):
    truth = tiles.truth("crag_1-0000")  # a lymphocyte at (50, 50) and a plasma cell at (100, 100)
    cells = [{"x": 54.0, "y": 50.0, "cls": "lymphocyte"}, {"x": 100.0, "y": 100.0, "cls": "lymphocyte"}]
    truth_ok, cells_ok = match_flags(truth, cells, conic.CLASSES)
    assert truth_ok == [True, False] and cells_ok == [True, False]  # right place, wrong class: no match


def test_one_inflammatory_class_pairs_with_each_of_the_four_types(tiles):
    truth = tiles.truth("crag_1-0000")  # a lymphocyte at (50, 50) and a plasma cell at (100, 100)
    cells = [{"x": 52.0, "y": 50.0, "cls": "inflammatory"}, {"x": 100.0, "y": 100.0, "cls": "connective"}]
    truth_ok, cells_ok = match_flags(truth, cells, ("inflammatory", "connective"))
    assert truth_ok == [True, False] and cells_ok == [True, False]


def test_tile_endpoints_score_a_tile_and_refuse_the_test_split(tiles, tmp_path):
    models = tmp_path / "models"
    (models / "finder").mkdir(parents=True)
    (models / "finder" / "model.json").write_text(json.dumps(
        {"adapter": "classic", "mpp": 0.5, "classes": ["nucleus"], "target_classes": ["nucleus"]}))
    client = TestClient(create_app(tmp_path, models, device="cpu", labelled=tiles), base_url="http://127.0.0.1:8000")
    assert client.get("/api/tiles").json()["splits"]["dev"]["count"] == 1
    assert client.get("/api/tiles/test").status_code == 404
    assert client.get("/api/images/tile:crag_3-0000").status_code == 404
    assert client.get("/api/images/tile:crag_1-0000").json()["width"] == 256
    result = client.post("/api/score", json={"image": "tile:crag_1-0000", "model": "finder"}).json()
    assert result["split"] == "dev" and len(result["truth"]) == 2
    assert result["pairing"] == {"radius": 6.0, "by_class": False}  # "nucleus" is not a release class
    assert [r["name"] for r in result["rows"]] == [ANY]  # one class, so only finding nuclei is scored
    pooled = client.post("/api/score-split", json={"split": "dev", "model": "finder"}).json()
    assert pooled["tiles"] == 1 and pooled["rows"][0]["true"] == 2

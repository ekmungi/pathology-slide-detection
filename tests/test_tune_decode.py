"""Tests for tune_decode.py: filtering peaks by threshold, one sweep row, choosing a setting and writing the model."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import conic  # noqa: E402
import tune_decode  # noqa: E402

LYMPHOCYTE = conic.CLASSES.index("lymphocyte")
PLASMA = conic.CLASSES.index("plasma")


def cells(points, cls):
    """Returns an (N, 3) array of (y, x, class) rows for the given (y, x) points of one class."""
    return np.array([[y, x, cls] for y, x in points], dtype=np.float32).reshape(-1, 3)


def test_above_keeps_only_peaks_over_the_threshold():
    centres = [cells([(10, 10), (40, 40), (80, 80)], LYMPHOCYTE)]
    scores = [np.array([-1.0, 0.5, 2.0], dtype=np.float32)]
    kept = tune_decode.above(centres, scores, 0.0)
    assert kept[0][:, :2].tolist() == [[40, 40], [80, 80]]


def test_row_of_a_perfect_prediction_has_f1_one_and_count_ratio_one():
    true = [np.vstack([cells([(10, 10), (60, 60)], LYMPHOCYTE), cells([(100, 100)], PLASMA)])]
    row = tune_decode.setting_row(true, [t.copy() for t in true], threshold=0.0, min_distance=3)
    assert row["lymphocyte_f1"] == 1.0 and row["plasma_f1"] == 1.0
    assert row["lymphocyte_ratio"] == 1.0 and row["ratio_all"] == 1.0
    assert row["window"] == 7 and row["threshold_logit"] == 0.0


def test_row_reports_an_under_count_as_a_ratio_below_one():
    true = [cells([(10, 10), (60, 60), (110, 110), (160, 160)], LYMPHOCYTE)]
    pred = [cells([(10, 10), (60, 60)], LYMPHOCYTE)]
    row = tune_decode.setting_row(true, pred, threshold=0.0, min_distance=3)
    assert row["lymphocyte_ratio"] == 0.5
    assert row["lymphocyte_recall"] == 0.5 and row["lymphocyte_precision"] == 1.0


def test_dense_ratio_uses_only_the_most_crowded_quarter_of_patches():
    sparse = cells([(10, 10)], LYMPHOCYTE)
    dense = cells([(10 + 20 * i, 10) for i in range(8)], LYMPHOCYTE)
    true = [sparse, sparse, sparse, dense]
    pred = [sparse, sparse, sparse, dense[:4]]
    row = tune_decode.setting_row(true, pred, threshold=0.0, min_distance=3)
    assert row["ratio_dense"] == 0.5
    assert row["ratio_all"] == pytest.approx(7 / 11)


def test_choose_best_takes_the_highest_four_class_mean_f1():
    rows = [{"mean_f1_target": 0.58, "id": "a"}, {"mean_f1_target": 0.61, "id": "b"}, {"mean_f1_target": 0.60, "id": "c"}]
    assert tune_decode.choose_best(rows)["id"] == "b"


def test_choose_best_refuses_an_empty_sweep():
    with pytest.raises(ValueError):
        tune_decode.choose_best([])


def test_tuned_card_keeps_the_original_fields_and_adds_the_setting():
    card = {"name": "run-001", "architecture": "unet_resnet34", "mpp": 0.5}
    tuned = tune_decode.tuned_card(card, {"threshold_logit": -1.0, "min_distance": 2}, source="exp-002/run-001")
    assert tuned["architecture"] == "unet_resnet34" and tuned["mpp"] == 0.5
    assert tuned["threshold_logit"] == -1.0 and tuned["min_distance"] == 2
    assert tuned["decode_tuned_on"] == "development split" and tuned["source_model"] == "exp-002/run-001"
    assert "threshold_logit" not in card


def test_write_model_folder_copies_the_weights_and_leaves_the_original_alone(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    (source / "weights.pt").write_bytes(b"weights")
    (source / "model.json").write_text(json.dumps({"name": "run-001", "mpp": 0.5}))
    target = tune_decode.write_model_folder(source, tmp_path / "tuned", {"threshold_logit": -0.5, "min_distance": 2},
                                            label="exp-002/run-001")
    assert (target / "weights.pt").read_bytes() == b"weights"
    assert json.loads((target / "model.json").read_text())["threshold_logit"] == -0.5
    assert json.loads((source / "model.json").read_text()) == {"name": "run-001", "mpp": 0.5}


def test_exported_model_card_states_the_training_decoding_rule(tmp_path):
    import evaluation
    import models

    folder = evaluation.export_model(models.build_model(pretrained=False), tmp_path / "model", "run-001")
    card = json.loads((folder / "model.json").read_text())
    assert card["threshold_logit"] == 0.0 and card["min_distance"] == 3

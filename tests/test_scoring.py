"""Tests for scoring.py: the pairing matches TIAToolbox, per-class pooling, F1, count R squared and the bootstrap."""
import numpy as np
import pytest

import reference_tiatoolbox as ref
import scoring


def random_points(rng, n, size=40):
    """Returns n random (y, x) points inside a size-by-size square."""
    return rng.uniform(0, size, size=(n, 2))


def test_pairing_matches_tiatoolbox_on_random_sets():
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = random_points(rng, rng.integers(1, 30))
        b = random_points(rng, rng.integers(1, 30))
        ours = scoring.pair_coordinates(a, b, 6.0)
        theirs = ref.pair_coordinates(a, b, 6.0)
        assert np.array_equal(ours[0], theirs[0])
        assert np.array_equal(ours[1], theirs[1])
        assert np.array_equal(ours[2], theirs[2])


def test_single_image_f1_matches_tiatoolbox_f1_detection():
    rng = np.random.default_rng(1)
    for _ in range(100):
        true = random_points(rng, rng.integers(1, 25))
        pred = random_points(rng, rng.integers(1, 25))
        tp, fp, fn = scoring.count_matches(true, pred, 6.0)
        assert scoring.f1_from_counts(tp, fp, fn) == pytest.approx(ref.f1_detection(true, pred, 6.0))


def test_tiatoolbox_package_agrees_when_installed():
    metrics = pytest.importorskip("tiatoolbox.utils.metrics")
    rng = np.random.default_rng(2)
    a, b = random_points(rng, 20), random_points(rng, 17)
    assert np.array_equal(scoring.pair_coordinates(a, b, 6.0)[0], metrics.pair_coordinates(a, b, 6.0)[0])


def test_empty_sets_count_all_as_misses_or_false_alarms():
    assert scoring.count_matches(np.zeros((0, 2)), np.zeros((0, 2)), 6.0) == (0, 0, 0)
    assert scoring.count_matches(np.ones((3, 2)), np.zeros((0, 2)), 6.0) == (0, 0, 3)
    assert scoring.count_matches(np.zeros((0, 2)), np.ones((2, 2)), 6.0) == (0, 2, 0)


def test_worked_example_from_the_decision_record():
    # 10 labelled lymphocytes, 9 predictions of which 7 lie within 6 pixels of a different labelled cell.
    true = np.array([[20.0 * i, 0.0] for i in range(10)])
    pred = np.array([[20.0 * i, 3.0] for i in range(7)] + [[500.0, 500.0], [600.0, 600.0]])
    tp, fp, fn = scoring.count_matches(true, pred, 6.0)
    assert (tp, fp, fn) == (7, 2, 3)
    assert scoring.f1_from_counts(tp, fp, fn) == pytest.approx(14 / 19)


def test_detection_eight_pixels_away_is_a_miss_and_a_false_alarm():
    assert scoring.count_matches(np.array([[0.0, 0.0]]), np.array([[0.0, 8.0]]), 6.0) == (0, 1, 1)


def test_right_place_wrong_class_counts_against_both_classes():
    true = [np.array([[10.0, 10.0, 2.0]])]   # one lymphocyte (class index 2)
    pred = [np.array([[10.0, 11.0, 3.0]])]   # predicted as plasma (class index 3) at the same place
    counts = scoring.score_patches(true, pred, n_classes=6, radius=6.0)
    assert counts.matches[0, 2].tolist() == [0, 0, 1]   # lymphocyte: one miss
    assert counts.matches[0, 3].tolist() == [0, 1, 0]   # plasma: one false alarm


def test_counts_are_pooled_over_images_before_f1():
    true = [np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0], [50.0, 50.0, 0.0], [90.0, 90.0, 0.0]])]
    pred = [np.array([[0.0, 1.0, 0.0]]), np.array([[0.0, 1.0, 0.0]])]
    summary = scoring.summarise(scoring.score_patches(true, pred, n_classes=1, radius=6.0), class_names=("a",))
    # Pooled: tp 2, fp 0, fn 2, so F1 = 4/6; averaging per-image F1 (1.0 and 0.5) would give 0.75.
    assert summary["per_class"]["a"]["f1"] == pytest.approx(4 / 6)
    assert summary["per_class"]["a"]["recall"] == pytest.approx(0.5)
    assert summary["per_class"]["a"]["precision"] == pytest.approx(1.0)


def test_count_r2_known_value_and_perfect_counts():
    true_counts = np.array([1.0, 2.0, 3.0, 4.0])
    assert scoring.r2(true_counts, true_counts) == pytest.approx(1.0)
    assert scoring.r2(true_counts, np.array([2.0, 2.0, 3.0, 4.0])) == pytest.approx(1 - 1 / 5)


def test_summary_reports_the_four_class_and_six_class_means():
    names = ("neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective")
    true = [np.array([[20.0 * k, 0.0, float(k)] for k in range(6)])]
    summary = scoring.summarise(scoring.score_patches(true, true, n_classes=6, radius=6.0), class_names=names)
    assert summary["mean_f1_target"] == pytest.approx(1.0)
    assert summary["mean_f1_all"] == pytest.approx(1.0)


def test_bootstrap_interval_contains_point_estimate_and_repeats():
    rng = np.random.default_rng(3)
    true = [np.column_stack([random_points(rng, 8), np.zeros(8)]) for _ in range(12)]
    pred = [np.column_stack([t[:, :2] + rng.normal(0, 3, size=(8, 2)), np.zeros(8)]) for t in true]
    counts = scoring.score_patches(true, pred, n_classes=1, radius=6.0)
    groups = [f"img{i // 3}" for i in range(12)]
    first = scoring.bootstrap_f1(counts, groups, n_resamples=200, seed=0)
    again = scoring.bootstrap_f1(counts, groups, n_resamples=200, seed=0)
    point = scoring.summarise(counts, class_names=("a",))["per_class"]["a"]["f1"]
    assert first == again
    assert first[0][0] <= point <= first[0][1]


def test_score_patches_refuses_mismatched_lengths():
    with pytest.raises(ValueError):
        scoring.score_patches([np.zeros((0, 3))], [], n_classes=6)

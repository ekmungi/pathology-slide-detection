"""Tests for the viral-plaques task: detector decoding, metrics, split, crops, data preparation and a tiny run."""
import json
import zipfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import datastore  # noqa: E402
import models  # noqa: E402
import sourcenote  # noqa: E402
import train as root_train  # noqa: E402
from plaques import detector, evaluate, export, export_cases, metrics, patches, report, splits, vacv  # noqa: E402
from plaques import train as plaque_train  # noqa: E402


def disk(shape, cy, cx, r):
    """Returns a boolean disk mask."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def synthetic_photo(seed=0, shape=(192, 256)):
    """Returns (image, plaque labels, well labels) at 'full resolution': one well with four bright plaques."""
    rng = np.random.default_rng(seed)
    image = np.full((*shape, 3), 60, np.uint8)
    wells = np.zeros(shape, np.int64)
    wells[20:172, 20:236] = 1
    image[wells > 0] = (120, 40, 140)
    plaques = np.zeros(shape, np.int64)
    for k, (cy, cx) in enumerate([(60, 60), (60, 120), (120, 90), (130, 190)], start=1):
        m = disk(shape, cy + rng.integers(-3, 4), cx + rng.integers(-3, 4), 9)
        plaques[m] = k
        image[m] = (230, 220, 230)
    return image, plaques, wells


def test_detector_network_loads_the_training_models_weights_and_gives_the_same_output():
    trained = models.build_model(n_classes=3, pretrained=False).eval()
    net = detector.UNet().eval()
    net.load_state_dict(trained.state_dict(), strict=True)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(trained(x), net(x), atol=1e-5)


def test_touching_plaques_are_split_between_their_peaks_and_a_stray_peak_keeps_one_pixel():
    area = (disk((40, 60), 20, 20, 8) | disk((40, 60), 20, 34, 8)).astype(float)
    labels = detector.plaque_instances(area, np.array([20, 20, 2]), np.array([20, 34, 58]), 0.5)
    assert set(np.unique(labels)) == {0, 1, 2, 3}
    assert (labels == 3).sum() == 1
    assert labels[20, 14] == 1 and labels[20, 40] == 2


def test_peaks_respect_threshold_and_spacing():
    logits = np.full((30, 30), -5.0)
    logits[10, 10], logits[10, 12], logits[20, 20] = 3.0, 2.0, -1.0
    ys, xs, scores = detector.find_peaks(logits, 0.0, 3)
    assert list(zip(ys, xs)) == [(10, 10)]
    assert scores[0] == pytest.approx(1 / (1 + np.exp(-3.0)))


def test_wells_drop_small_patches():
    prob = np.zeros((100, 100))
    prob[10:50, 10:50], prob[60:95, 55:95], prob[0:3, 97:100] = 0.9, 0.8, 0.9
    labels, wells = detector.find_wells(prob, 0.5, 100)
    assert len(wells) == 2 and labels.max() == 2


def test_iou_matrix_and_matching_follow_the_papers_definition():
    true = np.zeros((20, 20), int)
    true[0:10, 0:10], true[10:20, 10:20] = 1, 7
    pred = np.zeros((20, 20), int)
    pred[0:10, 0:5], pred[10:20, 10:20], pred[0:3, 15:18] = 4, 9, 2
    iou = metrics.iou_matrix(true, pred)
    assert iou.shape == (2, 3)
    assert iou.max() == pytest.approx(1.0)
    scores = metrics.image_scores(true, pred, taus=(0.1, 0.5, 0.9))
    assert scores[0.1][:3] == (2, 1, 0)      # the half-size plaque matches at 0.1 ...
    assert scores[0.9][:3] == (1, 2, 1)      # ... but not at 0.9
    summary = metrics.summarise_ap([scores], taus=(0.1,))
    assert summary[0.1]["ap_mean"] == pytest.approx(2 / 3)


def test_low_threshold_matching_is_one_to_one():
    iou = np.array([[0.3, 0.2], [0.25, 0.0]])
    assert sorted(metrics.match(iou, 0.1).tolist()) == [0.2, 0.25]


def test_per_well_counts_and_errors():
    wells = np.zeros((10, 10), int)
    wells[:, :5], wells[:, 5:] = 1, 2
    counts = metrics.per_well_counts(wells, [[1, 1], [2, 2], [3, 7]], [[1, 1], [4, 8], [5, 8]])
    assert counts.tolist() == [[2, 1], [1, 2]]
    errors = metrics.count_errors(counts)
    assert errors["mae"] == 1.0 and errors["ratio"] == 1.0


def test_twin_photos_are_grouped_and_test_plates_never_reach_training():
    records = [("IMG_20181106_152706.tif", "train", [500, 400, 50]),
               ("IMG_20181106_152709.tif", "test", [505, 398, 51]),
               ("IMG_6500.tif", "validation", [36, 28, 9]),
               ("IMG_6530.tif", "train", [36, 27, 7]),
               ("IMG_6600.tif", "train", [3, 1])]
    assignment = splits.assign(records)
    assert assignment == {"IMG_20181106_152706.tif": "excluded", "IMG_20181106_152709.tif": "test",
                          "IMG_6500.tif": "dev", "IMG_6530.tif": "excluded", "IMG_6600.tif": "train"}


def test_committed_split_matches_its_fingerprint_and_keeps_the_papers_test_photos():
    rows = splits.load_split()
    counts = {s: sum(1 for r in rows if r[2] == s) for s in splits.SPLITS}
    assert counts == {"train": 98, "dev": 36, "test": 21, "excluded": 56}
    assert all(official == "test" for _, official, s in rows if s == "test")
    assert all(official != "test" for _, official, s in rows if s != "test")


def test_a_changed_split_file_is_refused(tmp_path):
    changed = tmp_path / "split.tsv"
    changed.write_text(splits.SPLIT_FILE.read_text(encoding="utf-8").replace("\ttrain\n", "\tdev\n", 1), encoding="utf-8")
    with pytest.raises(ValueError):
        splits.load_split(changed)


def test_prepare_maps_centres_and_masks_to_half_scale():
    image, plaques, wells = synthetic_photo()
    item = vacv.prepare(image, plaques, wells, 0.5)
    assert item["image"].shape == (96, 128, 3) and item["plaque_area"].shape == (96, 128)
    full = vacv.label_centres(plaques)
    assert np.allclose(item["centres"], (full + 0.5) * 0.5 - 0.5)
    assert item["plaque_labels"].max() == 4 and item["well_labels"].max() == 1


def fake_holdout_zip(path):
    """Writes a tiny zip holding the three subfolders of one holdout, as the published zips do."""
    with zipfile.ZipFile(path, "w") as z:
        for sub in vacv.SUBFOLDERS:
            z.writestr(f"{sub}/a.txt", sub)
    return path


def recorded_dataset(data_root, archives):
    """Builds a store-mode dataset folder: `archives` zips in raw/, and a source note listing them."""
    dataset = data_root / vacv.NAME
    raw = dataset / "raw"
    raw.mkdir(parents=True)
    for archive in archives:
        fake_holdout_zip(raw / archive)
    sourcenote.write_note(dataset, source="a test", licence="CC BY 4.0", acquired_by="a test", mode="store")
    return dataset


def test_an_unsafe_zip_member_is_refused_while_preparing(tmp_path):
    raw, prepared = tmp_path / "raw", tmp_path / "prepared"
    raw.mkdir()
    for archive in vacv.ARCHIVES.values():
        with zipfile.ZipFile(raw / archive, "w") as z:
            z.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        vacv.prepare_vacv(raw, prepared)


def test_a_missing_holdout_zip_is_named_rather_than_skipped(tmp_path):
    raw, prepared = tmp_path / "raw", tmp_path / "prepared"
    raw.mkdir()
    fake_holdout_zip(raw / vacv.ARCHIVES["train"])          # the other two holdouts are absent
    with pytest.raises(FileNotFoundError, match="VACVPlaque_validation.zip"):
        vacv.prepare_vacv(raw, prepared)


def test_ensure_data_unpacks_every_holdout_from_the_zips_the_note_records(tmp_path):
    data_root = tmp_path / "data"
    dataset = recorded_dataset(data_root, vacv.ARCHIVES.values())
    prepared = vacv.ensure_data(data_root, work_dir=tmp_path / "work", on_colab=False)
    assert prepared == dataset / "prepared"
    assert all((prepared / split / sub).is_dir() for split in vacv.ARCHIVES for sub in vacv.SUBFOLDERS)


def test_a_changed_zip_stops_the_run_instead_of_being_unpacked(tmp_path):
    data_root = tmp_path / "data"
    dataset = recorded_dataset(data_root, vacv.ARCHIVES.values())
    (dataset / "raw" / vacv.ARCHIVES["test"]).write_bytes(b"not the recorded zip")
    with pytest.raises(datastore.ChecksumMismatch):
        vacv.ensure_data(data_root, work_dir=tmp_path / "work", on_colab=False)


def test_crops_are_repeatable_and_carry_centre_disks():
    item = vacv.prepare(*synthetic_photo(), 0.5)
    data = patches.PlaquePatches([item], crops_per_photo=2, size=64, augment=True, seed=3)
    x1, y1 = data[1]
    x2, y2 = data[1]
    assert x1.shape == (3, 64, 64) and y1.shape == (3, 64, 64)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert set(np.unique(y1.numpy())) <= {0.0, 1.0}
    assert torch.isfinite(patches.plaque_loss(torch.zeros(1, 3, 64, 64), y1[None]))


def test_root_train_hands_plaque_runs_over():
    assert root_train.is_plaque_run(["--exp", "plaques/exp-001", "--run-id", "run-001"])
    assert root_train.is_plaque_run(["--exp=plaques/scratch"])
    assert not root_train.is_plaque_run(["--exp", "exp-002", "--run-id", "run-001"])


def test_tiny_run_exports_a_viewer_model_folder_that_detects(tmp_path):
    train_items = [{k: v for k, v in vacv.prepare(*synthetic_photo(s), 0.5).items() if not k.endswith("_labels")}
                   for s in range(2)]
    dev_items = [{**vacv.prepare(*synthetic_photo(9), 0.5), "name": "dev.tif"}]
    args = plaque_train.parse_args(["--exp", "plaques/scratch", "--run-id", "smoke-001", "--artifact-root", str(tmp_path),
                                    "--epochs", "1", "--batch-size", "2", "--crop", "64", "--crops-per-photo", "2",
                                    "--pretrained", "false", "--num-workers", "0", "--amp", "false", "--tune", "false",
                                    "--score-every", "1"])
    result = plaque_train.run(args, train_items, dev_items, say=lambda m: None)
    folder = tmp_path / "scratch" / "plaques" / "smoke-001" / "model"
    card = json.loads((folder / "model.json").read_text())
    assert card["task"] == "viral-plaques" and card["adapter"] == "detector.py:Detector"
    assert (folder / "detector.py").read_text() == open(detector.__file__).read()
    assert "dev_ap_0.5" in result and (tmp_path / "scratch" / "plaques" / "smoke-001" / "DONE").is_file()
    found = detector.Detector().load(folder, "cpu").detect(synthetic_photo(5)[0])
    assert isinstance(found, list) and all({"x", "y", "cls", "score", "r", "well"} <= set(f) for f in found)


def test_scores_of_a_perfect_prediction_are_perfect():
    item = vacv.prepare(*synthetic_photo(), 0.5)
    logits = np.full((3, *item["plaque_area"].shape), -8.0, np.float32)
    ys, xs = np.rint(item["centres"]).astype(int).T
    logits[0, ys, xs] = 8.0
    logits[1][item["plaque_area"] > 0] = 8.0
    logits[2][item["well_area"] > 0] = 8.0
    scores = evaluate.score_logits([item], [logits], {"scale": 0.5, "well_min_area": 10})
    assert scores["dev_f1"] == 1.0 and scores["dev_count_mae"] == 0.0
    assert scores["dev_ap_0.5"] == 1.0 and scores["dev_well_ap_0.5"] == 1.0


def test_model_card_declares_the_task_and_decoding():
    card = export.model_card("plaques/exp-001/run-001", {"threshold_logit": -0.5})
    assert card["task"] == "viral-plaques" and card["classes"] == ["plaque", "well"]
    assert set(card["colors"]) == set(card["classes"]) and card["units"] == "pixels"
    assert card["decoding"]["threshold_logit"] == -0.5 and card["decoding"]["scale"] == 0.5


def perfect_logits(item):
    """Returns working-scale logits that mark exactly the true centres, plaque area and well area of a prepared photo."""
    logits = np.full((3, *item["plaque_area"].shape), -8.0, np.float32)
    ys, xs = np.rint(item["centres"]).astype(int).T
    logits[0, ys, xs] = 8.0
    logits[1][item["plaque_area"] > 0] = 8.0
    logits[2][item["well_area"] > 0] = 8.0
    return logits


def test_a_perfect_prediction_mapped_to_full_resolution_still_scores_perfectly():
    image, plaques, wells = synthetic_photo()
    item = vacv.prepare(image, plaques, wells, 0.5)
    out = detector.decode(perfect_logits(item), {"scale": 0.5, "well_min_area": 10})
    full = report.to_full_resolution(out, 0.5, plaques.shape)
    assert full["plaque_labels"].shape == plaques.shape
    truth = {"plaque_labels": plaques, "well_labels": wells, "centres": vacv.label_centres(plaques)}
    scores = evaluate.summarise([evaluate.score_decoded(truth, full, evaluate.RADIUS_FULL, (0.5,))], (0.5,), "t")
    assert scores["t_ap_0.5"] == 1.0 and scores["t_f1"] == 1.0 and scores["t_count_mae"] == 0.0


def test_report_reads_the_test_photos_once_through_the_viewer_adapter(tmp_path, monkeypatch):
    folder = tmp_path / "run" / "model"
    export.export_model(detector.UNet().state_dict(), folder, "plaques/scratch/smoke-001", {"well_min_area": 10})
    monkeypatch.setattr(report, "test_photos", lambda data_dir: iter([("a.tif", *synthetic_photo(2))]))
    assert report.main(["--model", str(folder), "--device", "cpu"]) == 0
    written = json.loads((tmp_path / "run" / report.REPORT_NAME).read_text())
    assert written["photos"] == 1 and written["per_photo"][0]["true_plaques"] == 4
    assert {"test_ap_0.5", "test_full_ap_0.5", "test_full_iou_r_0.1", "test_full_count_mae"} <= set(written)
    with pytest.raises(SystemExit):
        report.main(["--model", str(folder), "--device", "cpu"])
    assert report.main(["--model", str(folder), "--device", "cpu", "--again"]) == 0
    assert len(list((tmp_path / "run").glob("test_report*.json"))) == 2


def test_viewer_cases_carry_the_photo_its_true_plaques_and_whether_the_model_saw_it(tmp_path):
    image, plaques, _ = synthetic_photo()
    photo = [("test", "IMG_1.tif", image, plaques)]
    stems = export_cases.export_cases(photo, tmp_path, "plaques-exp-001-run-001", "test", with_truth=True)
    assert stems == ["IMG_1"]
    from PIL import Image
    assert np.array_equal(np.asarray(Image.open(tmp_path / "IMG_1.png")), image)
    truth = json.loads((tmp_path / "IMG_1.truth.json").read_text())
    assert len(truth["cells"]) == 4 and {c["cls"] for c in truth["cells"]} == {"plaque"}
    case = json.loads((tmp_path / "IMG_1.case.json").read_text())
    assert case["split"] == "test" and case["seen"] == {"plaques-exp-001-run-001": "not seen"}
    assert json.loads((tmp_path / "protocol.json").read_text())["line_up"] == ["truth", "plaques-exp-001-run-001"]
    assert export_cases.case_record("train", "m", "train")["seen"] == {"m": "seen"}
    plain = tmp_path / "plain"
    export_cases.export_cases(photo, plain, "m", "test")
    assert not list(plain.glob("*.truth.json"))
    assert json.loads((plain / "protocol.json").read_text())["line_up"] == ["m"]

"""Tunes the detection threshold and the peak spacing of a trained detector on the development split.

The model's centre maps are computed once per patch. For each peak spacing the peaks above the lowest threshold are
kept with their logits, so each higher threshold only filters them, and a sweep of a hundred settings takes minutes.
The setting with the best four-class mean F1 sets the peak spacing and a shared threshold; at that spacing each class
then gets its own threshold, chosen so that its cell count comes within 10% of the labelled count where it can. Both
are written, with a copy of the weights, into a new model folder whose model.json carries threshold_logit,
class_threshold_logit and min_distance; the original model folder is left as it was.

Choosing the threshold on the development split, which already chose the best epoch, makes its score run a little
higher than the held-out test split would give.

Reads: a model folder (weights.pt and model.json), the CoNIC release and the recorded split.
Writes: <artifact_root>/<exp>/<run-id>/sweep.json, metrics.json and model/ (weights.pt and the tuned model.json).
Used by: run by hand after training (python tune_decode.py); tests/test_tune_decode.py.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import conic
import decode
import evaluation
import models
import paths
import scoring

THRESHOLDS = tuple(float(t) for t in np.round(np.arange(-4.0, 2.01, 0.25), 2))  # logits; 0 is probability 0.5
DISTANCES = (1, 2, 3, 4)  # pixels between peaks, max-pool windows of 3, 5, 7 and 9; training decodes with 3
DEFAULT = {"threshold_logit": 0.0, "min_distance": decode.MIN_DISTANCE}  # the rule training scored its runs with
DENSE_SHARE = 0.25  # the most crowded quarter of patches, by labelled cells, stands for dense tissue
SOURCE = ("exp-002", "run-001")  # the trained model the viewer loads
RATIO_TOLERANCE = 0.1  # a per-class threshold aims at a cell count within 10% of the labelled count


def above(centres, scores, threshold):
    """Returns, for each image, the centres whose peak logit is above `threshold`."""
    return [c[s > threshold] for c, s in zip(centres, scores)]


def above_per_class(centres, scores, thresholds):
    """Returns, for each image, the centres whose peak logit is above their own class's threshold.

    `thresholds` holds one logit per class index, in the order of conic.CLASSES.
    """
    limits = np.asarray(thresholds, dtype=np.float32)
    return [c[s > limits[c[:, 2].astype(int)]] for c, s in zip(centres, scores)]


def ratio(predicted, true):
    """Returns predicted / true cell counts, or NaN when there are no true cells."""
    return float(predicted / true) if true else float("nan")


def setting_row(true_list, pred_list, threshold, min_distance):
    """Returns one sweep row: the setting, the mean F1s, the count ratios and per class F1, precision, recall, ratio.

    A count ratio is predicted cells over labelled cells: below 1 the detector under-counts. ratio_dense uses only the
    most crowded quarter of patches, counted over all classes.
    """
    counts = scoring.score_patches(true_list, pred_list, n_classes=len(conic.CLASSES))
    summary = scoring.summarise(counts, conic.CLASSES, conic.TARGET_CLASSES)
    row = {"threshold_logit": threshold, "min_distance": min_distance, "window": 2 * min_distance + 1,
           "mean_f1_target": summary["mean_f1_target"], "mean_f1_all": summary["mean_f1_all"]}
    for name, values in summary["per_class"].items():
        tp, fp, fn = values["tp"], values["fp"], values["fn"]
        row.update({f"{name}_f1": values["f1"], f"{name}_precision": values["precision"],
                    f"{name}_recall": values["recall"], f"{name}_ratio": ratio(tp + fp, tp + fn)})
    # counts.counts is (patch, class, (labelled, predicted)); the densest patches have the most labelled cells
    per_patch = counts.counts.sum(axis=1)
    dense = np.argsort(per_patch[:, 0])[-max(1, int(len(per_patch) * DENSE_SHARE)):]
    row["ratio_all"] = ratio(per_patch[:, 1].sum(), per_patch[:, 0].sum())
    row["ratio_dense"] = ratio(per_patch[dense, 1].sum(), per_patch[dense, 0].sum())
    return row


def choose_best(rows):
    """Returns the row with the highest four-class mean F1; raises ValueError for an empty sweep."""
    if not rows:
        raise ValueError("the sweep has no rows to choose from")
    return max(rows, key=lambda row: row["mean_f1_target"])


def class_thresholds(rows, min_distance, tolerance=RATIO_TOLERANCE):
    """Returns {class: threshold logit} for one peak spacing, chosen so that each class is counted about right.

    Per class, the threshold with the best F1 among those whose cell count is within `tolerance` of the labelled
    count; when no threshold comes that close, the class is limited by its recall, and the best-F1 threshold is kept.
    """
    chosen = [row for row in rows if row["min_distance"] == min_distance]
    picked = {}
    for name in conic.CLASSES:
        close = [row for row in chosen if abs(row[f"{name}_ratio"] - 1.0) <= tolerance]  # NaN is never close
        picked[name] = max(close or chosen, key=lambda row: row[f"{name}_f1"])["threshold_logit"]
    return picked


def tuned_card(card, setting, source, per_class=None):
    """Returns a copy of model.json's dict with the tuned decoding rule; the original dict is not changed.

    `setting` gives the shared threshold_logit and min_distance; `per_class`, when given, maps each class to its own
    threshold logit, which an application uses in place of the shared one.
    """
    threshold, spacing = float(setting["threshold_logit"]), int(setting["min_distance"])
    rule = f"a logit above {threshold:g} (probability {1.0 / (1.0 + np.exp(-threshold)):.2f})"
    tuned = {**card, "threshold_logit": threshold, "min_distance": spacing,
             "decode_tuned_on": "development split", "source_model": source}
    if per_class:
        tuned["class_threshold_logit"] = {name: float(value) for name, value in per_class.items()}
        rule = "a logit above the threshold of their class in class_threshold_logit"
    tuned["output"] = f"centre maps; detections are peaks with {rule}, at least {spacing} pixels apart"
    return tuned


def write_model_folder(source, target, setting, label, per_class=None):
    """Copies weights.pt from `source` into `target` and writes the tuned model.json there; returns `target`."""
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "weights.pt", target / "weights.pt")
    card = json.loads((source / "model.json").read_text())
    (target / "model.json").write_text(json.dumps(tuned_card(card, setting, label, per_class), indent=2))
    return target


def load_dev(data_dir=None):
    """Returns (images, labelled centres) of the development patches, in split order."""
    images, labels, names = conic.load_arrays(conic.ensure_data(data_dir))
    positions = conic.split_indices(names, conic.load_split(names), "dev")
    return np.array(images[positions]), conic.all_centres(labels, positions)


def load_model(folder, device):
    """Returns the trained network in `folder` (weights.pt), in evaluation mode on `device`."""
    card = json.loads((Path(folder) / "model.json").read_text())
    model = models.build_model(card["architecture"], len(card["classes"]), pretrained=False)
    model.load_state_dict(torch.load(Path(folder) / "weights.pt", map_location="cpu", weights_only=True))
    return model.eval().to(device)


@torch.no_grad()
def collect_peaks(model, images, device, distances=DISTANCES, floor=min(THRESHOLDS), batch_size=32):
    """Returns {spacing: (centres, logits)}: every image's peaks above `floor` for each peak spacing."""
    found = {d: ([], []) for d in distances}
    for start in range(0, len(images), batch_size):
        batch = torch.stack([conic.to_tensor(image) for image in images[start:start + batch_size]]).to(device)
        logits = model(batch).float()
        for d in distances:
            centres, scores = decode.find_peaks(logits, floor, d)
            found[d][0].extend(centres)
            found[d][1].extend(scores)
    return found


def sweep(true_list, found, thresholds=THRESHOLDS):
    """Returns one row per (spacing, threshold) pair, scored against the labelled centres."""
    return [setting_row(true_list, above(centres, scores, t), t, d)
            for d, (centres, scores) in found.items() for t in thresholds]


def summary_line(row):
    """Returns one printable line: the setting, the mean F1s, the count ratios and per class F1, precision, recall."""
    threshold = row["threshold_logit"]
    threshold = f"{threshold:+5.2f}" if isinstance(threshold, float) else threshold
    head = (f"logit {threshold} window {row['window']} | F1 4-class {row['mean_f1_target']:.3f} "
            f"6-class {row['mean_f1_all']:.3f} | ratio all {row['ratio_all']:.2f} dense {row['ratio_dense']:.2f}")
    cells = [f"{n[:4]} {row[n + '_f1']:.3f}/{row[n + '_precision']:.2f}/{row[n + '_recall']:.2f}/{row[n + '_ratio']:.2f}"
             for n in conic.TARGET_CLASSES]
    return head + " | " + " ".join(cells)


def parse_args(argv=None):
    """Returns the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", help="model folder to tune; default <artifacts>/exp-002/run-001/model")
    parser.add_argument("--exp", default="exp-003")
    parser.add_argument("--run-id", default="run-001")
    parser.add_argument("--artifact-root")
    parser.add_argument("--data-dir")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def main(argv=None):
    """Runs the sweep, writes sweep.json, metrics.json and the tuned model folder, and returns the metrics."""
    args = parse_args(argv)
    root = Path(args.artifact_root) if args.artifact_root else paths.artifact_root()
    source = Path(args.model_dir) if args.model_dir else paths.run_dir(*SOURCE, root) / "model"
    out = paths.run_dir(args.exp, args.run_id, root)
    if (out / "metrics.json").is_file():
        raise SystemExit(f"{out} already holds a sweep; choose another --run-id")
    started = time.time()
    images, true_list = load_dev(args.data_dir)
    found = collect_peaks(load_model(source, args.device), images, args.device)
    rows = sweep(true_list, found)
    best = choose_best(rows)
    default = next(r for r in rows if r["threshold_logit"] == DEFAULT["threshold_logit"]
                   and r["min_distance"] == DEFAULT["min_distance"])
    spacing = best["min_distance"]
    per_class = class_thresholds(rows, spacing)
    limits = [per_class[name] for name in conic.CLASSES]
    per_class_row = setting_row(true_list, above_per_class(*found[spacing], limits), "per class", spacing)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.json").write_text(json.dumps(evaluation.to_jsonable(rows), indent=1))
    label = source.relative_to(root).as_posix() if source.is_relative_to(root) else source.as_posix()
    write_model_folder(source, out / "model", best, label, per_class)
    metrics = {"source_model": label, "patches": len(images), "default": default, "best": best,
               "class_threshold_logit": per_class, "per_class": per_class_row,
               "seconds": round(time.time() - started, 1)}
    (out / "metrics.json").write_text(json.dumps(evaluation.to_jsonable(metrics), indent=2))
    for row in rows:
        print(summary_line(row))
    print("default:", summary_line(default))
    print("best:   ", summary_line(best))
    print("classes:", summary_line(per_class_row), per_class)
    return metrics


if __name__ == "__main__":
    main()

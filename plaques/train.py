"""Command-line training run for the viral-plaques task, on the shared training loop of rung 1.

It builds the VACVPlaque training and development photos, trains the rung-1 U-Net with three output maps through
trainer.fit (checkpoints, heartbeat, exact resume), keeps the epoch with the best development AP at IoU 0.5, chooses the
decoding settings on the development split, scores it there with the full range of IoU thresholds, and exports the
model folder for the viewer. It never reads the held-out test photos.

Everything goes to <artifact-root>/plaques/<exp>/<run-id>/: config.json, env.json, git.txt, attempts.jsonl,
metrics_history.jsonl, heartbeat.json, train.log, checkpoints/, best.pt, best.json, metrics.json, model/ and DONE.
The root train.py hands over any run whose --exp starts with "plaques/", because the Colab launcher always starts it.

A run in an experiment folder starts only when the experiment's card.json allows it (rungate.py).

Reads: the experiment's card.json, the command line, the specification named by --spec (its [train] values are the
defaults), the VACVPlaque
photos through plaques/vacv.py and the committed split through plaques/splits.py.
Writes or returns: the run folder's files listed above; exit code 0 when the run finished.
Used by: train.py (python train.py --exp plaques/exp-001 --run-id run-001 --spec specs/plaques-exp-001_centre-area-unet.toml)
and tests/test_plaques.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

import callbacks
import evaluation
import models
import paths
import rungate
import runlib
import trainer
from plaques import evaluate, export, metrics, patches, splits, vacv

TASK_PREFIX = "plaques/"
# The detection task this entry point trains; it is the folder level inside experiments/, exports/ and scratch/.
TARGET = "plaques"
# The name of this task in measures.toml and on an experiment's card.
TASK = "viral-plaque counting"
DEFAULTS = dict(model="unet_resnet34", epochs=60, batch_size=8, lr=1e-3, weight_decay=1e-4, seed=0,
                checkpoint_every=1000, heartbeat_every_s=5.0, score_every=10, num_workers=2, amp=True, pretrained=True,
                augment=True, crops_per_photo=patches.CROPS_PER_PHOTO, crop=patches.CROP, scale=0.5, tune=True,
                max_train=0, max_dev=0, max_steps=0)
SELECT_KEY = "dev_ap_0.5"   # the epoch kept is the one with the best development AP at IoU 0.5, the paper's main column


def parse_args(argv=None):
    """Parses the command line; values from --spec's [train] table are the defaults. Unknown [train] keys are refused."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--spec", default=None)
    known, _ = pre.parse_known_args(argv)
    defaults = dict(DEFAULTS)
    if known.spec:
        table = {k.replace("-", "_"): v for k, v in runlib.load_spec(known.spec).get("train", {}).items()}
        unknown = sorted(set(table) - set(DEFAULTS))
        if unknown:
            raise SystemExit(f"the specification's [train] table has unknown keys {unknown}; known: {sorted(DEFAULTS)}")
        defaults.update(table)
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default=None)
    parser.add_argument("--exp", required=True, help="plaques/exp-NNN, or plaques/scratch for smoke runs")
    parser.add_argument("--run-id", default="run-001")
    parser.add_argument("--artifact-root", default=None, help="defaults to paths.artifact_root()")
    parser.add_argument("--data-dir", default=None,
                        help="folder holding the dataset folders; defaults to the artifacts folder's data/")
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    for name, value in defaults.items():
        kind = (lambda t: str(t).strip().lower() in ("true", "yes", "on", "1")) if isinstance(value, bool) else type(value)
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=value)
    args = parser.parse_args(argv)
    if not args.exp.startswith(TASK_PREFIX):
        parser.error(f"--exp must start with {TASK_PREFIX!r}, for example plaques/exp-001")
    paths.check_names(args.exp[len(TASK_PREFIX):], args.run_id)
    return args


def run_folder(args):
    """Returns the run's folder: <artifact-root>/experiments/plaques/<exp>/<run-id>, or scratch/plaques/<run-id>."""
    root = Path(args.artifact_root) if args.artifact_root else paths.artifact_root()
    return paths.run_dir(args.exp[len(TASK_PREFIX):], args.run_id, root, target=TARGET)


def patch_cache(args):
    """Returns the folder for the cached working-scale patches, one .npz per photo.

    The cache is derived from the photos and thrown away freely, so it belongs in scratch rather than beside the
    datasets in data/. On a Colab machine it goes on the machine's own disk, which is also where that machine keeps
    its copy of the dataset, so a run writes nothing into Drive's data/.
    """
    if args.data_dir:
        return Path(args.data_dir) / "vacvplaque-cache"
    if paths.is_colab():
        return paths.work_data_dir() / "vacvplaque-cache"
    root = Path(args.artifact_root) if args.artifact_root else paths.artifact_root()
    return paths.scratch_dir(root, target=TARGET) / "vacvplaque-cache"


def load_data(args, say):
    """Returns (training photos, development photos) as prepared dicts; the held-out test photos are never read."""
    started = time.time()
    root = vacv.ensure_data(args.data_dir)
    rows = splits.load_split()
    cache = patch_cache(args)
    train_entries, dev_entries = splits.entries(rows, "train"), splits.entries(rows, "dev")
    train_entries = train_entries[:args.max_train] if args.max_train else train_entries
    dev_entries = dev_entries[:args.max_dev] if args.max_dev else dev_entries
    # Training needs no label images; dropping them saves about 16 MB per photo
    train = [{k: v for k, v in item.items() if not k.endswith("_labels")}
             for item in vacv.load_items(root, train_entries, args.scale, cache)]
    dev = vacv.load_items(root, dev_entries, args.scale, cache)
    say(f"data: {len(train)} training and {len(dev)} development photos in {time.time() - started:.0f}s")
    return train, dev


class ScoreLog(trainer.Callback):
    """Logs each epoch, appends it to metrics_history.jsonl, and saves best.pt when the development AP at 0.5 improves."""

    def __init__(self, say, run_dir):
        """Takes the logging function and the run folder; reads best.json when resuming."""
        self.say, self.run_dir = say, run_dir
        best = run_dir / "best.json"
        self.best = json.loads(best.read_text())[SELECT_KEY] if best.is_file() else -1.0

    def on_epoch_end(self, state, metrics_, model, optimizer):
        """Logs the epoch line and keeps the best model."""
        line = f"epoch {state.epoch} step={state.step} loss={metrics_['train_loss']:.4f} ({metrics_['epoch_seconds']:.0f}s)"
        if SELECT_KEY in metrics_:
            line += (f" dev_ap_0.5={metrics_[SELECT_KEY]:.4f} dev_iou_r_0.5={metrics_['dev_iou_r_0.5']:.4f}"
                     f" dev_f1={metrics_['dev_f1']:.4f} count_ratio={metrics_['dev_count_ratio']:.3f}")
            if metrics_[SELECT_KEY] > self.best:
                self.best = metrics_[SELECT_KEY]
                torch.save(model.state_dict(), self.run_dir / "best.pt")
                runlib.write_json_atomic(self.run_dir / "best.json", {"epoch": state.epoch, "step": state.step,
                                                                     SELECT_KEY: self.best})
                line += " (best)"
        self.say(line)
        runlib.append_jsonl(self.run_dir / "metrics_history.jsonl", evaluation.to_jsonable(
            {"time": runlib_now(), "epoch": state.epoch, "step": state.step, **metrics_}))


def runlib_now():
    """Returns the current UTC time as an ISO 8601 string."""
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def finish(args, model, dev, device, run_dir, say):
    """Chooses the decoding on dev, scores the best model over all IoU thresholds, and exports it; returns the scores."""
    base = {"scale": args.scale}
    logits = evaluate.predict_all(model, dev, device, amp=args.amp)
    settings = evaluate.tune_decoding(dev, logits, base, say=say)[0] if args.tune else base
    final = evaluate.score_logits(dev, logits, settings, taus=metrics.TAUS)
    best = json.loads((run_dir / "best.json").read_text()) if (run_dir / "best.json").is_file() else {}
    keep = ("dev_ap_0.1", "dev_ap_0.5", "dev_iou_r_0.5", "dev_f1", "dev_precision", "dev_recall", "dev_count_mae",
            "dev_count_ratio", "dev_well_ap_0.5")
    export.export_model(model.state_dict(),
                        runlib.model_export_folder(args.exp[len(TASK_PREFIX):], args.run_id,
                                                   args.artifact_root or None, TARGET),
                        f"{args.exp}/{args.run_id}", settings,
                        {"best_epoch": best.get("epoch"), "dev_scores": evaluation.to_jsonable({k: final[k] for k in keep}),
                         "matching_radius_full_pixels": evaluate.RADIUS_FULL})
    return final, settings, best


def run(args, train, dev, say=print):
    """Trains (or resumes), then scores and exports; returns the metrics dict written to metrics.json."""
    # 1. The run folder, a seeded model with three output maps, the optimizer
    run_dir = run_folder(args)
    if (run_dir / "DONE").is_file():
        # A finished run is never trained again by accident; a run stopped by --max-steps continues under a higher limit
        previous = json.loads((run_dir / "metrics.json").read_text())
        if not (previous.get("stopped_early") and (args.max_steps == 0 or args.max_steps > previous["steps"])):
            say(f"{args.exp}/{args.run_id} has already finished; delete its DONE file to train it again")
            return previous
        say(f"continuing {args.exp}/{args.run_id}, stopped at step {previous['steps']}")
        (run_dir / "DONE").unlink()
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.build_model(args.model, n_classes=3, pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    runlib.write_once(run_dir / "config.json", dict(vars(args)))
    runlib.write_once(run_dir / "env.json", runlib.environment_info(
        {"torch": torch.__version__, "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}))
    runlib.write_once(run_dir / "git.txt", runlib.read_code_version(paths.project_root()))
    # 2. Resume from the newest checkpoint when there is one
    state, resume_from = trainer.TrainState(), runlib.latest_checkpoint(run_dir / "checkpoints")
    checkpoints = callbacks.CheckpointCallback(run_dir / "checkpoints", args.checkpoint_every, args.keep_checkpoints, scaler)
    if resume_from is not None:
        state = callbacks.CheckpointCallback.load(resume_from, model, optimizer, device, scaler)
        checkpoints.last = resume_from.name
        say(f"resumed from {resume_from.name} at step {state.step}")
    heartbeat = callbacks.HeartbeatCallback(run_dir / "heartbeat.json", args.heartbeat_every_s, lambda: checkpoints.last)
    say(f"start device={device} params={models.count_parameters(model)} epochs={args.epochs} batch={args.batch_size}")
    runlib.append_jsonl(run_dir / "attempts.jsonl", {"time": runlib_now(), "event": "resume" if resume_from else "start",
                                                     "step": state.step, "device": str(device)})
    # 3. Train with the shared loop, scoring the development photos every few epochs
    train_set = patches.PlaquePatches(train, args.crops_per_photo, args.crop, args.augment, args.seed)
    score = lambda m: evaluate.score_model(m, dev, device, {"scale": args.scale}, amp=args.amp)  # noqa: E731
    started = time.time()
    history, state, stopped_early = trainer.fit(
        model, optimizer, train_set, patches.plaque_loss, args.epochs, args.batch_size, device, args.seed, state,
        [checkpoints, heartbeat, ScoreLog(say, run_dir)], None, args.lr, score, args.score_every, args.max_steps,
        args.num_workers, args.amp, scaler)
    # 4. The best epoch, the decoding chosen on dev, the full scores and the model folder; then DONE
    if (run_dir / "best.pt").is_file():
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    final, settings, best = finish(args, model, dev, device, run_dir, say)
    result = {"run_id": args.run_id, "exp": args.exp, "task": export.TASK, "steps": state.step,
              "epochs_completed": state.epoch, "stopped_early": stopped_early, "best_epoch": best.get("epoch"),
              "seconds": round(time.time() - started, 1), "device": str(device), "seed": args.seed,
              "decoding": settings, "resumed_from": resume_from.name if resume_from else None, **final}
    runlib.write_json_atomic(run_dir / "metrics.json", evaluation.to_jsonable(result))
    heartbeat.finish(state, history["step_loss"][-1] if history["step_loss"] else None, "done")
    runlib.append_jsonl(run_dir / "attempts.jsonl", {"time": runlib_now(), "event": "stopped" if stopped_early else "finish",
                                                     "step": state.step})
    (run_dir / "DONE").write_text("finished\n")
    say(f"finished dev_ap_0.5={final['dev_ap_0.5']:.4f} dev_ap_0.1={final['dev_ap_0.1']:.4f} dev_f1={final['dev_f1']:.4f}"
        f" count_mae={final['dev_count_mae']:.2f}")
    return result


def main(argv=None):
    """Command line entry point: loads the photos, then calls run()."""
    args = parse_args(argv)
    run_dir = run_folder(args)
    # The experiment's card must allow the run, before its folder exists; a smoke run in scratch/ needs no card
    notes = rungate.check(run_dir, task=TASK, kind="training")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "train.log", "a", buffering=1)  # line-buffered, so each line reaches the file at once

    def say(message):
        """Prints a message and appends it, with the time, to train.log."""
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log.write(line + "\n")

    for note in notes:
        say(note)
    run(args, *load_data(args, say), say=say)
    return 0


if __name__ == "__main__":
    sys.exit(main())

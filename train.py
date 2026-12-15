"""Command-line training run for the Colab workflow: builds the CoNIC data and the detector, calls the shared fit(),
scores the development split, and writes the run folder.

Everything it writes goes to <artifact-root>/<exp>/<run-id>/: config.json, env.json, git.txt (written once),
attempts.jsonl and metrics_history.jsonl (only appended to), heartbeat.json (overwritten), train.log, checkpoints/,
best.pt and best.json (the checkpoint with the best four-class development F1), metrics.json, model/ (weights.pt and
model.json for the application) and a DONE marker. Running it again with the same run id resumes from the newest
checkpoint. It never reads the held-out test split. A run in an experiment folder starts only when the experiment's
card.json allows it and the code's measures.toml holds the measures it names (rungate.py); a smoke run in scratch/
needs no card.

Reads: the experiment's card.json and measures.toml, the command line, the specification named by --spec (its [train]
values become the defaults), the CoNIC
release and its split through conic.py, and the newest checkpoint of the run when one exists.
Writes or returns: the run folder's files listed above; exit code 0 when the run finished.
Used by: a Colab machine for every full run and smoke test (`python train.py --spec specs/exp-002_slim-kongnet.toml
--exp exp-002 --run-id run-001`), started by launch_run.py, and tests/test_train_args.py and test_trainer.py.
"""
import argparse
import datetime
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

import callbacks
import conic
import evaluation
import losses
import models
import paths
import rungate
import runlib
import trainer

# The detection task this entry point trains; it is the folder level inside experiments/, exports/ and scratch/.
TARGET = "cells"
# The name of this task in measures.toml and on an experiment's card.
TASK = "inflammatory-cell detection"
# Built-in defaults; a specification's [train] table overrides them and the command line overrides both.
DEFAULTS = dict(model="unet_resnet34", epochs=100, batch_size=16, lr=1e-3, weight_decay=1e-4, seed=0,
                checkpoint_every=500, heartbeat_every_s=5.0, score_every=5, bootstrap=1000, num_workers=2,
                amp=True, pretrained=True, augment=True, balanced=True, max_train=0, max_dev=0, max_steps=0)


def parse_bool(text):
    """Reads true/false (also yes/no, on/off, 1/0, any case) from a command-line value."""
    lowered = str(text).strip().lower()
    if lowered in ("true", "yes", "on", "1"):
        return True
    if lowered in ("false", "no", "off", "0"):
        return False
    raise argparse.ArgumentTypeError(f"{text!r} is not true or false")


def parse_args(argv=None):
    """Parses the command line; values from --spec's [train] table are the defaults. Unknown [train] keys are refused."""
    # 1. A first pass finds --spec before the real parser exists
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
    # 2. One option per default, typed from the default's value
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default=None, help="experiment specification (TOML); its [train] values are the defaults")
    parser.add_argument("--exp", default="exp-002", help="experiment folder, exp-NNN, or scratch for smoke runs")
    parser.add_argument("--run-id", default="run-001", help="run-NNN, or smoke-NNN inside scratch")
    parser.add_argument("--artifact-root", default=None, help="defaults to paths.artifact_root()")
    parser.add_argument("--data-dir", default=None,
                        help="folder holding the dataset folders; defaults to the artifacts folder's data/")
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    for name, value in defaults.items():
        kind = parse_bool if isinstance(value, bool) else type(value)
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=value)
    args = parser.parse_args(argv)
    if args.model not in models.MODEL_NAMES:
        parser.error(f"model {args.model!r} is not one of {list(models.MODEL_NAMES)}")
    return args


def set_seeds(seed):
    """Seeds Python, NumPy and torch so a run with the same arguments repeats."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def now_iso():
    """Returns the current UTC time as an ISO 8601 string, for the history files."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class ScoreLog(trainer.Callback):
    """Logs each epoch, appends it to metrics_history.jsonl, and saves best.pt when the four-class dev F1 improves."""

    def __init__(self, say, run_dir):
        """Takes the function that prints and logs a line, and the run folder; reads best.json when resuming."""
        self.say, self.run_dir = say, run_dir
        best = run_dir / "best.json"
        self.best = json.loads(best.read_text())["dev_mean_f1_target"] if best.is_file() else -1.0

    def on_epoch_end(self, state, metrics, model, optimizer):
        """Logs the epoch line and keeps the best model by the development four-class mean F1."""
        line = f"epoch {state.epoch} step={state.step} loss={metrics['train_loss']:.4f} ({metrics['epoch_seconds']:.0f}s)"
        if "dev_mean_f1_target" in metrics:
            line += f" dev_f1_4={metrics['dev_mean_f1_target']:.4f} dev_f1_6={metrics['dev_mean_f1_all']:.4f}"
            if metrics["dev_mean_f1_target"] > self.best:
                self.best = metrics["dev_mean_f1_target"]
                torch.save(model.state_dict(), self.run_dir / "best.pt")
                runlib.write_json_atomic(self.run_dir / "best.json", {"epoch": state.epoch, "step": state.step,
                                                                     "dev_mean_f1_target": self.best})
                line += " (best)"
        self.say(line)
        runlib.append_jsonl(self.run_dir / "metrics_history.jsonl",
                            evaluation.to_jsonable({"time": now_iso(), "epoch": state.epoch, "step": state.step, **metrics}))


def load_data(args, say):
    """Returns (images, centres, names, train positions, dev positions); the held-out test positions are never built."""
    folder = conic.ensure_data(args.data_dir)
    images, labels, names = conic.load_arrays(folder)
    assignment = conic.load_split(names)
    train_pos = conic.split_indices(names, assignment, "train")
    dev_pos = conic.split_indices(names, assignment, "dev")
    if args.max_train:
        train_pos = train_pos[:args.max_train]
    if args.max_dev:
        dev_pos = dev_pos[:args.max_dev]
    started = time.time()
    used = sorted(set(train_pos) | set(dev_pos))
    found = conic.all_centres(labels, used)
    centres = [None] * len(names)  # test patches keep None, so nothing can score them by mistake
    for i, c in zip(used, found):
        centres[i] = c
    images = np.array(images)  # copy the images (about 1 GB) out of the memory-mapped file into memory once
    say(f"data: {len(train_pos)} training and {len(dev_pos)} development patches, centres in {time.time() - started:.0f}s")
    return images, centres, names, train_pos, dev_pos


def run(args, images, centres, names, train_pos, dev_pos, say=print):
    """Trains (or resumes) and returns the metrics dict written to metrics.json. Data is passed in so tests can use
    small synthetic arrays."""
    # 1. Make the run folder, a seeded model and the optimizer
    root = Path(args.artifact_root) if args.artifact_root else paths.artifact_root()
    run_dir = paths.run_dir(args.exp, args.run_id, root, target=TARGET)
    if (run_dir / "DONE").is_file():
        # A finished run is never trained again by accident: relaunching it would retrain the tail and overwrite its
        # scores. A run stopped by --max-steps may continue when the new limit is higher (or 0, no limit).
        previous = json.loads((run_dir / "metrics.json").read_text())
        if not (previous.get("stopped_early") and (args.max_steps == 0 or args.max_steps > previous["steps"])):
            say(f"{args.exp}/{args.run_id} has already finished; delete its DONE file to train it again")
            return previous
        say(f"continuing {args.exp}/{args.run_id}, stopped at step {previous['steps']}")
        (run_dir / "DONE").unlink()
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    set_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.build_model(args.model, len(conic.CLASSES), args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    # 2. Files that describe the run are written on the first attempt only
    runlib.write_once(run_dir / "config.json", dict(vars(args)))
    runlib.write_once(run_dir / "env.json", runlib.environment_info(
        {"torch": torch.__version__, "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}))
    runlib.write_once(run_dir / "git.txt", runlib.read_code_version(paths.project_root()))
    # 3. Resume from the newest checkpoint when there is one, and record the attempt
    state, resume_from = trainer.TrainState(), runlib.latest_checkpoint(checkpoint_dir)
    checkpoints = callbacks.CheckpointCallback(checkpoint_dir, args.checkpoint_every, args.keep_checkpoints, scaler)
    if resume_from is not None:
        state = callbacks.CheckpointCallback.load(resume_from, model, optimizer, device, scaler)
        checkpoints.last = resume_from.name
        say(f"resumed from {resume_from.name} at step {state.step}")
    heartbeat = callbacks.HeartbeatCallback(run_dir / "heartbeat.json", args.heartbeat_every_s, lambda: checkpoints.last)
    say(f"start device={device} model={args.model} params={models.count_parameters(model)} epochs={args.epochs} batch={args.batch_size}")
    runlib.append_jsonl(run_dir / "attempts.jsonl", {"time": now_iso(), "event": "resume" if resume_from else "start",
                                                     "step": state.step, "device": str(device)})
    # 4. Train with the shared loop, scoring the development split every few epochs
    train_set = conic.ConicPatches(images, centres, train_pos, augment=args.augment, seed=args.seed)
    weights = train_set.draw_weights() if args.balanced else None
    score = lambda m: evaluation.score_model(m, images, centres, names, dev_pos, device)  # noqa: E731
    started = time.time()
    history, state, stopped_early = trainer.fit(
        model, optimizer, train_set, losses.centre_loss, args.epochs, args.batch_size, device, args.seed, state,
        [checkpoints, heartbeat, ScoreLog(say, run_dir)], weights, args.lr, score, args.score_every, args.max_steps,
        args.num_workers, args.amp, scaler)
    # 5. Score the best model (or the last, if no epoch was scored) with bootstrap intervals; export it; write DONE
    if (run_dir / "best.pt").is_file():
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    final = evaluation.score_model(model, images, centres, names, dev_pos, device, bootstrap=args.bootstrap)
    best = json.loads((run_dir / "best.json").read_text()) if (run_dir / "best.json").is_file() else {}
    metrics = {"run_id": args.run_id, "exp": args.exp, "model": args.model, "steps": state.step,
               "epochs_completed": state.epoch, "stopped_early": stopped_early, "best_epoch": best.get("epoch"),
               "seconds": round(time.time() - started, 1), "device": str(device), "seed": args.seed,
               "resumed_from": resume_from.name if resume_from else None, **final}
    runlib.write_json_atomic(run_dir / "metrics.json", evaluation.to_jsonable(metrics))
    evaluation.export_model(model, runlib.model_export_folder(args.exp, args.run_id, root, TARGET),
                            f"{args.exp}/{args.run_id}", {"best_epoch": best.get("epoch")})
    heartbeat.finish(state, history["step_loss"][-1] if history["step_loss"] else None, "done")
    runlib.append_jsonl(run_dir / "attempts.jsonl", {"time": now_iso(), "event": "stopped" if stopped_early else "finish",
                                                     "step": state.step})
    (run_dir / "DONE").write_text("finished\n")
    say(f"finished dev_f1_4={metrics['dev_mean_f1_target']:.4f} dev_f1_6={metrics['dev_mean_f1_all']:.4f}")
    return metrics


def is_plaque_run(argv):
    """Returns True when the command line names an experiment of the viral-plaques task (--exp plaques/...)."""
    for i, token in enumerate(argv):
        value = argv[i + 1] if token == "--exp" and i + 1 < len(argv) else token[6:] if token.startswith("--exp=") else None
        if value is not None:
            return value.startswith("plaques/")
    return False


def main(argv=None):
    """Command line entry point: loads the CoNIC data, then calls run(). A viral-plaques run goes to plaques/train.py,
    because the Colab launcher always starts this file."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if is_plaque_run(argv):
        from plaques import train as plaque_train
        return plaque_train.main(argv)
    args = parse_args(argv)
    root = Path(args.artifact_root) if args.artifact_root else paths.artifact_root()
    run_dir = paths.run_dir(args.exp, args.run_id, root, target=TARGET)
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

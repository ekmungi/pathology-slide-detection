"""The test script (the evaluation variant of stage 5): scores finished models on test or validation data and trains nothing.

It is the only script that loads test data. The settings file's [evaluate] table says role = "test" or "validation"
and names the data parts, the models with their files and checksums, the groups, the targets and the cut-offs. The
script checks every reason to refuse first and writes nothing before that. It then counts the readings of each test
part (the readings listed by hand in specs/earlier_test_readings.toml plus the earlier test runs below experiments/),
compares the items with each model's training run, and writes the describing files with run.json last. Only then
are the items loaded: a test run that crashes afterwards has been counted. Predictions are saved before the scores
are calculated from them, so a failed scoring loses no reading and can be repeated from the file. Before the run
folder exists, the experiment's card.json must allow the run, and a test run needs a card for a test reading and
targets equal to the agreed measures in measures.toml (rungate.py).

The project's own evaluation.py does the work that depends on the data and model: describe(table, root) returns the
rundata.Part objects without opening an item, load_model(entry, folder, device) the model, predict(table, model,
part, progress, root=...) one row per item, and score(table, rows_by_model, part) the results and confusion matrices.

Reads: the command line (--spec, --exp, --run-id, --artifact-root), the settings file, the card and measures.toml, the model files, the readings
listed by hand, the run.json files and items.jsonl below experiments/, and the data through evaluation.py.
Writes or returns: <artifact-root>/<exp>/<run-id>/: config.json, env.json, git.txt, packages.txt, specification.toml,
items.jsonl, attempts.jsonl, run.json, heartbeat.json, run_eval.log, predictions/<role>.<model>.jsonl.gz with
the maps of its answers beside it (runmaps.py), metrics.json and DONE; exit code 0 when the run finished.
Used by: a Colab machine or this computer, for a run whose settings say pipeline = "evaluate", started by
launch_run.py like train.py; and tests/test_run_eval.py.
"""
import argparse
import importlib
import os
import sys
import time
from pathlib import Path

import evalrun
import paths
import rundata
import runformat
import runlib
import rungate
import runmaps
import runstart

HAND_READINGS = Path("specs") / "earlier_test_readings.toml"   # in the project's code, so Colab has it after the clone


def parse_args(argv=None):
    """Parses the command line; --spec is required because the models, data and targets come from its [evaluate] table."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, help="settings file (TOML) with an [evaluate] table")
    parser.add_argument("--exp", default="exp-001", help="experiment folder, exp-NNN, or scratch for trials")
    parser.add_argument("--run-id", default="run-001", help="run-NNN, or smoke-NNN inside scratch")
    parser.add_argument("--artifact-root", default=None, help="defaults to paths.artifact_root()")
    return parser.parse_args(argv)


def artifact_root(args):
    """Returns the artifacts folder: --artifact-root when given, else paths.artifact_root()."""
    return Path(args.artifact_root) if args.artifact_root else paths.artifact_root()


def run_folder(args):
    """Returns the run folder for the arguments, after checking the experiment and run names."""
    return paths.run_dir(args.exp, args.run_id, artifact_root(args))


def _next_run(folder):
    """Returns the run number after the highest one in the experiment folder, such as run-004."""
    numbers = [int(path.name[4:]) for path in folder.parent.glob("run-[0-9][0-9][0-9]")]
    return f"run-{max(numbers, default=0) + 1:03d}"


def refuse_place(args, folder, root, test):
    """Refuses a folder of the older scripts, and for a test run: scratch, a used run number and an unsynced folder."""
    runstart.refuse_old_folder(folder)
    if not test:
        return
    if args.exp == paths.SCRATCH:
        raise SystemExit('A test run cannot run in scratch, whose folders may be deleted with the reading in them. '
                         'Use role = "validation" for a trial, or an exp-NNN folder for the test.')
    if (folder / runstart.RUN_FILE).exists():
        raise SystemExit(f"{args.exp}/{args.run_id} already holds a test run, which counts as a reading even when it "
                         f"failed. Start this test under the next run number, {_next_run(folder)}.")
    named = args.artifact_root is not None or bool(os.environ.get("ARTIFACT_ROOT"))
    if not named and not paths.is_synced(root):
        raise SystemExit("The artifacts folder is not synced by Google Drive (is Drive connected?), so this reading "
                         "could not be counted later. Connect Drive, or name the folder with --artifact-root or "
                         "ARTIFACT_ROOT if it is meant.")


def _device():
    """Returns the device to predict on: the graphics card when torch sees one, else the processor."""
    try:
        import torch
    except ImportError:
        return "cpu"
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _scored_part(parts):
    """Returns the part the scores belong to: the only part of the role, or all its parts taken together."""
    if len(parts) == 1:
        return parts[0]
    join = lambda values: " + ".join(dict.fromkeys(values))
    return rundata.Part(join(p.dataset for p in parts), join(p.part for p in parts), parts[0].role,
                        tuple(pair for part in parts for pair in part.items),
                        " and ".join(dict.fromkeys(p.unit_kind for p in parts)), None)


def _report(run, say):
    """Logs what the run reads: counts, readings and shared items, never a file name or an item key."""
    role = run["headline"]["role"]
    parts = run["data"][role]
    say(f"{run['kind']} run: {len(run['models'])} models, {sum(p['items'] for p in parts)} items in {len(parts)} parts")
    for part in run["data"]["test"]:
        say(f"{part['dataset']} {part['part']}: {part['items']} items, reading {part['reading']}")
    for entry in run["overlap"]:
        if entry["items"] is None:
            say(f"model {entry['model']}: its {entry['role']} items are not known, so shared items are not counted")
        elif entry["items"] or entry["units"]:
            say(f"warning: model {entry['model']} shares {entry['items']} items and {entry['units']} units with its "
                f"{entry['role']} data, so its score here may be too good")


def _predict(project, table, parts, root, folder, progress):
    """Predicts every part with every model, saves each model's rows, and returns the rows read back from the files."""
    device, saved = _device(), {}
    total, done = sum(len(part.items) for part in parts) * len(table["models"]), 0
    for entry in table["models"]:
        model = project.load_model(entry, evalrun.model_folder(entry, root), device)
        rows = []
        for part in parts:
            offset = done
            rows += project.predict(table, model, part, lambda d, t, at=offset: progress(at + d, total), root=root)
            done = offset + len(part.items)
        path = folder / "predictions" / f"{table['role']}.{entry['name']}.jsonl.gz"
        runmaps.write_predictions(path, rows)  # saved before scoring, so a failed scoring can be repeated from it
        saved[entry["name"]] = path
    return {name: rundata.read_predictions(path) for name, path in saved.items()}


def _finish(project, table, run, parts, root, folder, say):
    """Predicts, saves the predictions, scores, judges the targets and writes metrics.json and DONE; returns the metrics.

    Any error removes metrics.json and DONE (an error in the last writes would leave them), then writes the heartbeat
    "failed" and a "failed" line in attempts.jsonl, and is raised again.
    """
    beat, scored, started = folder / "heartbeat.json", [0], time.time()

    def progress(done, total):
        """Records that `done` of `total` predictions are made: moves the heartbeat and logs a line."""
        scored[0] = done
        runlib.write_heartbeat(beat, done, 0, None, None, "running")
        say(f"scored {done} of {total}")

    try:
        # 1. The heartbeat says "running" before the old results go, then predict and score from the saved rows
        runstart.clear_old_results(folder, lambda: runlib.write_heartbeat(beat, 0, 0, None, None, "running"))
        rows_by_model = _predict(project, table, parts, root, folder, progress)
        scores = project.score(table, rows_by_model, _scored_part(parts))
        # 2. One verdict per target, and metrics.json only when it passes the check
        metrics = {"format": runformat.FORMAT, "status": "finished", "reason": None, "ended": runstart.now_iso(),
                   "seconds": round(time.time() - started, 1), "steps": None, "epochs_completed": None, "model": None,
                   "results": scores["results"], "confusion": scores["confusion"],
                   "verdicts": evalrun.verdicts(run, scores["results"])}
        problems = runformat.check_metrics(runstart.plain(metrics), run)
        if problems:
            raise ValueError("the results do not pass the check:\n  " + "\n  ".join(problems))
        runlib.write_json_atomic(folder / "metrics.json", metrics)
        runlib.write_heartbeat(beat, scored[0], 0, None, None, "done")
        runlib.append_jsonl(folder / "attempts.jsonl", {"time": runstart.now_iso(), "event": "finish"})
        (folder / "DONE").write_text("finished\n")
    except BaseException as error:
        runstart.remove_finished(folder)   # an error after metrics.json was written must not leave a claimed result
        runlib.write_heartbeat(beat, scored[0], 0, None, None, "failed")
        runlib.append_jsonl(folder / "attempts.jsonl", {"time": runstart.now_iso(), "event": "failed",
                                                        "error": f"{type(error).__name__}: {error}"})
        raise
    # 3. The log gets the headline scores and the verdicts, never an item
    for result in metrics["results"]:
        if (result["name"], result["group"]) == (run["headline"]["name"], "all"):
            low, high = result["interval"]["low"], result["interval"]["high"]
            shown = "no interval (fewer than two units)" if low is None else f"95% interval {low:.4f} to {high:.4f}"
            say(f"{result['model']} {result['name']} = {result['value']:.4f}, {shown}")
    for found in metrics["verdicts"]:
        say(f"target {found['name']} ({found['group']}) {found['target']}: {found['result']}")
    say(f"finished in {metrics['seconds']} s")
    return metrics


def run(args, project, say=print):
    """Checks, counts, describes, then scores; returns the metrics dict that went into metrics.json.

    `project` is the project's evaluation module (main() imports evaluation.py), or a stand-in in the tests.
    """
    # 1. The settings and every refusal that needs no data, before anything is written
    folder, root = run_folder(args), artifact_root(args)
    task, table = evalrun.read_table(runlib.load_spec(args.spec))
    test = table["role"] == "test"
    refuse_place(args, folder, root, test)
    evalrun.check_models(table["models"], root)
    hand = rundata.load_hand_readings(paths.project_root() / HAND_READINGS) if test else []
    # 2. Describe the parts, count the readings and the shared items, build the description and check it
    parts = project.describe(table, root)
    evalrun.check_roles(parts, table["role"])   # a validation run never reads a part described as test data
    code, uncommitted = runstart.code_state(paths.project_root())
    run_doc = runstart.plain(evalrun.build_run(
        task=task, table=table, args=args, parts=parts, entries=evalrun.test_entries(parts, root, hand) if test else [],
        overlaps=evalrun.overlap(table["models"], parts, root), started=runstart.start_time(), uncommitted=uncommitted))
    config = {**vars(args), "evaluate": table}
    runstart.refuse_bad_start(folder, run_doc, config)
    # 3. Write the describing files with run.json last; from here on the reading counts
    gpu = runstart.gpu_name()
    runstart.write_start(folder, run=run_doc, config=config, env=runlib.environment_info({"gpu": gpu}), code=code,
                         spec_path=args.spec, parts=parts, attempt={"code": code, "gpu": gpu})
    _report(run_doc, say)
    # 4. Predict, save, score
    return _finish(project, table, run_doc, parts, root, folder, say)


def main(argv=None):
    """Command line entry point: imports the project's evaluation.py, opens run_eval.log, then calls run()."""
    # 1. Find the project's evaluation module, with a clear message when the project has none yet
    args = parse_args(argv)
    try:
        project = importlib.import_module("evaluation")
    except ModuleNotFoundError as exc:
        if exc.name != "evaluation":
            raise  # evaluation.py exists but imports something missing; show that error as it is
        raise SystemExit("run_eval.py needs evaluation.py with describe, load_model, predict and score; this project "
                         "has none yet") from exc
    # 2. The experiment's card must allow the run, before the run folder exists, so a refusal leaves no folder
    folder = run_folder(args)
    task, table = evalrun.read_table(runlib.load_spec(args.spec))
    notes = rungate.check(folder, task=task, kind=table["role"], targets=table["targets"])
    # 3. Open the log, then run
    folder.mkdir(parents=True, exist_ok=True)
    log = open(folder / "run_eval.log", "a", buffering=1)  # line-buffered, so each line reaches the file at once

    def say(message):
        """Prints a message and appends it, with the time, to run_eval.log."""
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log.write(line + "\n")

    for note in notes:
        say(note)
    run(args, project, say)
    return 0


if __name__ == "__main__":
    sys.exit(main())

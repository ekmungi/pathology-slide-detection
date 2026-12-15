"""The start that the training script and the test script share: the refusals, the describing files and run.json.

A run folder in the run format starts with run.json, written once and last, after every reason to refuse the start
was checked. Before it come config.json, env.json, git.txt, packages.txt (every installed package and its version),
specification.toml (a byte copy of the settings file), items.jsonl and the start or resume line of attempts.jsonl.
A refused start writes nothing into the run folder, so a finished run is never marked failed by accident. A second
start under the same run number builds run.json and config.json again and stops on any difference except the time,
the code version and the settings that only control trials and saving. An accepted start then writes the heartbeat
"running" and removes the results of the earlier attempt, and a failed attempt removes its own metrics.json and DONE.
This file imports no torch and no scoring library, so the test script's refusals work without them.

Reads: the run folder (run.json, config.json, heartbeat.json), the settings file, the code folder (its commit and
whether it has uncommitted changes) and the installed packages.
Writes or returns: the describing files and run.json, the heartbeat and the attempts line of a start, the removal of
old results and of a failed attempt's metrics.json and DONE; refusals as SystemExit with a message that says what to do.
Used by: run_eval.py, train.py and trainformat.py, and tests/test_run_eval.py, test_parity.py and
test_train_format.py.
"""
import datetime
import hashlib
import json
import shutil
import subprocess
from importlib import metadata
from pathlib import Path

import runformat
import rundata
import runlib

RUN_FILE = "run.json"
OLD_RESULTS = ("DONE", "metrics.json", "best.pt", "final.pt")   # files of an earlier attempt; predictions/ goes too
FINISHED = ("DONE", "metrics.json")   # the files that say a run finished; a failed attempt holds neither


def now_iso():
    """Returns the current UTC time as an ISO 8601 string, in the format of the history files."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def start_time():
    """Returns the current UTC time with microseconds, for the started field of run.json.

    The recount on this computer counts the test runs that started before a run, so two test runs that start in the
    same second must still have an order; the seconds of the history files would make them equal.
    """
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds")


def refuse_old_folder(run_dir):
    """Refuses a folder that holds a heartbeat but no run.json: it comes from the older scripts and stays as it is."""
    run_dir = Path(run_dir)
    if (run_dir / "heartbeat.json").exists() and not (run_dir / RUN_FILE).exists():
        raise SystemExit(f"The folder {run_dir.parent.name}/{run_dir.name} holds a run of the older scripts (a "
                         f"heartbeat and no run.json). It stays as it is; start this run under a new run number.")


def code_state(code_dir):
    """Returns (code version, uncommitted changes) of the code folder.

    The version is git.txt's text: code_version.txt, else the git commit, else "unknown". Uncommitted changes is
    True or False from git, and None when the code was copied without git, because then nobody can tell.
    """
    version = runlib.read_code_version(code_dir)
    if (Path(code_dir) / "code_version.txt").is_file():
        return version, None
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=code_dir, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return version, None
    return version, (bool(out.stdout.strip()) if out.returncode == 0 else None)


def gpu_name():
    """Returns the name of the graphics card, or None without one or without torch."""
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def packages():
    """Returns the installed packages as sorted "name==version" lines, one per package."""
    found = {f"{dist.metadata['Name']}=={dist.version}" for dist in metadata.distributions() if dist.metadata["Name"]}
    return "".join(line + "\n" for line in sorted(found, key=str.lower))


def sha256_of(path):
    """Returns the SHA-256 checksum of a file, read in blocks so a large model file needs little memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def plain(document):
    """Returns the document as JSON would read it back, so a date or a tuple compares equal to its saved form."""
    return json.loads(json.dumps(document, default=str))


def refuse_bad_start(run_dir, run, config):
    """Checks run.json before anything is written, and a second start against the saved description.

    Raises SystemExit naming every problem of run.json, or every field in which run.json or config.json differs from
    the saved one (except runformat.RESUME_IGNORED), so a later start cannot contradict the description.
    """
    problems = runformat.check_run(plain(run))
    if problems:
        raise SystemExit("The run cannot start, because its description is incomplete:\n  " + "\n  ".join(problems))
    run_dir = Path(run_dir)
    if not (run_dir / RUN_FILE).exists():
        return
    found = []
    for name, new in ((RUN_FILE, run), ("config.json", config)):
        old = json.loads((run_dir / name).read_text(encoding="utf-8")) if (run_dir / name).exists() else {}
        found += [f"{name}: {path}" for path in runformat.differences(old, plain(new), runformat.RESUME_IGNORED)]
    if found:
        raise SystemExit("This start differs from the run saved under the same number in:\n  " + "\n  ".join(found)
                         + "\nStart the run under a new run number to change these.")


def write_start(run_dir, *, run, config, env, code, spec_path, parts, attempt):
    """Writes the describing files, the attempts line and run.json last; returns True for a first start.

    Args:
        run_dir: the run folder, which may hold only a log file.
        run, config, env: the documents of run.json, config.json and env.json.
        code: the code version for git.txt.
        spec_path: the settings file, copied byte for byte into specification.toml.
        parts: the rundata.Part objects whose items go into items.jsonl.
        attempt: the fields of the attempts.jsonl line besides the time and the event.

    A folder without run.json gets every describing file again, because an earlier start was refused or stopped
    before run.json. A folder with run.json keeps them and gets a "resume" line.
    """
    run_dir = Path(run_dir)
    first = not (run_dir / RUN_FILE).exists()
    run_dir.mkdir(parents=True, exist_ok=True)
    if first:
        runlib.write_json_atomic(run_dir / "config.json", config)
        runlib.write_json_atomic(run_dir / "env.json", env)
        (run_dir / "git.txt").write_text(code + "\n", encoding="utf-8")
        (run_dir / "packages.txt").write_text(packages(), encoding="utf-8")
        shutil.copyfile(spec_path, run_dir / "specification.toml")
        rundata.write_items(run_dir / "items.jsonl", parts)
    runlib.append_jsonl(run_dir / "attempts.jsonl",
                        {"time": now_iso(), "event": "start" if first else "resume", **attempt})
    if first:
        runlib.write_json_atomic(run_dir / RUN_FILE, run)  # last, so its presence means every other file is there
    return first


def clear_old_results(run_dir, heartbeat):
    """Writes the heartbeat "running" with `heartbeat()`, then removes DONE, metrics.json, best.pt, final.pt and
    predictions/ of an earlier attempt, so the status never shows the old attempt's result for the new one."""
    run_dir = Path(run_dir)
    heartbeat()
    for name in OLD_RESULTS:
        (run_dir / name).unlink(missing_ok=True)
    shutil.rmtree(run_dir / "predictions", ignore_errors=True)


def remove_finished(run_dir):
    """Removes DONE and metrics.json on the failure path, before the "failed" status is written.

    An error after metrics.json was written (in the heartbeat, the attempts line or DONE) must not leave a failed run
    that claims a result. The kept model and the predictions stay, so a start under the same number repeats only the
    last steps. A file that cannot be removed, as when Drive has gone, is left: the failure is still recorded and the
    original error raised, because that error says what went wrong.
    """
    for name in FINISHED:
        try:
            (Path(run_dir) / name).unlink(missing_ok=True)
        except OSError:
            pass  # the caller records the failure and raises the error that ended the run

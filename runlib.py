"""Small helpers for run folders, heartbeat files, checkpoint discovery and run history, with no torch dependency so they can be tested anywhere.

Reads: run folders and their files (heartbeat.json, checkpoints, JSON-lines histories), the code version from
code_version.txt or git, and experiment specifications in TOML.
Writes or returns: JSON files written atomically, files written once, lines appended to history files, the heartbeat,
and the checkpoint list with old checkpoints removed.
Used by: train.py, run_eval.py and callbacks.py, and tests/test_runlib.py, test_runlib_history.py, test_callbacks.py,
test_parity.py and test_run_eval.py.
"""
import json
import os
import platform
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import paths

# Matches checkpoint file names such as checkpoint-00000300.pt and captures the step number.
CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(\d+)\.pt$")


def model_export_folder(exp, run_id, root=None, target=None):
    """Returns the folder a finished run's packaged model belongs in.

    A real run's model is a product other things read, such as the viewer, so it goes to
    exports/[<target>/]models/<id>, where the id is <target>-<exp>-<run> in a project that has targets. A smoke run's
    model is throwaway, so it stays inside the scratch run folder it came from and never reaches exports/.

    Args:
        exp: the experiment folder, exp-NNN or "scratch".
        run_id: the run folder, run-NNN or smoke-NNN.
        root: the artifacts folder; defaults to paths.artifact_root().
        target: the detection task, for a project that has several.

    Returns:
        The folder to write the packaged model into. It is not created here.
    """
    if exp == paths.SCRATCH:
        return paths.run_dir(exp, run_id, root, target=target) / "model"
    model_id = f"{target}-{exp}-{run_id}" if target else f"{exp}-{run_id}"
    return paths.model_export_dir(model_id, root, target=target)


def write_json_atomic(path, payload):
    """Writes payload as JSON to path through a temporary file, so a reader never sees a half-written file.

    Args:
        path: destination file path (str or Path).
        payload: any JSON-serialisable object.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")  # default=str writes paths and dates as text
    os.replace(tmp, path)  # one move, so a reader sees the old file or the new one, never half of one


def write_once(path, content):
    """Writes content (text, or any JSON-serialisable object) to path only if it does not exist; returns True when written.

    Used for the files that describe a run and must never change after it starts: config, environment, code version.
    """
    path = Path(path)
    if path.exists():
        return False
    if isinstance(content, str):
        path.write_text(content if content.endswith("\n") else content + "\n", encoding="utf-8")
    else:
        write_json_atomic(path, content)
    return True


def append_jsonl(path, payload):
    """Appends payload as one JSON line to path, creating the file when needed; history files only ever grow.

    A last line without its line end, left by a machine lost while writing it, stays on its own line, so it never
    swallows the new one.
    """
    with open(path, "a+b") as handle:   # append mode writes at the end whatever position the read below leaves
        size = handle.seek(0, os.SEEK_END)
        cut_off = False
        if size:
            handle.seek(size - 1)
            cut_off = handle.read(1) != b"\n"
        handle.write((("\n" if cut_off else "") + json.dumps(payload, default=str) + "\n").encode("utf-8"))


def read_jsonl(path):
    """Returns the list of objects in a JSON-lines file, or an empty list when it does not exist."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in lines if line.strip()]


def read_code_version(code_dir):
    """Returns the code version: the contents of code_version.txt in code_dir, else the git commit, else "unknown"."""
    # 1. A marker file wins, for a copy of the code made without its .git folder
    marker = Path(code_dir) / "code_version.txt"
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip() or "unknown"
    # 2. Otherwise ask git; a missing git or a folder outside a repository gives "unknown", never a crash
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=code_dir, capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def environment_info(extra=None):
    """Returns a dict describing the machine: Python version, platform, and any extra entries (torch version, device)."""
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    info.update(extra or {})
    return info


def write_heartbeat(path, step, epoch, loss, last_checkpoint, status, now=None):
    """Writes the heartbeat file that tells an observer what the run is doing and how recently.

    Args:
        path: heartbeat file path.
        step: global training step reached.
        epoch: current epoch number, counting from 0.
        loss: latest training loss, or None before the first step.
        last_checkpoint: file name of the newest checkpoint, or None.
        status: "running", "done" or "failed".
        now: unix time to record; defaults to the current time (a parameter so tests can fix it).
    """
    write_json_atomic(path, {
        "step": step,
        "epoch": epoch,
        "loss": loss,
        "last_checkpoint": last_checkpoint,
        "status": status,
        "time": time.time() if now is None else now,
    })


def read_heartbeat(path):
    """Returns the heartbeat dict, or None when the file is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def heartbeat_age(heartbeat, now=None):
    """Returns seconds since the heartbeat was written, or None when there is no heartbeat."""
    if heartbeat is None:
        return None
    return (time.time() if now is None else now) - heartbeat["time"]


def checkpoint_path(run_dir, step):
    """Returns the checkpoint path for a step; the zero padding keeps names sorted by step."""
    return Path(run_dir) / f"checkpoint-{step:08d}.pt"


def list_checkpoints(run_dir):
    """Returns (step, path) pairs for every checkpoint in run_dir, oldest first."""
    found = []
    for entry in Path(run_dir).glob("checkpoint-*.pt"):
        match = CHECKPOINT_PATTERN.match(entry.name)  # skips a look-alike whose name holds no step number
        if match:
            found.append((int(match.group(1)), entry))
    return sorted(found)


def latest_checkpoint(run_dir):
    """Returns the newest checkpoint path in run_dir, or None when there is none."""
    found = list_checkpoints(run_dir)
    return found[-1][1] if found else None


def prune_checkpoints(run_dir, keep, protect=frozenset()):
    """Deletes all but the newest `keep` checkpoints and the protected ones, and returns the removed paths.

    Args:
        run_dir: folder holding the checkpoints.
        keep: how many of the newest checkpoints to keep; must be at least 1.
        protect: file names that are kept whatever their age, such as the checkpoint of the best epoch.
    """
    if keep < 1:
        raise ValueError("keep must be at least 1")
    found = list_checkpoints(run_dir)
    removed = [path for _, path in found[:-keep] if path.name not in protect]
    for path in removed:
        path.unlink()
    return removed


def attempt_number(attempts_path):
    """Returns how often the run was started, counting its "start" and "resume" lines in attempts.jsonl; 0 before the first start.

    A line that is not JSON, such as one cut off when a machine was lost, is skipped, so it can never stop a resume.
    """
    try:
        lines = Path(attempts_path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return 0
    count = 0
    for line in lines:
        try:
            event = json.loads(line).get("event") if line.strip() else None
        except (json.JSONDecodeError, AttributeError):   # a cut-off line, or a value that is not an object
            continue
        count += event in ("start", "resume")
    return count


def write_epoch_file(run_dir, epoch, attempt, payload):
    """Writes one epoch's numbers to epochs/epoch-NNNN.attempt-NN.json, only if that file does not exist; returns True when written.

    Drive delivers a file that keeps changing only after the run ends, and a file that is written once within seconds. These files
    are therefore what another computer can watch while the run continues.

    Args:
        run_dir: the run folder.
        epoch: the number of the finished epoch, as in metrics_history.jsonl.
        attempt: which start of the run this is (see attempt_number), so a resumed run that repeats an epoch writes a new file.
        payload: the epoch's numbers, the same object as its line in metrics_history.jsonl.
    """
    folder = Path(run_dir) / "epochs"
    folder.mkdir(parents=True, exist_ok=True)
    return write_once(folder / f"epoch-{epoch:04d}.attempt-{attempt:02d}.json", payload)


def load_spec(path):
    """Reads an experiment specification written in TOML and returns it as a dict."""
    with open(path, "rb") as handle:  # tomllib reads bytes
        return tomllib.load(handle)

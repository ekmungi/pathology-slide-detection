"""Images added from the viewer's plus button: folders and pictures listed where they are, without copying.

The list of added paths lives in data/.sources.json, so it survives a restart. The paths come from the
standard Windows dialog, which the server opens on its own computer (slideviewer.dialog); the page only
asks for the dialog and never sends a path.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

from slideviewer.images import PICTURE_SUFFIXES, SLIDE_SUFFIXES, ImageInfo

log = logging.getLogger(__name__)

SOURCES_FILE = ".sources.json"  # hidden, so the data folder's own scan skips it
DIALOG_SECONDS = 600  # how long the dialog may stay open before the request gives up
SUFFIXES = SLIDE_SUFFIXES | PICTURE_SUFFIXES
_dialog_lock = threading.Lock()  # one dialog at a time


class DialogBusy(RuntimeError):
    """A dialog is already open."""


class SourcesUnreadable(RuntimeError):
    """The list of added paths exists but cannot be read, so adding to it would lose what it holds."""


@dataclass(frozen=True)
class Added:
    """What adding paths did: how many images are new, and each refused path with the reason."""

    added: int
    refused: list[str] = field(default_factory=list)


def _read_strict(data_dir: Path) -> list[dict]:
    """The added paths, as [{"task", "path"}]; raises SourcesUnreadable when the file cannot be read."""
    path = Path(data_dir) / SOURCES_FILE
    if not path.is_file():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        return [{"task": str(e["task"]), "path": str(e["path"])} for e in entries]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SourcesUnreadable(
            f"The list of added images, {path}, cannot be read ({error}). Correct the file or delete it."
        ) from None


def read_sources(data_dir: Path) -> list[dict]:
    """The added paths, as [{"task", "path"}]; an unreadable file is logged and read as empty."""
    try:
        return _read_strict(data_dir)
    except SourcesUnreadable as error:
        log.warning("%s No added images are listed meanwhile.", error)
        return []


def _images_in(entry: dict) -> list[ImageInfo]:
    """The images an added path holds: every supported file in a folder (hidden folders skipped), or the file."""
    path, task = Path(entry["path"]), entry["task"]
    if path.is_file():
        return [_info(path, task, path.name)] if path.suffix.lower() in SUFFIXES else []
    if not path.is_dir():
        return []  # moved or deleted since it was added
    found = []
    for file in sorted(path.rglob("*")):
        relative = file.relative_to(path).as_posix()
        if relative.startswith(".") or "/." in relative or not file.is_file() or file.suffix.lower() not in SUFFIXES:
            continue
        found.append(_info(file, task, f"{path.name}/{relative}"))
    return found


def _info(path: Path, task: str, label: str) -> ImageInfo:
    """An added image: its id comes from its task and full path, so it differs from any image in the data
    folder, and one picture added to two tasks is listed in both."""
    image_id = hashlib.sha1(f"added:{task}:{path.resolve().as_posix()}".encode()).hexdigest()[:10]
    return ImageInfo(id=image_id, name=f"{task}/{label}", path=path, task=task)


def list_added(data_dir: Path) -> list[ImageInfo]:
    """Every image the added paths hold, each once, in the order the paths were added."""
    seen, images = set(), []
    for entry in read_sources(data_dir):
        for info in _images_in(entry):
            if info.id not in seen:
                seen.add(info.id)
                images.append(info)
    return images


def _refusal(path: Path, data_dir: Path) -> str | None:
    """Why a path cannot be added, or None when it can."""
    if not path.is_absolute():
        return f"{path}: not a full path"
    if not path.exists():
        return f"{path}: not found"
    if path.is_file() and path.suffix.lower() not in SUFFIXES:
        return f"{path.name}: not a picture or a slide the viewer can open"
    if path.resolve().is_relative_to(Path(data_dir).resolve()):
        return f"{path.name}: already in the viewer's data folder"
    if Path(data_dir).resolve().is_relative_to(path.resolve()):
        return f"{path.name}: holds the viewer's data folder, whose images are listed already"
    return None


def add_sources(data_dir: Path, task: str, paths: list[Path]) -> Added:
    """Add folders and pictures to a task and store the list; returns how many images are new.

    Raises SourcesUnreadable when the stored list cannot be read, rather than replace it.
    """
    data_dir = Path(data_dir)
    entries = _read_strict(data_dir)
    known = {i.id for i in list_added(data_dir)}
    stored = {(e["task"], e["path"]) for e in entries}
    refused, new_entries = [], []
    for path in (Path(p) for p in paths):
        reason = _refusal(path, data_dir)
        if reason:
            refused.append(reason)
            continue
        entry = {"task": task, "path": str(path.resolve())}
        if (entry["task"], entry["path"]) not in stored:
            stored.add((entry["task"], entry["path"]))
            new_entries.append(entry)
    if new_entries:
        target = data_dir / SOURCES_FILE
        partial = target.with_name(SOURCES_FILE + ".part")
        partial.write_text(json.dumps(entries + new_entries, indent=2), encoding="utf-8")
        partial.replace(target)  # a reader never sees half a file
    fresh = {i.id for e in new_entries for i in _images_in(e)} - known
    return Added(added=len(fresh), refused=refused)


def choose_paths(kind: str) -> list[Path]:
    """Open the standard dialog for a folder or pictures in its own process; [] when it is cancelled.

    Raises DialogBusy when a dialog is already open and RuntimeError when the dialog cannot open.
    """
    if not _dialog_lock.acquire(blocking=False):
        raise DialogBusy("A dialog to add images is already open. Look for it behind the browser.")
    try:
        done = subprocess.run(
            [sys.executable, "-m", "slideviewer.dialog", kind], capture_output=True, text=True, timeout=DIALOG_SECONDS
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("The dialog was open too long and was closed. Press the plus button again.") from None
    finally:
        _dialog_lock.release()
    if done.returncode != 0:
        log.error("the dialog failed: %s", done.stderr.strip())
        raise RuntimeError("The dialog to add images could not open on this computer.")
    return [Path(p) for p in json.loads(done.stdout or "[]")]

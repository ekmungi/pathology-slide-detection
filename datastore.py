"""The data store: how a dataset reaches the machine a run reads it on, in one of two modes set by its source note.

Every dataset is a folder under the artifacts folder's data/, holding source.md, raw/ and prepared/. The note says
which mode it is in, and the mode says who fills raw/:

fetch: public data with direct links. The data store downloads the note's links into raw/ when raw/ is empty.
store: data behind a login or too large to download per machine. A person puts the files in raw/ once.

In both modes raw/ is checked against the note before a run reads it, so a missing, changed or unlisted file stops
the run naming the file. prepared/ holds the unpacked or converted copy, rebuilt from raw/ by the project's own
prepare function, and is kept only while it holds fewer than PREPARED_FILE_LIMIT files: a larger set is prepared on
a Colab machine's own disk, which has room for it and reads it far faster than the Drive mount.

One writer per side: only this computer writes data/. A Colab machine copies a dataset from Drive to its own disk,
or downloads it there when Drive holds only the note, and never writes into Drive's data/. Credentials are never
stored: a dataset behind a login is downloaded by the person who holds the login and put in raw/ in store mode.

Reads: a dataset folder in Drive's data/ with its source note, and in fetch mode the links the note lists.
Writes or returns: in fetch mode the files of raw/; on a Colab machine the machine's own copy of raw/; prepared/
through the project's prepare function; and a Dataset saying where a run should read.
Used by: data.py, train.py (MODES, for --data-mode), tests/test_datastore_modes.py, tests/test_datastore_unpack.py
and tests/test_data_modes.py.
"""
import hashlib
import shutil
import stat
import tarfile
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import paths
import sourcenote

MODES = sourcenote.MODES                 # ("fetch", "store"), the two modes described above
PREPARED_FILE_LIMIT = 5000               # prepared/ is kept only below this many files, to spare Drive and Colab
BUILT_MARKER = ".prepared-from"          # written last in prepared/, naming the raw/ files it was built from
_PART_SUFFIX = ".part"                   # a download in progress, renamed only after its checksum matches
_SCHEMES = ("http", "https")             # the only schemes the built-in downloader will open

sha256_of = sourcenote.sha256_of         # re-exported, because a project's prepare function often needs it


class DatasetMissing(RuntimeError):
    """Raised when a store-mode dataset's raw/ is empty; the message says how to put the files there."""


class ChecksumMismatch(RuntimeError):
    """Raised when the files of raw/ do not match the source note; the message names every file at fault."""


class ModeDisagreement(RuntimeError):
    """Raised when the mode the caller asked for is not the mode the dataset's note gives."""


class NoteDisagreement(RuntimeError):
    """Raised when a fetch note's download links and its file list do not describe the same set of files."""


class PreparedTooLarge(RuntimeError):
    """Raised when prepared/ holds too many files to keep on this computer; it says to prepare it on Colab."""


@dataclass(frozen=True)
class Dataset:
    """Where a run reads one dataset: the folder on this machine, its raw/ and its prepared/."""
    name: str
    folder: Path
    raw: Path
    prepared: Path


# --- Unpacking an archive, for a project's prepare function ---


def _inside(target, member_name):
    """Checks that an archive member lands inside `target`; raises ValueError when it would escape."""
    destination = (target / member_name).resolve()
    if target.resolve() not in destination.parents and destination != target.resolve():
        raise ValueError(f"archive member {member_name!r} would be written outside the target folder")


def _vet_zip(target, bundle):
    """Raises ValueError for a zip entry that escapes target, is a symbolic link, or is any other special file.

    Zip keeps the Unix file type in the high 16 bits of external_attr; 0 means the archive recorded no type.
    """
    for info in bundle.infolist():
        _inside(target, info.filename)
        kind = stat.S_IFMT(info.external_attr >> 16)
        if kind == stat.S_IFLNK:
            raise ValueError(f"archive member {info.filename!r} is a link, which is not allowed")
        if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ValueError(f"archive member {info.filename!r} is a special file, not a regular file or folder")


def _vet_tar(target, bundle):
    """Raises ValueError for a tar member that escapes target, is a link, or is not a regular file or folder."""
    for member in bundle.getmembers():
        _inside(target, member.name)
        if member.issym() or member.islnk():
            raise ValueError(f"archive member {member.name!r} is a link, which is not allowed")
        if not (member.isreg() or member.isdir()):
            raise ValueError(f"archive member {member.name!r} is a special file, not a regular file or folder")


def _fresh_folder(target):
    """Makes `target` an empty folder, removing whatever an earlier unpack (or a failed one) left there."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)


def unpack(archive, target):
    """Unpacks a zip or tar archive into an empty `target`, refusing any member that escapes it, is a link or special.

    Every member is checked before anything is written, so a refused archive leaves nothing behind. A project's
    prepare function calls this to turn an archive in raw/ into the unpacked copy in prepared/.
    """
    archive, target = Path(archive), Path(target)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            _vet_zip(target, bundle)
            _fresh_folder(target)
            bundle.extractall(target)
        return target
    with tarfile.open(archive) as bundle:
        _vet_tar(target, bundle)
        _fresh_folder(target)
        if hasattr(tarfile, "data_filter"):           # Python 3.12+ (and security releases): the safe "data" filter
            bundle.extractall(target, filter="data")
        else:
            bundle.extractall(target)
    return target


# --- Downloading what a fetch note lists ---


def _http_download(url, destination):
    """Downloads `url` to `destination`, refusing any scheme but http and https. The only code here that uses the network."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in _SCHEMES:
        raise ValueError(f"the source note's link {url!r} is not an http or https address, so it was not opened")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, open(destination, "wb") as handle:  # noqa: S310 - scheme checked above
        shutil.copyfileobj(response, handle)


def download_plan(note):
    """Pairs each of a fetch note's links with the file of raw/ it provides, as [(url, name inside raw/)].

    The pairing and its checks live in sourcenote.plan_downloads, so the dataset checker reports exactly what a run
    would stop on. Raises NoteDisagreement with every problem the note has, before anything is downloaded, so a note
    that does not add up costs no bandwidth.
    """
    plan, problems = sourcenote.plan_downloads(note)
    if problems:
        raise NoteDisagreement(f"dataset {note.dataset.name!r} cannot be fetched from {note.path.name}: "
                               + " ".join(problems))
    return plan


def _fetch_into(raw, note, fetch, download):
    """Fills an empty raw/ in fetch mode, leaving nothing behind when anything goes wrong.

    With a project `fetch` function the links are handed to it, because the source is not a plain file link (a public
    Drive folder read with gdown, a torchvision dataset); it must leave the files the note lists in raw/. A link that
    carries a credential is refused first, on both paths. Otherwise each link is downloaded to a .part file, checked
    against the note, and only then renamed into place.
    """
    raw.mkdir(parents=True, exist_ok=True)
    try:
        if fetch is not None:
            # The built-in path refuses a credential-bearing link inside download_plan; this path has to refuse it
            # too, or the one link a synced note must never hold would be handed to the project's fetch function.
            if problems := sourcenote.credential_problems(note):
                raise NoteDisagreement(f"dataset {note.dataset.name!r} cannot be fetched from {note.path.name}: "
                                       + " ".join(problems))
            fetch(raw, note.downloads)
            return
        expected = {name: digest for name, digest, _size in note.files}
        for url, name in download_plan(note):
            part = raw / f"{name}{_PART_SUFFIX}"
            (download or _http_download)(url, part)
            if sourcenote.sha256_of(part) != expected[name]:
                raise ChecksumMismatch(
                    f"the file {name} downloaded from {sourcenote.without_secrets(url)} does not match the checksum "
                    f"in {note.path.name}. The "
                    f"source may have republished it: check the source, then rewrite the note with "
                    f"'colabtool datarecord' if the new file is the one you want.")
            part.replace(raw / name)
    except BaseException:
        _empty(raw)                                             # a half-filled raw/ would fail every later check
        raise


def _empty(folder):
    """Removes every file and folder under `folder`, leaving it there and empty."""
    for leftover in sorted(Path(folder).rglob("*"), reverse=True):
        leftover.unlink() if leftover.is_file() else leftover.rmdir()


def _copy_raw(source, target):
    """Copies a dataset's raw/ from Drive onto this machine's disk, skipping the copy when it is already there."""
    if sourcenote.files_under(target) and _same_files(source, target):
        return target
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    return target


def _sizes(folder):
    """Returns {relative file name: size in bytes} for every file under `folder`."""
    folder = Path(folder)
    return {name: (folder / name).stat().st_size for name in sourcenote.files_under(folder)}


def _same_files(source, target):
    """Tells whether two folders hold the same relative file names at the same sizes (a cheap 'already copied')."""
    return _sizes(source) == _sizes(target)


def _prepared_files(prepared):
    """The files of prepared/ that the project built, leaving out our own completion marker."""
    return [n for n in sourcenote.files_under(prepared) if n != BUILT_MARKER]


def _built_from(note):
    """A short fingerprint of the raw/ files a prepared copy was built from: the note's names and checksums."""
    listing = "\n".join(f"{name} {digest}" for name, digest, _size in sorted(note.files))
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()


def _prepare_into(raw, prepared, prepare, on_colab, note):
    """Builds prepared/ from raw/ when it is missing, stale or half-built, and keeps it only while it is small.

    A complete build leaves BUILT_MARKER holding the fingerprint of the raw/ files it was built from. prepared/ is
    rebuilt whenever that marker is absent (so a build that failed part way through is never used) or names a
    different fingerprint (so a dataset that was recorded again is never read from the previous version). The marker
    is written last, so an interrupted build cannot look finished.
    """
    want = _built_from(note)
    marker = prepared / BUILT_MARKER
    existing = _prepared_files(prepared)
    if existing:
        # Judge the size of what is already there before deciding to rebuild, so a set that is far too large for
        # this computer is refused at once rather than built again first.
        _check_prepared_size(len(existing), prepared, on_colab, rebuilt=False)
        if marker.is_file() and marker.read_text(encoding="utf-8").strip() == want:
            return prepared
    if prepared.exists():
        shutil.rmtree(prepared)          # derived from raw/, so a stale or half-built copy loses nothing
    prepared.mkdir(parents=True, exist_ok=True)
    prepare(raw, prepared)
    _check_prepared_size(len(_prepared_files(prepared)), prepared, on_colab, rebuilt=True)
    marker.write_text(want + "\n", encoding="utf-8")
    return prepared


def _check_prepared_size(count, prepared, on_colab, rebuilt):
    """Raises PreparedTooLarge when prepared/ holds too many files for this computer, removing a copy just built."""
    if on_colab or count < PREPARED_FILE_LIMIT:
        return
    if rebuilt:
        shutil.rmtree(prepared, ignore_errors=True)   # derived from raw/, so removing it loses nothing
    raise PreparedTooLarge(
        f"preparing {prepared.parent.name} leaves {count} files in prepared/, at or above the limit of "
        f"{PREPARED_FILE_LIMIT} that this computer keeps, because every one of them is a file Google Drive has to "
        f"sync. Run this on a Colab machine, which prepares the dataset on its own disk, or prepare fewer files.")


def resolve(name, mode, data_root, work_dir, *, fetch=None, prepare=None, download=None, on_colab=None,
            full_check=False):
    """Returns the Dataset a run should read, after making sure the files are there and match the source note.

    `mode` is what the caller believes the mode to be, from the experiment specification's [data] mode or the
    --data-mode flag; None means "whatever the note says". The note decides, so a disagreement raises
    ModeDisagreement naming both instead of letting a project change mode without anyone noticing.

    `on_colab` defaults to asking the machine (paths.is_colab), so a run never has to be told which machine it is
    on: that is what keeps a Colab machine out of Drive's data/, and no caller can forget to pass it.

    A dataset a project's own `fetch` has just filled is hashed in full, whatever its file sizes, because nothing on
    this machine has hashed it yet; a mismatch empties raw/ so the next run fetches again. Afterwards the ordinary
    session rule applies, where a file at or above sourcenote.LARGE_FILE_BYTES is checked against its recorded size
    until `full_check` asks for the hash again.

    Raises sourcenote.NoteMissing for a dataset with no note, DatasetMissing for a store-mode dataset whose raw/ is
    empty, ChecksumMismatch when raw/ does not match the note, NoteDisagreement for a fetch note whose links and
    file list disagree, and PreparedTooLarge when prepared/ is too big to keep on this computer.
    """
    paths.check_plain_name(name, "dataset name")
    on_colab = paths.is_colab() if on_colab is None else on_colab
    if mode is not None and mode not in MODES:
        raise ValueError(f"data mode {mode!r} must be one of {MODES}")
    drive = Path(data_root) / name
    note = sourcenote.read_note(drive)
    if mode is not None and mode != note.mode:
        raise ModeDisagreement(
            f"dataset {name!r} is asked for in {mode!r} mode but its {sourcenote.NOTE_NAME} says {note.mode!r}. The "
            f"note decides, so change the note or the experiment specification; a run never flips a dataset's mode.")
    folder = (Path(work_dir) / name) if on_colab else drive
    raw, prepared = folder / sourcenote.RAW, folder / sourcenote.PREPARED
    just_fetched = False
    if sourcenote.files_under(drive / sourcenote.RAW):
        if on_colab:
            _copy_raw(drive / sourcenote.RAW, raw)        # on this computer raw/ is already where a run reads it
    elif note.mode == "fetch":
        _fetch_into(raw, note, fetch, download)
        # The links this module downloads are checked file by file as they arrive; what a project's own fetch wrote
        # has never been hashed on this machine, so its size is not evidence, however large the file is.
        just_fetched = fetch is not None
    else:
        raise DatasetMissing(
            f"dataset {name!r} is in store mode but {drive / sourcenote.RAW} holds no files. Put the dataset's files "
            f"there once, exactly as the source delivers them (the person who holds the login downloads it), then "
            f"record them with 'colabtool datarecord --artifacts <dir> --dataset {name}'. A run never downloads a "
            f"store-mode dataset.")
    # The note lives in Drive; on a Colab machine it is read against the machine's own copy of raw/
    here = note if folder == drive else replace(note, dataset=folder)
    problems = sourcenote.verify(folder, here, full=full_check or just_fetched)
    if problems:
        if just_fetched:
            _empty(raw)            # as a failed download does, so the next run fetches again instead of reading it
        raise ChecksumMismatch(f"dataset {name!r} does not match {note.path.name}: " + " ".join(problems))
    if prepare is not None:
        _prepare_into(raw, prepared, prepare, on_colab, here)
    return Dataset(name=name, folder=folder, raw=raw, prepared=prepared)

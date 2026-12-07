"""The source note a dataset carries: what it is, where it came from, who fills raw/, and a checksum per file.

Every dataset is a folder under the artifacts folder's data/, holding source.md, raw/ and prepared/. The note
records the dataset's origin and licence, its mode, the links the code downloads in fetch mode, and a SHA-256 and a
size for every file of raw/. raw/ holds the files exactly as downloaded or delivered, so those are what the source
published and what the note pins; prepared/ is rebuilt from raw/ and is never recorded.

    # MNIST

    - source: https://example.test/mnist
    - mode: fetch                       fetch (the code downloads) or store (a person puts the files there)
    - licence: CC0
    - acquired: 2026-12-07 by Claude
    - credentials needed: no
    - expected size: 64 MB
    - download: https://example.test/train.gz

    ## Files

    - train.gz  sha256=<64 lowercase hex digits>  size=<bytes>

A note with no mode line is a store note, so the notes written before the mode line existed stay valid, and so does
a file line with no size. A fetch note adds `- fetch: project` when its source publishes no address per file, such
as a public Drive folder read with gdown: the project's own fetch function is then handed the links and fills `raw/`
itself, and nothing pairs a link with a file name. A note without that line means one link per file. A file at or above LARGE_FILE_BYTES is checked by its recorded size each session and re-hashed
only when asked (`colabtool datacheck --full`), so a 120 GB set is not read through the Drive mount every session.

Reads: a dataset folder's source.md and the files of its raw/.
Writes or returns: the note (write_note), a Note object (read_note), or a list of plain-sentence problems (verify).
Used by: datastore.py, and the dataset checker in the colab_tools package, which parses the same format.
"""
import datetime
import hashlib
import re
import stat
import urllib.parse
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

NOTE_NAME = "source.md"            # the note's file name inside the dataset folder
RAW = "raw"                        # the subfolder the note records
PREPARED = "prepared"              # the derived subfolder the note never records
MODES = ("fetch", "store")         # who fills raw/: the code, or a person
DEFAULT_MODE = "store"             # a note with no mode line is a store note
# Who follows a fetch note's '- download:' links. The mode says who fills raw/, not how, and there are two hows: the
# data store's own downloader, which needs one address per file so it knows what to save under which name, and the
# project's own fetch function, which is given the links whole because the source is not a plain file link (a public
# Drive folder read with gdown, a torchvision loader). Only the note can say which, so this line says it.
FETCH_BY = ("links", "project")
DEFAULT_FETCH_BY = "links"         # a note with no fetch line gives one link per file, as every note did before
PROJECT_FETCH = "project"          # the project's own fetch function receives the links and fills raw/ itself
LARGE_FILE_BYTES = 1 << 30         # a file this size or larger is checked by size unless a full check is asked for

# The one format of a file line, and the only one. The dataset checker in the colab_tools package reads notes by
# loading this module rather than by carrying a second pattern, so this is the single definition.
# The size is optional, so a note written before sizes were recorded still reads.
FILE_LINE = re.compile(r"- (?P<name>\S(?:.*\S)?)  sha256=(?P<digest>[0-9a-f]{64})(?:  size=(?P<size>\d+))?")
FILE_LINE_FORMAT = ("'- <path>  sha256=<64 lowercase hex digits>' with exactly two spaces before sha256, "
                    "optionally followed by two spaces and 'size=<bytes>'")
# A key line: "- <key>: <value>". A key may hold spaces, as in "expected size".
KEY_LINE = re.compile(r"- (?P<key>[a-z][a-z ]*[a-z]): (?P<value>.*\S)")
# Files that Windows, macOS or a sync client adds on its own; never dataset content, at any depth, matched in lower case.
SYSTEM_FILES = frozenset({"desktop.ini", ".ds_store", "thumbs.db"})
# Windows marks a file that a sync client keeps in the cloud. Reading one either stalls or fails, and its checksum
# would be wrong, so such a file is reported as not yet here rather than as changed.
_CLOUD_ATTRIBUTES = 0x1000 | 0x40000 | 0x400000     # OFFLINE, RECALL_ON_OPEN, RECALL_ON_DATA_ACCESS
# What a query parameter's name ends in when it carries a secret, matched after the name is folded (lowercased, with
# hyphens, underscores and dots removed), so client_secret, private-token, apiKey and X-Amz-Signature are all caught.
# The list covers the key names the colab_tools scrubber hides; a test keeps the two in step.
_SECRET_PARTS = ("token", "secret", "password", "passwd", "pwd", "signature", "apikey", "accesskey",
                 "accesskeyid", "credential", "credentials", "authorization", "key", "sig", "auth", "jwt")
_SECRET_PREFIXES = ("x-amz-", "x-goog-", "x-ms-", "amz-", "goog-")      # a signed cloud-store link, whatever the rest
_NOT_NAME = re.compile(r"[-_.]")
_NOT_HERE = ("File {name} is not yet on this machine (it reads as empty or the file system refused it). Wait for "
             "Google Drive to finish bringing the dataset down, then run the check again.")
_UNSAFE_NAME = ("The source note lists {name!r}, which is not a plain relative path inside raw/ (no absolute path, "
                "drive letter or colon, backslash, '..' or empty part, or space at either end), so it was not read.")
_RECORD_COMMAND = "colabtool datarecord --artifacts <dir> --dataset {name}"
# One wording for a link that carries a credential, used wherever such a link is reported, so no caller can report
# it differently or forget the advice. It names the part of the address at fault, never its value.
_CREDENTIAL_PROBLEM = ("The link {link} carries a credential ({secret}), which a source note must never hold, "
                       "because the note is synced. Use store mode instead: download the file yourself with the "
                       "credential, put it in {raw}/, and record the dataset again.")


class NoteMissing(RuntimeError):
    """Raised when a dataset folder has no source note; the message names the command that writes one."""


@dataclass(frozen=True)
class Note:
    """One dataset's source note, already parsed. `files` holds (path inside raw/, sha256, size or None).

    `fetch_by` says who follows the links in fetch mode: "links" (the data store, one link per file) or "project"
    (the project's own fetch function, which is handed them whole). It is "links" for a note with no fetch line.
    """
    path: Path
    dataset: Path
    mode: str
    fetch_by: str
    source: str | None
    licence: str | None
    acquired: str | None
    credentials_needed: bool
    expected_size: str | None
    downloads: tuple[str, ...]
    files: tuple[tuple[str, str, int | None], ...]
    problems: tuple[str, ...]

    @property
    def raw(self):
        """The folder the note's file names are relative to."""
        return self.dataset / RAW


def sha256_of(path):
    """Returns the hex SHA-256 of a file, read in 1 MB pieces so a large archive does not fill memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for piece in iter(lambda: handle.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def note_path(dataset):
    """Returns the source note's path for a dataset folder."""
    return Path(dataset) / NOTE_NAME


def is_plain_relative(name):
    """Tells whether a file name from a note is a plain relative path that stays inside raw/.

    False for an absolute path, a drive letter or any colon, a backslash, NUL, a ".." part, an empty part (a leading,
    trailing or doubled slash), and whitespace at either end of the name or of any part.
    """
    if name != name.strip() or re.search(r"[\\:\x00]", name):
        return False
    return all(part and part != ".." and part == part.strip() for part in name.split("/"))


def files_under(folder):
    """Returns a folder's files as sorted relative POSIX names, leaving out what a sync client adds on its own."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    names = [p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()]
    return sorted(n for n in names if n.rsplit("/", 1)[-1].lower() not in SYSTEM_FILES)


def read_note(dataset):
    """Reads a dataset folder's source note and returns a Note.

    Raises NoteMissing, naming the command that writes a note, when the dataset has none. A line this cannot read
    becomes a sentence in `problems` rather than an exception, so one bad line never hides the rest of the note.
    """
    dataset = Path(dataset)
    path = note_path(dataset)
    if not path.is_file():
        raise NoteMissing(f"dataset {dataset.name!r} has no source note ({NOTE_NAME}) in {dataset}, so its files "
                          f"cannot be checked. Write one with "
                          f"{_RECORD_COMMAND.format(name=dataset.name)}.")
    keys, downloads, files, problems = {}, [], [], []
    for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        file_line = FILE_LINE.fullmatch(line)
        if file_line:
            name = file_line["name"]
            if not is_plain_relative(name):
                problems.append(_UNSAFE_NAME.format(name=name))
            else:
                size = file_line["size"]
                files.append((name, file_line["digest"], int(size) if size is not None else None))
            continue
        if line.startswith("- ") and "sha256=" in line:
            problems.append(f"Line {number} of {NOTE_NAME} ({line!r}) is not in the form {FILE_LINE_FORMAT}, "
                            f"so it checks nothing.")
            continue
        key_line = KEY_LINE.fullmatch(line)
        if key_line:
            key, value = key_line["key"], key_line["value"]
            downloads.append(value) if key == "download" else keys.setdefault(key, value)
    mode = keys.get("mode", DEFAULT_MODE)
    if mode not in MODES:
        problems.append(f"The source note gives mode {mode!r}. Use \"fetch\" (the code downloads the links the note "
                        f"lists) or \"store\" (a person puts the files in {RAW}/).")
    fetch_by = keys.get("fetch", DEFAULT_FETCH_BY)
    if fetch_by not in FETCH_BY:
        problems.append(f"The source note gives fetch {fetch_by!r}. Use \"links\" (the data store downloads one link "
                        f"per file) or \"project\" (the project's own fetch function receives the links), or leave "
                        f"the line out, which means \"links\".")
    return Note(path=path, dataset=dataset, mode=mode, fetch_by=fetch_by,
                source=keys.get("source"), licence=keys.get("licence"),
                acquired=keys.get("acquired"), credentials_needed=keys.get("credentials needed", "no") != "no",
                expected_size=keys.get("expected size"), downloads=tuple(downloads), files=tuple(files),
                problems=tuple(problems))


def write_note(dataset, source, licence, acquired_by, *, mode=DEFAULT_MODE, fetch_by=DEFAULT_FETCH_BY, downloads=(),
               expected_size=None, credentials_needed=False, today=None):
    """Writes a dataset folder's source note from what is in its raw/, and returns the note's path.

    It records the origin, mode, licence, date, who acquired it, the download links the code uses, and a SHA-256 and
    a size for every file of raw/. Never put a username, password or token in `source` or in a link: say only that
    credentials were needed, and let the person who holds them fetch the data.

    `licence` may be None when the terms are not known yet. The note then carries no licence line, which the dataset
    checker reports and a viewer export refuses, so the gap stays visible and nothing is shown to anyone by accident.

    `fetch_by` is "project" for a source whose links only the project's own fetch function can follow. The line is
    written only then: a note whose links are one per file is what every note has meant, so the common note is
    exactly what this writer produced before the line existed.
    """
    dataset = Path(dataset)
    if mode not in MODES:
        raise ValueError(f"data mode {mode!r} must be one of {MODES}")
    if fetch_by not in FETCH_BY:
        raise ValueError(f"the fetch value {fetch_by!r} must be one of {FETCH_BY}")
    if fetch_by != DEFAULT_FETCH_BY and mode != "fetch":
        raise ValueError(f"a {mode!r}-mode note downloads nothing, so it cannot say that {fetch_by!r} follows its "
                         f"links; record the dataset in fetch mode, or leave the fetch value out")
    raw = dataset / RAW
    day = today or datetime.date.today().isoformat()
    login = "yes (held by the person who downloaded it, never stored)" if credentials_needed else "no"
    lines = [f"# {dataset.name}", "", f"- source: {source}", f"- mode: {mode}"]
    # Only the unusual arrangement is written, so a note whose links are one per file reads exactly as it always did
    lines += [f"- fetch: {fetch_by}"] if fetch_by != DEFAULT_FETCH_BY else []
    # No licence line at all when the terms are not known yet, rather than a placeholder: an export that shows
    # pictures to a person refuses a dataset whose note gives no licence, and a placeholder would satisfy it.
    lines += [f"- licence: {licence}"] if licence else []
    lines += [f"- acquired: {day} by {acquired_by}", f"- credentials needed: {login}"]
    lines += [f"- expected size: {expected_size}"] if expected_size else []
    lines += [f"- download: {link}" for link in downloads]
    lines += ["", "## Files", ""]
    for name in files_under(raw):
        path = raw / name
        lines.append(f"- {name}  sha256={sha256_of(path)}  size={path.stat().st_size}")
    note = note_path(dataset)
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return note


def credential_problems(note):
    """Returns a problem sentence for each of a note's links that carries a credential; an empty list for none.

    A source note is synced, so a link holding a token, a signature or a password would keep a secret in the vault
    for as long as the note lives. `colabtool datarecord` refuses such a link before it writes a note, so only a
    hand edit can put one there; this is what finds it afterwards. It is its own function because every path that
    follows a note's links has to run it, whoever follows them: the pairing below, the project's own fetch function,
    and the dataset checker. Each sentence names the part of the address at fault, never its value.
    """
    problems = []
    for url in note.downloads:
        if secret := credential_in(url):
            problems.append(_CREDENTIAL_PROBLEM.format(link=without_secrets(url), secret=secret, raw=RAW))
    return problems


def plan_downloads(note):
    """Pairs each of a fetch note's links with the file of raw/ it provides, as (plan, problems).

    The plan is [(url, name inside raw/)]. The problems are the ways a fetch note can fail to describe a complete
    download: no link at all, a link whose file name the Files section does not list, two listed files sharing that
    name, a link carrying a credential, and a listed file no link provides. The data store reads the plan before it
    opens a connection, and the dataset checker reports the same problems before a run is ever started, so the two
    never disagree.

    This is the plan for the data store's own downloader, which is why a note saying `- fetch: project` yields no
    plan and one problem: only the project's fetch function can follow such links, so a run that has none of its own
    stops here instead of downloading nothing. The checker knows no project's Python, so it asks the note who
    follows the links and leaves a project's alone; the missing link check comes first, because a fetch function
    with no link to follow is a broken note whoever reads it.
    """
    if note.mode != "fetch":
        return [], []
    if not note.downloads:
        add = ("Add the link its fetch function reads" if note.fetch_by == PROJECT_FETCH
               else f"Add one link per file of {RAW}/")
        return [], [f"The source note is in fetch mode but lists no '- download: <url>' line, so nothing can be "
                    f"downloaded. {add}, or put the files there and change the note to store mode."]
    if note.fetch_by == PROJECT_FETCH:
        # A credential is still refused: who follows a link does not change what a synced note may hold, and the
        # fetch function would be handed the secret. It comes first, so no later message names that link.
        return [], credential_problems(note) + [
            f"The source note's '- fetch: project' line says the project's own fetch function follows its links, so "
            f"the data store cannot pair them with the files of {RAW}/ itself. Pass that function to "
            f"datastore.resolve, or record the dataset again with one link per file."]
    by_name = {}
    for name, _digest, _size in note.files:
        by_name.setdefault(PurePosixPath(name).name, []).append(name)
    plan, provided, problems = [], set(), []
    for url in note.downloads:
        safe = without_secrets(url)          # every message below names the link this way, never with its query
        # The credential is looked for first: a link refused for any other reason would otherwise be named in a
        # message, and the message would carry the secret into a report.
        if secret := credential_in(url):
            problems.append(_CREDENTIAL_PROBLEM.format(link=safe, secret=secret, raw=RAW))
            try:                             # the file it would provide is not also reported as unprovided: the
                named = by_name.get(link_name(url), [])      # fault is the credential, and that is one problem
            except ValueError:
                named = []
            provided.update(named[:1])
            continue
        wanted = link_name(url)
        matches = by_name.get(wanted, [])
        if not matches:
            problems.append(f"The link {safe} would bring down {wanted!r}, which the Files section does not list. "
                            f"Either record the dataset again so the note lists it, or correct the link.")
            continue
        if len(matches) > 1:
            problems.append(f"The source note lists {len(matches)} files named {wanted!r} ({', '.join(matches)}), so "
                            f"the link {safe} does not say which one it brings down. Give those files different "
                            f"names.")
            continue
        plan.append((url, matches[0]))
        provided.add(matches[0])
    unprovided = [name for name, _digest, _size in note.files if name not in provided]
    if unprovided:
        problems.append(f"The source note lists {len(unprovided)} file(s) that no '- download:' line provides "
                        f"({', '.join(unprovided)}), so a fetch would leave the dataset incomplete. Add a link for "
                        f"each, or remove the file from the note if the source no longer publishes it.")
    return plan, problems


def credential_in(url):
    """Names the part of a link that carries a credential, or None when it carries none.

    A source note is synced, so a signed link or one holding a user name and password would keep a secret in the
    vault for as long as the note lives. The name of the part is returned, never its value, so a message can say
    what is wrong without repeating the secret. A parameter's name is folded before it is matched, so a spelling
    nobody listed, such as private-token or clientSecret, is caught as well.
    """
    parts = urllib.parse.urlsplit(str(url))
    if parts.username or parts.password:
        return "a user name or password in the address"
    for key, _value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True):
        lowered = key.strip().lower()
        if _NOT_NAME.sub("", lowered).endswith(_SECRET_PARTS) or lowered.startswith(_SECRET_PREFIXES):
            return f"the query parameter '{key}'"
    return None


def without_secrets(url):
    """The address with its query string and any user information removed, so a message can name it safely.

    Every message that names a link uses this, because a link is refused only after it has been read and the reason
    it is refused is often something else: a file name that does not match the note, say, whose message would
    otherwise print the whole address, query string and all.
    """
    parts = urllib.parse.urlsplit(str(url))
    return urllib.parse.urlunsplit((parts.scheme, parts.hostname or "", parts.path, "", ""))


def link_name(url):
    """Returns the file name a link ends in, with percent-escapes undone and any query string dropped.

    Raises ValueError when that is not one plain file name, so a link can never decide where a file is written.
    """
    name = PurePosixPath(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name
    if not name or not is_plain_relative(name) or "/" in name:
        raise ValueError(f"the link {without_secrets(url)!r} does not end in a plain file name ({name!r}), so there "
                         f"is no safe name to save it under. Give a link that ends in the file, or use store mode.")
    return name


def _not_here(path, recorded_size):
    """Tells whether a file is recorded but not really on this machine yet (a cloud placeholder or an empty stub)."""
    try:
        info = path.stat()
    except OSError:
        return True
    if getattr(info, "st_file_attributes", 0) & _CLOUD_ATTRIBUTES:
        return True
    return info.st_size == 0 and bool(recorded_size)      # the note recorded content, so an empty file is not it


def escapes(base, path):
    """Tells whether `path`, after following any link, lies outside the folder `base`.

    The name rule alone is not enough: a folder inside raw/ could be a link to somewhere else, and a file reached
    through it would be read from outside the dataset.
    """
    try:
        root, resolved = Path(base).resolve(), Path(path).resolve()
    except OSError:
        return True
    return resolved != root and root not in resolved.parents


def _check_file(name, digest, recorded_size, raw, full):
    """Returns the problems for one listed file: outside raw/, missing, not here yet, a different size or checksum."""
    path = raw / name
    if escapes(raw, path):
        return [_UNSAFE_NAME.format(name=name)]
    if not path.is_file():
        return [f"File {name} listed in the source note is missing from {RAW}/."]
    if _not_here(path, recorded_size):
        return [_NOT_HERE.format(name=name)]
    size = path.stat().st_size
    if recorded_size is not None and size != recorded_size:
        return [f"File {name} is {size} bytes but the source note recorded {recorded_size}, so it has changed."]
    # A large file whose recorded size still matches is taken as unchanged, unless a full check was asked for
    if recorded_size is not None and size >= LARGE_FILE_BYTES and not full:
        return []
    try:
        changed = sha256_of(path) != digest
    except OSError:
        return [_NOT_HERE.format(name=name)]
    return [f"File {name} has changed since the source note recorded it."] if changed else []


def verify(dataset, note=None, *, full=False):
    """Checks the files of a dataset's raw/ against its source note and returns the problems as plain sentences.

    The list is empty when every listed file is present, unchanged and inside raw/, and every file of raw/ is listed.
    `full` re-hashes a file at or above LARGE_FILE_BYTES instead of trusting its recorded size. prepared/ is derived,
    so it is neither checked nor reported. Raises NoteMissing when the dataset has no note.
    """
    note = note or read_note(dataset)
    problems = list(note.problems)
    listed = set()
    for name, digest, recorded_size in note.files:
        listed.add(PurePosixPath(name).as_posix())
        problems += _check_file(name, digest, recorded_size, note.raw, full)
    if not note.files:
        problems.append(f"The source note {NOTE_NAME} lists no files, so it verifies nothing.")
    problems += [f"File {name} is in {RAW}/ but the source note does not list it."
                 for name in files_under(note.raw) if name not in listed]
    return problems

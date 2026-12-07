"""Tests for datastore.py: who fills raw/, what prepares it, and the rules that keep Drive's data/ safe.

The note decides the mode. In fetch mode the data store downloads the note's links into raw/; in store mode a person
puts the files there. In both modes raw/ is checked against the note before a run reads it. On a Colab machine the
dataset is copied to the machine's own disk and Drive's data/ is never written.
"""
from pathlib import Path

import pytest

import datastore
import sourcenote


def make_dataset(data_root, name="toy", files=(("one.txt", b"one"), ("two.txt", b"two")), mode="store",
                 downloads=(), licence="CC0", note=True, fetch_by="links"):
    """Creates <data_root>/<name>/raw with `files`, and its source note unless note=False. Returns the folder."""
    folder = Path(data_root) / name
    (folder / "raw").mkdir(parents=True)
    for relative, content in files:
        path = folder / "raw" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if note:
        sourcenote.write_note(folder, source="https://example.test/toy", licence=licence, acquired_by="Claude",
                              mode=mode, fetch_by=fetch_by, downloads=downloads)
    return folder


def note_only_dataset(data_root, name="toy", files=(("one.txt", b"one"),), downloads=(), licence="CC0",
                      fetch_by="links"):
    """Creates the dataset's note from a temporary raw/, then empties raw/ so a fetch has work to do."""
    folder = make_dataset(data_root, name, files, mode="fetch", downloads=downloads, licence=licence,
                          fetch_by=fetch_by)
    for path in sorted((folder / "raw").rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    return folder


def fake_download(sources, calls=None):
    """Returns a downloader that writes sources[url] to the destination and records each url it was asked for."""
    def download(url, destination):
        if calls is not None:
            calls.append(url)
        if url not in sources:
            raise OSError(f"no such url in this test: {url}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(sources[url])
    return download


def tree(folder):
    """Returns {relative posix path: bytes} for every file under `folder`, for comparing a folder before and after.

    The data store's own completion marker is left out, so a test counts only what a project wrote.
    """
    folder = Path(folder)
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != datastore.BUILT_MARKER}


# --- The note decides the mode ---


def test_a_dataset_without_a_note_is_refused_and_names_the_command_that_writes_one(tmp_path):
    make_dataset(tmp_path / "data", note=False)
    for mode in ("fetch", "store"):
        with pytest.raises(sourcenote.NoteMissing, match="datarecord"):
            datastore.resolve("toy", mode, tmp_path / "data", tmp_path / "work")


def test_a_mode_that_disagrees_with_the_note_stops_and_names_both(tmp_path):
    make_dataset(tmp_path / "data", mode="store")
    with pytest.raises(datastore.ModeDisagreement) as raised:
        datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "work")
    assert "fetch" in str(raised.value) and "store" in str(raised.value) and "source.md" in str(raised.value)


def test_an_unknown_mode_is_refused(tmp_path):
    make_dataset(tmp_path / "data")
    with pytest.raises(ValueError, match="sometimes"):
        datastore.resolve("toy", "sometimes", tmp_path / "data", tmp_path / "work")


def test_the_note_alone_is_enough_when_the_caller_names_no_mode(tmp_path):
    make_dataset(tmp_path / "data", mode="store")
    assert datastore.resolve("toy", None, tmp_path / "data", tmp_path / "work").raw.is_dir()


# --- Store mode ---


def test_store_mode_reads_raw_in_place_on_this_computer(tmp_path):
    folder = make_dataset(tmp_path / "data")
    found = datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data")
    assert found.folder == folder and found.raw == folder / "raw"
    assert not (tmp_path / "work").exists()


def test_store_mode_never_downloads(tmp_path):
    make_dataset(tmp_path / "data")
    calls = []
    datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data",
                      download=fake_download({}, calls), fetch=lambda raw, links: calls.append("fetch"))
    assert calls == []


def test_store_mode_with_a_changed_file_stops_and_names_the_file(tmp_path):
    folder = make_dataset(tmp_path / "data")
    (folder / "raw" / "one.txt").write_bytes(b"ONE")
    with pytest.raises(datastore.ChecksumMismatch, match="one.txt"):
        datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data")


def test_store_mode_with_an_empty_raw_folder_says_how_to_add_the_dataset(tmp_path):
    note_only_dataset(tmp_path / "data")                      # the note exists, raw/ is empty
    (tmp_path / "data" / "toy" / "source.md").write_text(
        (tmp_path / "data" / "toy" / "source.md").read_text(encoding="utf-8").replace("mode: fetch", "mode: store"),
        encoding="utf-8")
    with pytest.raises(datastore.DatasetMissing) as raised:
        datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data")
    assert "store mode" in str(raised.value) and "raw" in str(raised.value)


# --- Fetch mode ---


def test_fetch_mode_downloads_each_link_into_raw_under_the_name_the_note_lists(tmp_path):
    folder = note_only_dataset(tmp_path / "data", files=(("one.txt", b"one"), ("two.txt", b"two")),
                               downloads=("https://example.test/one.txt", "https://example.test/two.txt"))
    calls = []
    found = datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data",
                              download=fake_download({"https://example.test/one.txt": b"one",
                                                       "https://example.test/two.txt": b"two"}, calls))
    assert calls == ["https://example.test/one.txt", "https://example.test/two.txt"]
    assert tree(found.raw) == {"one.txt": b"one", "two.txt": b"two"}
    assert sourcenote.verify(folder) == []


def test_a_downloaded_file_that_does_not_match_the_note_stops_and_names_it(tmp_path):
    note_only_dataset(tmp_path / "data", files=(("one.txt", b"one"),), downloads=("https://example.test/one.txt",))
    with pytest.raises(datastore.ChecksumMismatch, match="one.txt"):
        datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data",
                          download=fake_download({"https://example.test/one.txt": b"something else"}))


def test_fetch_mode_does_not_download_again_when_raw_already_matches_the_note(tmp_path):
    make_dataset(tmp_path / "data", mode="fetch", downloads=("https://example.test/one.txt",))
    calls = []
    datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data", download=fake_download({}, calls))
    assert calls == []


def test_a_link_whose_name_the_note_does_not_list_stops_before_anything_is_downloaded(tmp_path):
    note_only_dataset(tmp_path / "data", files=(("one.txt", b"one"),), downloads=("https://example.test/other.txt",))
    calls = []
    with pytest.raises(datastore.NoteDisagreement) as raised:
        datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data", download=fake_download({}, calls))
    assert "other.txt" in str(raised.value) and calls == []


def test_a_listed_file_that_no_link_provides_stops_and_names_the_file_and_the_note(tmp_path):
    note_only_dataset(tmp_path / "data", files=(("one.txt", b"one"), ("two.txt", b"two")),
                      downloads=("https://example.test/one.txt",))
    with pytest.raises(datastore.NoteDisagreement) as raised:
        datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data",
                          download=fake_download({"https://example.test/one.txt": b"one"}))
    assert "two.txt" in str(raised.value) and "source.md" in str(raised.value)


def test_a_fetch_note_with_no_link_at_all_says_the_note_needs_one(tmp_path):
    note_only_dataset(tmp_path / "data", files=(("one.txt", b"one"),), downloads=())
    with pytest.raises(datastore.NoteDisagreement, match="download"):
        datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data")


def test_a_source_that_is_not_a_plain_link_uses_the_projects_own_fetch_function(tmp_path):
    folder = note_only_dataset(tmp_path / "data", files=(("one.txt", b"one"),),
                               downloads=("https://drive.example.test/folders/abc",))
    seen = {}

    def fetch(raw, links):
        seen["links"] = links
        (raw / "one.txt").write_bytes(b"one")

    found = datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data", fetch=fetch)
    assert seen["links"] == ("https://drive.example.test/folders/abc",)
    assert tree(found.raw) == {"one.txt": b"one"} and sourcenote.verify(folder) == []


def test_a_large_file_a_projects_own_fetch_brings_down_is_hashed_and_not_trusted_by_size(tmp_path, monkeypatch):
    """Nothing on this machine has hashed a file a project's fetch just wrote, so its size is not evidence."""
    folder = note_only_dataset(tmp_path / "data", files=(("one.txt", b"the real thing"),),
                               downloads=("https://drive.example.test/folders/abc",))
    monkeypatch.setattr(sourcenote, "LARGE_FILE_BYTES", 4)      # so the 14-byte file counts as a large one

    def fetch(raw, _links):
        (raw / "one.txt").write_bytes(b"a wrong thing!")         # the recorded size exactly, different content

    with pytest.raises(datastore.ChecksumMismatch):
        datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data", fetch=fetch)
    assert tree(folder / "raw") == {}                            # and the wrong copy is not left for the next run


def test_a_large_file_a_projects_own_fetch_brings_down_correctly_is_accepted(tmp_path, monkeypatch):
    folder = note_only_dataset(tmp_path / "data", files=(("one.txt", b"the real thing"),),
                               downloads=("https://drive.example.test/folders/abc",))
    monkeypatch.setattr(sourcenote, "LARGE_FILE_BYTES", 4)

    found = datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data",
                              fetch=lambda raw, _links: (raw / "one.txt").write_bytes(b"the real thing"))
    assert tree(found.raw) == {"one.txt": b"the real thing"} and sourcenote.verify(folder) == []


def test_a_large_file_already_in_raw_is_still_checked_by_size_alone(tmp_path, monkeypatch):
    """The session rule is unchanged for a file that was hashed when it was recorded: only a fresh fetch is hashed."""
    folder = make_dataset(tmp_path / "data", files=(("one.txt", b"the real thing"),))
    monkeypatch.setattr(sourcenote, "LARGE_FILE_BYTES", 4)
    (folder / "raw" / "one.txt").write_bytes(b"a wrong thing!")   # the same size, different content

    found = datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data")
    assert tree(found.raw) == {"one.txt": b"a wrong thing!"}
    assert sourcenote.verify(folder, full=True) != []             # and --full still catches it


def test_a_failed_download_leaves_nothing_behind_so_the_next_run_tries_again(tmp_path):
    folder = note_only_dataset(tmp_path / "data", files=(("one.txt", b"one"),),
                               downloads=("https://example.test/one.txt",))

    def broken(url, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"half a f")
        raise OSError("the connection dropped")

    with pytest.raises(OSError):
        datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data", download=broken)
    assert tree(folder / "raw") == {}
    found = datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data",
                              download=fake_download({"https://example.test/one.txt": b"one"}))
    assert tree(found.raw) == {"one.txt": b"one"}


# --- A Colab machine works on its own disk and never writes Drive's data/ ---


def test_on_colab_a_stored_dataset_is_copied_to_the_machine_and_drive_is_left_alone(tmp_path):
    drive = tmp_path / "drive" / "data"
    folder = make_dataset(drive)
    before = tree(drive)
    found = datastore.resolve("toy", "store", drive, tmp_path / "content" / "data", on_colab=True)
    assert found.raw == tmp_path / "content" / "data" / "toy" / "raw"
    assert tree(found.raw) == {"one.txt": b"one", "two.txt": b"two"}
    assert tree(drive) == before
    assert folder.is_dir()


def test_on_colab_a_fetched_dataset_with_an_empty_drive_folder_downloads_to_the_machine(tmp_path):
    drive = tmp_path / "drive" / "data"
    note_only_dataset(drive, files=(("one.txt", b"one"),), downloads=("https://example.test/one.txt",))
    before = tree(drive)
    found = datastore.resolve("toy", "fetch", drive, tmp_path / "content" / "data", on_colab=True,
                              download=fake_download({"https://example.test/one.txt": b"one"}))
    assert found.raw == tmp_path / "content" / "data" / "toy" / "raw"
    assert tree(found.raw) == {"one.txt": b"one"}
    assert tree(drive) == before                               # the note is all Drive holds for a fetched dataset


def test_on_colab_a_stored_dataset_missing_from_drive_says_how_to_add_it(tmp_path):
    drive = tmp_path / "drive" / "data"
    note_only_dataset(drive)
    (drive / "toy" / "source.md").write_text(
        (drive / "toy" / "source.md").read_text(encoding="utf-8").replace("mode: fetch", "mode: store"),
        encoding="utf-8")
    with pytest.raises(datastore.DatasetMissing, match="store mode"):
        datastore.resolve("toy", "store", drive, tmp_path / "content" / "data", on_colab=True)


# --- prepared/ is rebuilt from raw/, and is kept only while it is small ---


def test_prepare_is_called_with_raw_and_prepared_and_its_folder_is_returned(tmp_path):
    make_dataset(tmp_path / "data")
    seen = {}

    def prepare(raw, prepared):
        seen["raw"], seen["prepared"] = raw, prepared
        (prepared / "unpacked.txt").write_bytes((raw / "one.txt").read_bytes())

    found = datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data", prepare=prepare)
    assert seen["raw"] == found.raw and seen["prepared"] == found.prepared
    assert (found.prepared / "unpacked.txt").read_bytes() == b"one"


def test_prepare_does_not_run_again_when_the_prepared_copy_is_current(tmp_path):
    make_dataset(tmp_path / "data")
    calls = []

    def prepare(raw, prepared):
        calls.append(1)
        (prepared / "unpacked.txt").write_bytes(b"x")

    for _ in range(2):
        datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data", prepare=prepare)
    assert calls == [1]


def test_prepared_is_rebuilt_once_raw_changes_so_a_run_never_reads_the_previous_version(tmp_path):
    folder = make_dataset(tmp_path / "data", files=(("one.txt", b"version one"),))

    def prepare(raw, prepared):
        (prepared / "copy.txt").write_bytes((raw / "one.txt").read_bytes())

    found = datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data", prepare=prepare)
    assert (found.prepared / "copy.txt").read_bytes() == b"version one"
    (folder / "raw" / "one.txt").write_bytes(b"version two, quite different")
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude", mode="store")
    found = datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data", prepare=prepare)
    assert (found.prepared / "copy.txt").read_bytes() == b"version two, quite different"


def test_a_prepared_copy_left_half_built_is_built_again(tmp_path):
    make_dataset(tmp_path / "data")
    calls = []

    def prepare(raw, prepared):
        calls.append(1)
        (prepared / "part-1.bin").write_bytes(b"x")
        if len(calls) == 1:
            raise OSError("disk full halfway through")
        (prepared / "part-2.bin").write_bytes(b"y")

    with pytest.raises(OSError):
        datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data", prepare=prepare)
    found = datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data", prepare=prepare)
    assert calls == [1, 1] and sorted(tree(found.prepared)) == ["part-1.bin", "part-2.bin"]


def test_the_completion_marker_is_not_counted_as_a_prepared_file(tmp_path, monkeypatch):
    make_dataset(tmp_path / "data")
    monkeypatch.setattr(datastore, "PREPARED_FILE_LIMIT", 2)

    def prepare(raw, prepared):
        for i in range(1):
            (prepared / f"part-{i}.bin").write_bytes(b"x")

    found = datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data", prepare=prepare)
    assert (found.prepared / datastore.BUILT_MARKER).is_file()


# --- A run is never told which machine it is on: the data store asks ---


def test_the_data_store_asks_the_machine_instead_of_being_told(tmp_path, monkeypatch):
    """Nothing in the template passes on_colab, so the default has to be the answer, not "this computer"."""
    drive = tmp_path / "drive" / "data"
    make_dataset(drive)
    monkeypatch.setattr(datastore.paths, "is_colab", lambda: True)
    found = datastore.resolve("toy", "store", drive, tmp_path / "content" / "data")
    assert found.raw == tmp_path / "content" / "data" / "toy" / "raw"
    assert tree(drive / "toy" / "prepared") == {}          # Drive's data/ is not written on a machine


def test_on_this_computer_the_default_still_reads_in_place(tmp_path, monkeypatch):
    folder = make_dataset(tmp_path / "data")
    monkeypatch.setattr(datastore.paths, "is_colab", lambda: False)
    assert datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "work").folder == folder


def test_a_prepared_set_at_the_file_limit_stops_on_this_computer_and_is_not_kept(tmp_path, monkeypatch):
    make_dataset(tmp_path / "data")
    monkeypatch.setattr(datastore, "PREPARED_FILE_LIMIT", 3)

    def prepare(raw, prepared):
        for i in range(3):                                     # exactly at the limit, so it is refused
            (prepared / f"part-{i}.bin").write_bytes(b"x")

    with pytest.raises(datastore.PreparedTooLarge) as raised:
        datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data", prepare=prepare)
    assert "3" in str(raised.value) and "Colab" in str(raised.value)
    assert not (tmp_path / "data" / "toy" / "prepared").exists()


def test_a_prepared_set_just_under_the_limit_is_kept(tmp_path, monkeypatch):
    make_dataset(tmp_path / "data")
    monkeypatch.setattr(datastore, "PREPARED_FILE_LIMIT", 3)

    def prepare(raw, prepared):
        for i in range(2):
            (prepared / f"part-{i}.bin").write_bytes(b"x")

    found = datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data", prepare=prepare)
    assert len(tree(found.prepared)) == 2


def test_a_large_prepared_set_is_allowed_on_a_colab_machine(tmp_path, monkeypatch):
    drive = tmp_path / "drive" / "data"
    make_dataset(drive)
    monkeypatch.setattr(datastore, "PREPARED_FILE_LIMIT", 3)

    def prepare(raw, prepared):
        for i in range(5):
            (prepared / f"part-{i}.bin").write_bytes(b"x")

    found = datastore.resolve("toy", "store", drive, tmp_path / "content" / "data", on_colab=True, prepare=prepare)
    assert len(tree(found.prepared)) == 5
    assert not (drive / "toy" / "prepared").exists()


def test_a_prepared_folder_already_over_the_limit_is_refused_without_rebuilding(tmp_path, monkeypatch):
    folder = make_dataset(tmp_path / "data")
    monkeypatch.setattr(datastore, "PREPARED_FILE_LIMIT", 2)
    (folder / "prepared").mkdir()
    for i in range(2):
        (folder / "prepared" / f"part-{i}.bin").write_bytes(b"x")

    def prepare(raw, prepared):
        raise AssertionError("a prepared folder already over the limit must not be rebuilt")

    with pytest.raises(datastore.PreparedTooLarge):
        datastore.resolve("toy", "store", tmp_path / "data", tmp_path / "data", prepare=prepare)


def test_a_note_that_says_the_project_fetches_is_served_by_the_projects_own_fetch_function(tmp_path):
    """The links go to the fetch function whole; nothing pairs them with file names on the way."""
    folder = note_only_dataset(tmp_path / "data", files=(("one.txt", b"one"),),
                               downloads=("https://drive.example.test/folders/abc",), fetch_by="project")
    seen = {}

    def fetch(raw, links):
        seen["links"] = links
        (raw / "one.txt").write_bytes(b"one")

    found = datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data", fetch=fetch)
    assert seen["links"] == ("https://drive.example.test/folders/abc",)
    assert tree(found.raw) == {"one.txt": b"one"} and sourcenote.verify(folder) == []


def test_a_note_that_says_the_project_fetches_stops_a_run_that_has_no_fetch_function(tmp_path):
    """Without the function there is nothing to follow a folder link, so the run says so instead of downloading."""
    note_only_dataset(tmp_path / "data", files=(("one.txt", b"one"),),
                      downloads=("https://drive.example.test/folders/abc",), fetch_by="project")
    with pytest.raises(datastore.NoteDisagreement, match="fetch function"):
        datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data")
    assert sourcenote.files_under(tmp_path / "data" / "toy" / "raw") == []


def test_a_credential_bearing_link_is_never_handed_to_the_projects_own_fetch_function(tmp_path):
    """The note is synced, so the secret must be taken out of it, not followed by whoever can follow it."""
    note_only_dataset(tmp_path / "data", files=(("one.txt", b"one"),),
                      downloads=("https://drive.example.test/folders/abc?token=deadbeef",), fetch_by="project")

    def fetch(_raw, _links):
        raise AssertionError("a link carrying a credential must not reach the project's fetch function")

    with pytest.raises(datastore.NoteDisagreement, match="credential") as refused:
        datastore.resolve("toy", "fetch", tmp_path / "data", tmp_path / "data", fetch=fetch)
    assert "deadbeef" not in str(refused.value)
    assert sourcenote.files_under(tmp_path / "data" / "toy" / "raw") == []

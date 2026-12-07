"""Tests for sourcenote.py: the source note a dataset carries, and checking the files of raw/ against it."""
from pathlib import Path

import pytest

import sourcenote


def make_dataset(root, name="MNIST", files=(("train.gz", b"one"), ("labels.gz", b"two"))):
    """Creates <root>/data/<name>/raw with `files` in it and returns the dataset folder."""
    folder = root / "data" / name
    (folder / "raw").mkdir(parents=True)
    for relative, content in files:
        path = folder / "raw" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return folder


# --- Reading a note ---


def test_a_note_without_a_mode_line_is_a_store_note(tmp_path):
    folder = make_dataset(tmp_path)
    (folder / "source.md").write_text(
        "# MNIST\n\n- source: https://example.test/mnist\n- licence: CC0\n\n## Files\n\n"
        f"- train.gz  sha256={sourcenote.sha256_of(folder / 'raw' / 'train.gz')}\n", encoding="utf-8")
    note = sourcenote.read_note(folder)
    assert note.mode == "store"
    assert note.licence == "CC0"
    assert note.downloads == ()


def test_a_fetch_note_keeps_its_download_links_in_order(tmp_path):
    folder = make_dataset(tmp_path)
    (folder / "source.md").write_text(
        "# MNIST\n\n- source: https://example.test/mnist\n- mode: fetch\n- licence: CC0\n"
        "- expected size: 64 MB\n"
        "- download: https://example.test/train.gz\n- download: https://example.test/labels.gz\n"
        "\n## Files\n\n- train.gz  sha256=" + "a" * 64 + "\n", encoding="utf-8")
    note = sourcenote.read_note(folder)
    assert note.mode == "fetch"
    assert note.downloads == ("https://example.test/train.gz", "https://example.test/labels.gz")
    assert note.expected_size == "64 MB"
    assert note.source == "https://example.test/mnist"


def test_a_mode_that_is_not_one_of_the_two_is_a_problem(tmp_path):
    folder = make_dataset(tmp_path)
    (folder / "source.md").write_text("# MNIST\n\n- mode: borrow\n\n## Files\n\n- train.gz  sha256="
                                      + "a" * 64 + "\n", encoding="utf-8")
    note = sourcenote.read_note(folder)
    assert any("borrow" in p for p in note.problems)


def test_a_malformed_file_line_is_reported(tmp_path):
    folder = make_dataset(tmp_path)
    (folder / "source.md").write_text("# MNIST\n\n## Files\n\n- train.gz sha256=" + "a" * 64 + "\n",
                                      encoding="utf-8")       # one space, not two
    note = sourcenote.read_note(folder)
    assert note.files == ()
    assert any("sha256" in p for p in note.problems)


@pytest.mark.parametrize("name", ["../outside.gz", "/etc/passwd", "C:/x.gz", "a\\b.gz", "  train.gz"])
def test_a_file_name_that_leaves_the_dataset_is_reported_and_not_read(tmp_path, name):
    folder = make_dataset(tmp_path)
    (folder / "source.md").write_text(f"# MNIST\n\n## Files\n\n- {name}  sha256=" + "a" * 64 + "\n",
                                      encoding="utf-8")
    note = sourcenote.read_note(folder)
    assert note.files == ()
    assert note.problems


def test_a_missing_note_names_the_command_that_writes_one(tmp_path):
    folder = make_dataset(tmp_path)
    with pytest.raises(sourcenote.NoteMissing, match="datarecord"):
        sourcenote.read_note(folder)


# --- Writing a note ---


def test_a_written_note_records_a_checksum_and_a_size_for_every_file_in_raw(tmp_path):
    folder = make_dataset(tmp_path)
    (folder / "prepared").mkdir()
    (folder / "prepared" / "ignored.bin").write_bytes(b"derived, so never recorded")
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Claude",
                          mode="fetch", downloads=("https://example.test/train.gz",), today="2026-12-07")
    note = sourcenote.read_note(folder)
    assert note.mode == "fetch"
    assert [name for name, _, _ in note.files] == ["labels.gz", "train.gz"]
    assert all(len(digest) == 64 for _, digest, _ in note.files)
    assert [size for _, _, size in note.files] == [3, 3]
    assert sourcenote.verify(folder) == []


def test_a_written_note_lists_a_file_in_a_subfolder_of_raw_by_its_relative_path(tmp_path):
    folder = make_dataset(tmp_path, files=(("shards/part-01.bin", b"x"),))
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    assert [name for name, _, _ in sourcenote.read_note(folder).files] == ["shards/part-01.bin"]


def test_a_note_written_without_known_terms_carries_no_licence_line(tmp_path):
    """A placeholder would satisfy the viewer export's check, so an unknown licence leaves the line out instead."""
    folder = make_dataset(tmp_path)
    sourcenote.write_note(folder, source="https://example.test/x", licence=None, acquired_by="Claude")
    assert "licence" not in (folder / "source.md").read_text(encoding="utf-8")
    note = sourcenote.read_note(folder)
    assert note.licence is None and note.problems == ()
    assert sourcenote.verify(folder) == []


def test_a_written_note_never_holds_a_credential(tmp_path):
    folder = make_dataset(tmp_path)
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="the owner",
                          credentials_needed=True)
    text = (folder / "source.md").read_text(encoding="utf-8")
    assert "credentials needed: yes" in text
    assert "password" not in text.lower() and "token" not in text.lower()


# --- Checking the files against the note ---


def test_a_changed_file_is_named(tmp_path):
    folder = make_dataset(tmp_path)
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    (folder / "raw" / "train.gz").write_bytes(b"ONE")        # same length, different content
    problems = sourcenote.verify(folder)
    assert len(problems) == 1 and "train.gz" in problems[0] and "changed" in problems[0]


def test_a_missing_file_is_named(tmp_path):
    folder = make_dataset(tmp_path)
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    (folder / "raw" / "train.gz").unlink()
    problems = sourcenote.verify(folder)
    assert len(problems) == 1 and "train.gz" in problems[0] and "missing" in problems[0]


def test_a_file_the_note_does_not_list_is_reported(tmp_path):
    folder = make_dataset(tmp_path)
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    (folder / "raw" / "extra.gz").write_bytes(b"three")
    problems = sourcenote.verify(folder)
    assert len(problems) == 1 and "extra.gz" in problems[0]


def test_a_note_that_lists_no_files_verifies_nothing(tmp_path):
    folder = make_dataset(tmp_path)
    (folder / "source.md").write_text("# MNIST\n\n- licence: CC0\n\n## Files\n\n", encoding="utf-8")
    assert any("verifies nothing" in p for p in sourcenote.verify(folder))


def test_files_a_sync_client_adds_are_not_dataset_content(tmp_path):
    folder = make_dataset(tmp_path)
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    (folder / "raw" / "desktop.ini").write_text("[.ShellClassInfo]\n", encoding="utf-8")
    (folder / "raw" / "Thumbs.db").write_bytes(b"junk")
    assert sourcenote.verify(folder) == []


def test_prepared_is_never_checked_or_reported(tmp_path):
    folder = make_dataset(tmp_path)
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    (folder / "prepared").mkdir()
    (folder / "prepared" / "unpacked.bin").write_bytes(b"derived")
    assert sourcenote.verify(folder) == []


# --- A large file is checked by size each session, and by checksum on demand ---


def test_a_large_file_is_checked_by_size_and_only_hashed_when_asked(tmp_path, monkeypatch):
    folder = make_dataset(tmp_path, files=(("big.bin", b"abcdefgh"),))
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    monkeypatch.setattr(sourcenote, "LARGE_FILE_BYTES", 4)       # "big.bin" now counts as large
    (folder / "raw" / "big.bin").write_bytes(b"ABCDEFGH")        # same size, different content
    assert sourcenote.verify(folder) == []                        # the size still matches, so it is not re-hashed
    problems = sourcenote.verify(folder, full=True)
    assert len(problems) == 1 and "big.bin" in problems[0] and "changed" in problems[0]


def test_a_large_file_whose_size_changed_is_reported_without_hashing(tmp_path, monkeypatch):
    folder = make_dataset(tmp_path, files=(("big.bin", b"abcdefgh"),))
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    monkeypatch.setattr(sourcenote, "LARGE_FILE_BYTES", 4)
    monkeypatch.setattr(sourcenote, "sha256_of", _never_called)
    (folder / "raw" / "big.bin").write_bytes(b"abcdefghij")
    problems = sourcenote.verify(folder)
    assert len(problems) == 1 and "big.bin" in problems[0]


def test_a_large_file_in_an_older_note_without_a_size_is_hashed(tmp_path, monkeypatch):
    folder = make_dataset(tmp_path, files=(("big.bin", b"abcdefgh"),))
    digest = sourcenote.sha256_of(folder / "raw" / "big.bin")
    (folder / "source.md").write_text(f"# MNIST\n\n- licence: CC0\n\n## Files\n\n- big.bin  sha256={digest}\n",
                                      encoding="utf-8")
    monkeypatch.setattr(sourcenote, "LARGE_FILE_BYTES", 4)
    assert sourcenote.verify(folder) == []
    (folder / "raw" / "big.bin").write_bytes(b"ABCDEFGH")
    assert any("changed" in p for p in sourcenote.verify(folder))


def _never_called(*_args, **_kwargs):
    raise AssertionError("a file whose size already disagrees with the note must not be hashed")


# --- A file Drive has not finished bringing down is not a changed file ---


def test_a_file_that_cannot_be_read_is_reported_as_not_yet_on_this_machine(tmp_path, monkeypatch):
    folder = make_dataset(tmp_path)
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")

    def refuse(path):
        raise OSError(5, "The cloud operation was not completed before the time-out period expired")

    monkeypatch.setattr(sourcenote, "sha256_of", refuse)
    problems = sourcenote.verify(folder)
    assert problems and all("not yet on this machine" in p for p in problems)
    assert not any("changed" in p for p in problems)


def test_an_empty_file_the_note_recorded_with_content_is_reported_as_not_synced(tmp_path):
    folder = make_dataset(tmp_path)
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    (folder / "raw" / "train.gz").write_bytes(b"")
    problems = sourcenote.verify(folder)
    assert len(problems) == 1 and "not yet on this machine" in problems[0]
    assert "changed" not in problems[0]


def test_prose_lines_of_the_note_are_ignored(tmp_path):
    folder = make_dataset(tmp_path, files=(("one.txt", b"x"),))
    digest = sourcenote.sha256_of(folder / "raw" / "one.txt")
    (folder / "source.md").write_text(
        "# MNIST\n\nA paragraph about where this came from.\n\n- a bullet that is not a key line\n"
        f"- licence: CC0\n\n## Files\n\n- one.txt  sha256={digest}  size=1\n", encoding="utf-8")
    assert sourcenote.verify(folder) == []


def test_a_note_whose_only_file_line_is_malformed_is_a_problem_twice_over(tmp_path):
    folder = make_dataset(tmp_path, files=(("one.txt", b"x"),))
    (folder / "source.md").write_text("# MNIST\n\n## Files\n\n- one.txt  sha256=abc\n", encoding="utf-8")
    problems = sourcenote.verify(folder)
    assert any("checks nothing" in p for p in problems)
    assert any("verifies nothing" in p for p in problems)


def test_an_unlisted_file_in_a_subfolder_is_named_with_its_path(tmp_path):
    folder = make_dataset(tmp_path, files=(("one.txt", b"x"),))
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    (folder / "raw" / "shards").mkdir()
    (folder / "raw" / "shards" / "part-01.bin").write_bytes(b"y")
    (problem,) = sourcenote.verify(folder)
    assert "shards/part-01.bin" in problem


def test_a_marker_the_data_store_leaves_beside_raw_is_not_dataset_content(tmp_path):
    folder = make_dataset(tmp_path)
    sourcenote.write_note(folder, source="s", licence="CC0", acquired_by="Claude")
    (folder / ".fetched").write_text("fetched\n", encoding="utf-8")   # beside raw/, so never a dataset file
    assert sourcenote.verify(folder) == []


# --- Which listed names stay inside raw/ ---

# Names that are not plain relative paths inside raw/. Whitespace at either end of a whole name cannot reach this
# rule, because the file-line format already refuses it.
UNSAFE_NAMES = ["../outside.bin", "sub/../outside.bin", "sub/../../outside.bin", "./../outside.bin",
                "/abs/outside.bin", "C:/outside.bin", "C:outside.bin", "a:b", "sub\\outside.bin", "a//b", "sub/",
                "sub/ /x", "sub /x", "a\x00b"]
SAFE_NAMES = ["labels.txt", "shards/train.gz", "./labels.txt", "my data/a file.txt", "a.b/c-d_e", "sub/./x"]


@pytest.mark.parametrize("name", UNSAFE_NAMES)
def test_a_name_that_leaves_raw_is_not_plain_relative(name):
    assert sourcenote.is_plain_relative(name) is False


@pytest.mark.parametrize("name", SAFE_NAMES)
def test_a_name_that_stays_inside_raw_is_plain_relative(name):
    assert sourcenote.is_plain_relative(name) is True


@pytest.mark.parametrize("name", UNSAFE_NAMES)
def test_a_listed_name_that_leaves_raw_is_reported_once_and_never_read(tmp_path, name):
    folder = make_dataset(tmp_path, files=(("labels.txt", b"inside"),))
    (tmp_path / "outside.bin").write_bytes(b"outside")
    (folder / "source.md").write_text(
        f"# MNIST\n\n- licence: CC0\n\n## Files\n\n- {name}  sha256={sourcenote.sha256_of(tmp_path / 'outside.bin')}\n",
        encoding="utf-8")
    problems = sourcenote.verify(folder)
    assert sum("not a plain relative path" in p for p in problems) == 1
    assert not any("changed" in p for p in problems)      # the file outside raw/ was never opened


def test_a_resolved_path_outside_the_folder_is_recognised(tmp_path):
    """Checked directly, because creating a directory link needs a privilege this account may not have."""
    assert sourcenote.escapes(tmp_path / "raw", tmp_path / "elsewhere" / "x") is True
    assert sourcenote.escapes(tmp_path / "raw", tmp_path / "raw" / ".." / "x") is True
    assert sourcenote.escapes(tmp_path / "raw", tmp_path / "raw" / "sub" / "x") is False


def test_a_listed_file_reached_through_a_link_out_of_raw_is_refused(tmp_path):
    """A plain name can still leave raw/ when a folder inside it is a link, so the resolved path is checked too."""
    folder = make_dataset(tmp_path, files=(("labels.txt", b"inside"),))
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "secret.bin").write_bytes(b"outside")
    try:
        (folder / "raw" / "link").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this machine does not let this account create a directory link")
    (folder / "source.md").write_text(
        "# MNIST\n\n- licence: CC0\n\n## Files\n\n- link/secret.bin  sha256="
        + sourcenote.sha256_of(outside / "secret.bin") + "\n", encoding="utf-8")
    assert any("not a plain relative path" in p for p in sourcenote.verify(folder))


def test_a_name_that_is_not_plain_does_not_hide_an_unlisted_file(tmp_path):
    folder = make_dataset(tmp_path, files=(("labels.txt", b"inside"),))
    (folder / "source.md").write_text(
        "# MNIST\n\n- licence: CC0\n\n## Files\n\n- ../outside.bin  sha256=" + "a" * 64 + "\n", encoding="utf-8")
    problems = sourcenote.verify(folder)
    assert any("not a plain relative path" in p for p in problems)
    assert any("labels.txt" in p and "does not list it" in p for p in problems)


# --- The format is shared with the checker in colab_tools ---


def test_the_message_that_names_the_format_describes_what_the_pattern_accepts(tmp_path):
    """The help string has to match the rule, because it is what a person is told when a line is refused."""
    folder = make_dataset(tmp_path, files=(("one.txt", b"x"),))
    digest = sourcenote.sha256_of(folder / "raw" / "one.txt")
    assert sourcenote.FILE_LINE.fullmatch(f"- one.txt  sha256={digest}")
    assert sourcenote.FILE_LINE.fullmatch(f"- one.txt  sha256={digest}  size=1")
    assert sourcenote.FILE_LINE.fullmatch(f"- one.txt sha256={digest}") is None          # one space
    assert sourcenote.FILE_LINE.fullmatch(f"- one.txt  sha256={digest.upper()}") is None  # capitals
    assert "two spaces" in sourcenote.FILE_LINE_FORMAT and "size=" in sourcenote.FILE_LINE_FORMAT
    assert "64 lowercase hex" in sourcenote.FILE_LINE_FORMAT


# --- A link that carries a credential ---


@pytest.mark.parametrize("url", [
    "https://someone:letmein@example.test/train.gz",
    "https://example.test/train.gz?X-Amz-Signature=deadbeef&X-Amz-Expires=600",
    "https://example.test/train.gz?token=deadbeef",
    "https://example.test/train.gz?sig=deadbeef",
    "https://example.test/train.gz?access_key=deadbeef",
    "https://example.test/train.gz?private_token=deadbeef",
    "https://example.test/train.gz?client_secret=deadbeef",
    "https://example.test/train.gz?api-key=deadbeef",
    "https://example.test/train.gz?apiKey=deadbeef",
    "https://example.test/train.gz?secret_access_key=deadbeef",
    "https://example.test/train.gz?kaggle_key=deadbeef",
    "https://example.test/train.gz?refresh-token=deadbeef",
    "https://example.test/train.gz?jwt=deadbeef",
    "https://example.test/f.gz?AWSAccessKeyId=AKIAX&Signature=deadbeef",
])
def test_a_link_that_carries_a_credential_is_named(url):
    """The note is synced, so a link that holds a secret must be refused before it is ever written into one.

    The name is folded before it is matched, so a spelling nobody listed is caught too; the names the colab_tools
    scrubber hides are all here, and a test in that package keeps the two lists in step.
    """
    found = sourcenote.credential_in(url)
    assert found and "deadbeef" not in found and "letmein" not in found


@pytest.mark.parametrize("url", [
    "https://example.test/train.gz",
    "https://example.test/releases/v2/train.gz?version=3",
    "https://example.test/train.gz?keyword=mnist",
    "https://example.test/train.gz?split=test&count=200",
    "https://example.test/train.gz?name=mnist",
])
def test_a_plain_link_carries_no_credential(url):
    assert sourcenote.credential_in(url) is None


@pytest.mark.parametrize("url, named", [
    ("https://someone:letmein@example.test/d/train.gz", "https://example.test/d/train.gz"),
    ("https://example.test/train.gz?token=deadbeef", "https://example.test/train.gz"),
    ("https://example.test/train.gz", "https://example.test/train.gz"),
])
def test_an_address_is_named_without_its_query_or_user_information(url, named):
    assert sourcenote.without_secrets(url) == named


def test_a_link_refused_for_another_reason_is_still_named_without_its_secret(tmp_path):
    """The file name is what is wrong here, so the credential check has to run first or the message leaks it."""
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester",
                          mode="fetch", downloads=("https://example.test/not-listed.gz?token=deadbeef",))
    _plan, problems = sourcenote.plan_downloads(sourcenote.read_note(folder))
    assert problems and all("deadbeef" not in problem for problem in problems)
    assert any("credential" in problem for problem in problems)


def test_a_fetch_note_whose_link_carries_a_credential_is_reported_by_the_download_plan(tmp_path):
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester",
                          mode="fetch", downloads=("https://example.test/train.gz?token=abc123",))
    plan, problems = sourcenote.plan_downloads(sourcenote.read_note(folder))
    assert plan == [] and len(problems) == 1
    assert "credential" in problems[0] and "store mode" in problems[0]
    assert "abc123" not in problems[0]          # the problem names the parameter, never the secret itself


# --- Who follows the links: the data store, or the project's own fetch function ---


def test_a_fetch_note_with_no_fetch_line_leaves_its_links_to_the_data_store(tmp_path):
    """The notes written before this line existed stay valid, and they mean one link per file."""
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    (folder / "source.md").write_text(
        "# MNIST\n\n- source: https://example.test/mnist\n- mode: fetch\n- licence: CC0\n"
        "- download: https://example.test/train.gz\n\n## Files\n\n"
        f"- train.gz  sha256={sourcenote.sha256_of(folder / 'raw' / 'train.gz')}\n", encoding="utf-8")
    note = sourcenote.read_note(folder)
    assert note.fetch_by == "links" and note.problems == ()


def test_a_fetch_note_can_say_its_links_are_for_the_projects_own_fetch_function(tmp_path):
    """A source published as one Drive folder has no address per file, so the project's fetch function reads it."""
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    (folder / "source.md").write_text(
        "# MNIST\n\n- source: https://example.test/mnist\n- mode: fetch\n- fetch: project\n- licence: CC0\n"
        "- download: https://drive.example.test/drive/folders/1a2b3c\n\n## Files\n\n"
        f"- train.gz  sha256={sourcenote.sha256_of(folder / 'raw' / 'train.gz')}\n", encoding="utf-8")
    note = sourcenote.read_note(folder)
    assert note.fetch_by == "project" and note.problems == ()


def test_a_fetch_line_the_reader_does_not_understand_is_reported(tmp_path):
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    (folder / "source.md").write_text(
        "# MNIST\n\n- source: https://example.test/mnist\n- mode: fetch\n- fetch: somehow\n- licence: CC0\n"
        "- download: https://example.test/train.gz\n\n## Files\n\n"
        f"- train.gz  sha256={sourcenote.sha256_of(folder / 'raw' / 'train.gz')}\n", encoding="utf-8")
    note = sourcenote.read_note(folder)
    assert note.fetch_by == "somehow"
    assert len(note.problems) == 1 and "'somehow'" in note.problems[0]
    assert "links" in note.problems[0] and "project" in note.problems[0]


def test_a_store_note_never_says_who_follows_the_links(tmp_path):
    """Nothing is downloaded in store mode, so the line is written only for a fetch note."""
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester")
    assert "- fetch:" not in (folder / "source.md").read_text(encoding="utf-8")


def test_a_fetch_note_written_the_ordinary_way_carries_no_fetch_line(tmp_path):
    """One link per file is what a note has always meant, so the common note is unchanged by this line existing."""
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester",
                          mode="fetch", downloads=("https://example.test/train.gz",))
    assert "- fetch:" not in (folder / "source.md").read_text(encoding="utf-8")
    assert sourcenote.read_note(folder).fetch_by == "links"


def test_write_note_records_that_the_projects_own_fetch_function_follows_the_links(tmp_path):
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester",
                          mode="fetch", fetch_by="project",
                          downloads=("https://drive.example.test/drive/folders/1a2b3c",))
    assert "- fetch: project\n" in (folder / "source.md").read_text(encoding="utf-8")
    assert sourcenote.read_note(folder).fetch_by == "project"


def test_write_note_refuses_a_fetch_value_it_does_not_know(tmp_path):
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    with pytest.raises(ValueError, match="somehow"):
        sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester",
                              mode="fetch", fetch_by="somehow", downloads=("https://example.test/train.gz",))


def test_write_note_refuses_to_say_the_project_fetches_a_store_dataset(tmp_path):
    """Store mode downloads nothing, so a line about who follows the links would describe nothing."""
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    with pytest.raises(ValueError, match="store"):
        sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester",
                              mode="store", fetch_by="project")


def test_the_download_plan_does_not_pair_a_project_fetch_notes_links_with_its_files(tmp_path):
    """The data store cannot name the files behind a folder link; the project's fetch function is what knows."""
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"), ("labels.gz", b"two")))
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester",
                          mode="fetch", fetch_by="project",
                          downloads=("https://drive.example.test/drive/folders/1a2b3c",))
    plan, problems = sourcenote.plan_downloads(sourcenote.read_note(folder))
    assert plan == [] and len(problems) == 1
    assert "fetch: project" in problems[0] and "fetch function" in problems[0]
    assert "does not list" not in problems[0] and "no '- download:' line provides" not in problems[0]


def test_a_fetch_value_the_reader_does_not_understand_is_still_paired_file_by_file(tmp_path):
    """A typo must not buy a note its way past the pairing, so anything but 'project' is checked as before."""
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    (folder / "source.md").write_text(
        "# MNIST\n\n- source: https://example.test/mnist\n- mode: fetch\n- fetch: projekt\n- licence: CC0\n"
        "- download: https://drive.example.test/drive/folders/1a2b3c\n\n## Files\n\n"
        f"- train.gz  sha256={sourcenote.sha256_of(folder / 'raw' / 'train.gz')}\n", encoding="utf-8")
    _plan, problems = sourcenote.plan_downloads(sourcenote.read_note(folder))
    assert any("does not list" in problem for problem in problems)


def test_a_project_fetch_notes_link_carrying_a_credential_is_still_reported(tmp_path):
    """Skipping the pairing must not skip this: a synced note may hold no secret, whoever follows its links."""
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester",
                          mode="fetch", fetch_by="project",
                          downloads=("https://drive.example.test/drive/folders/1a2b3c?token=deadbeef",))
    plan, problems = sourcenote.plan_downloads(sourcenote.read_note(folder))
    assert plan == []
    assert "credential" in problems[0] and "store mode" in problems[0]      # the credential comes first
    assert all("deadbeef" not in problem for problem in problems)


def test_credential_problems_names_every_link_that_carries_one_without_its_secret(tmp_path):
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester",
                          mode="fetch", downloads=("https://example.test/a.gz?token=abc123",
                                                   "https://example.test/b.gz",
                                                   "https://someone:letmein@example.test/c.gz"))
    problems = sourcenote.credential_problems(sourcenote.read_note(folder))
    assert len(problems) == 2                                   # the plain link is not one of them
    assert all("credential" in problem for problem in problems)
    assert all("abc123" not in problem and "letmein" not in problem for problem in problems)


def test_credential_problems_is_empty_when_no_link_carries_one(tmp_path):
    folder = make_dataset(tmp_path, files=(("train.gz", b"one"),))
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC0", acquired_by="Tester",
                          mode="fetch", downloads=("https://example.test/train.gz",))
    assert sourcenote.credential_problems(sourcenote.read_note(folder)) == []

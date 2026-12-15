"""Tests for the run-history helpers in runlib: write-once files, append-only JSON lines, code version, environment."""
import runlib


def test_write_once_writes_text_and_objects_and_refuses_to_overwrite(tmp_path):
    assert runlib.write_once(tmp_path / "git.txt", "abc123")
    assert (tmp_path / "git.txt").read_text() == "abc123\n"
    assert not runlib.write_once(tmp_path / "git.txt", "different")
    assert (tmp_path / "git.txt").read_text() == "abc123\n"
    assert runlib.write_once(tmp_path / "config.json", {"lr": 0.001})
    assert not runlib.write_once(tmp_path / "config.json", {"lr": 5})
    assert '"lr": 0.001' in (tmp_path / "config.json").read_text()


def test_append_jsonl_only_grows_and_read_jsonl_returns_every_line_in_order(tmp_path):
    path = tmp_path / "attempts.jsonl"
    assert runlib.read_jsonl(path) == []
    runlib.append_jsonl(path, {"event": "start"})
    runlib.append_jsonl(path, {"event": "resume", "step": 5})
    assert runlib.read_jsonl(path) == [{"event": "start"}, {"event": "resume", "step": 5}]


def test_code_version_prefers_the_marker_file_then_git_then_unknown(tmp_path):
    assert runlib.read_code_version(tmp_path) == "unknown"
    (tmp_path / "code_version.txt").write_text("deadbeef dirty\n")
    assert runlib.read_code_version(tmp_path) == "deadbeef dirty"


def test_environment_info_has_python_and_platform_and_the_extra_entries():
    info = runlib.environment_info({"device": "cpu"})
    assert set(info) == {"python", "platform", "device"} and info["device"] == "cpu"


def test_append_jsonl_starts_a_new_line_after_a_line_that_was_cut_off(tmp_path):
    path = tmp_path / "attempts.jsonl"
    path.write_text('{"event": "start"}\n{"time": 1, "event": "fai', encoding="utf-8")   # a machine lost mid-write
    runlib.append_jsonl(path, {"event": "resume"})
    assert path.read_text(encoding="utf-8").splitlines()[-1] == '{"event": "resume"}'


def test_attempt_number_skips_a_line_that_is_not_json_and_counts_the_starts_around_it(tmp_path):
    path = tmp_path / "attempts.jsonl"
    path.write_text('{"event": "start"}\n{"time": 1, "event": "fai\n{"event": "resume"}\n', encoding="utf-8")
    assert runlib.attempt_number(path) == 2

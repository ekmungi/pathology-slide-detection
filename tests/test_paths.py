"""Tests for paths.py: where the artifacts folder is, how the synced Drive folder is found, and the folder naming rules."""
from pathlib import Path

import pytest

import paths


def make_mount(tmp_path, *relative_dirs):
    for relative in relative_dirs:
        (tmp_path / relative).mkdir(parents=True)
    return tmp_path


def test_the_environment_variable_wins():
    assert paths.artifact_root({"ARTIFACT_ROOT": "/somewhere"}, on_colab=True) == Path("/somewhere")


def test_drive_artifacts_are_found_under_mydrive(tmp_path):
    mount = make_mount(tmp_path, f"MyDrive/ResearchArtifacts/{paths.PROJECT}")
    assert paths.drive_artifacts_dir({}, mount) == mount / "MyDrive" / "ResearchArtifacts" / paths.PROJECT


def test_drive_artifacts_are_found_in_a_computer_folder_synced_by_the_drive_app(tmp_path):
    mount = make_mount(tmp_path, f"Othercomputers/MY-PC/ResearchArtifacts/{paths.PROJECT}")
    assert paths.drive_artifacts_dir({}, mount) == mount / "Othercomputers" / "MY-PC" / "ResearchArtifacts" / paths.PROJECT


def test_a_synced_computer_folder_wins_over_mydrive_when_both_exist(tmp_path):
    mount = make_mount(tmp_path, f"MyDrive/ResearchArtifacts/{paths.PROJECT}",
                       f"Othercomputers/MY-PC/ResearchArtifacts/{paths.PROJECT}")
    assert paths.drive_artifacts_dir({}, mount) == mount / "Othercomputers" / "MY-PC" / "ResearchArtifacts" / paths.PROJECT


def test_with_several_synced_computers_the_first_by_name_wins(tmp_path):
    mount = make_mount(tmp_path, f"Othercomputers/ZED/ResearchArtifacts/{paths.PROJECT}",
                       f"Othercomputers/ALPHA/ResearchArtifacts/{paths.PROJECT}",
                       f"MyDrive/ResearchArtifacts/{paths.PROJECT}")
    assert paths.drive_artifacts_dir({}, mount) == mount / "Othercomputers" / "ALPHA" / "ResearchArtifacts" / paths.PROJECT


def test_the_drive_environment_variable_beats_both_drive_folders(tmp_path):
    mount = make_mount(tmp_path, f"MyDrive/ResearchArtifacts/{paths.PROJECT}",
                       f"Othercomputers/MY-PC/ResearchArtifacts/{paths.PROJECT}")
    assert paths.drive_artifacts_dir({"DRIVE_ARTIFACTS_DIR": "/x/y"}, mount) == Path("/x/y")


def test_on_colab_artifacts_follow_the_synced_computer_folder_when_both_exist(tmp_path):
    mount = make_mount(tmp_path, f"MyDrive/ResearchArtifacts/{paths.PROJECT}",
                       f"Othercomputers/MY-PC/ResearchArtifacts/{paths.PROJECT}")
    assert paths.artifact_root({}, on_colab=True, mount=mount) == mount / "Othercomputers" / "MY-PC" / "ResearchArtifacts" / paths.PROJECT


def test_the_drive_environment_variable_overrides_the_search(tmp_path):
    assert paths.drive_artifacts_dir({"DRIVE_ARTIFACTS_DIR": "/x/y"}, tmp_path) == Path("/x/y")


def test_drive_artifacts_are_none_when_nothing_matches(tmp_path):
    assert paths.drive_artifacts_dir({}, tmp_path) is None


def test_on_colab_with_the_folder_synced_artifacts_are_there(tmp_path):
    mount = make_mount(tmp_path, f"Othercomputers/MY-PC/ResearchArtifacts/{paths.PROJECT}")
    assert paths.artifact_root({}, on_colab=True, mount=mount) == mount / "Othercomputers" / "MY-PC" / "ResearchArtifacts" / paths.PROJECT


def test_on_colab_without_the_folder_the_machine_disk_is_used(tmp_path):
    assert paths.artifact_root({}, on_colab=True, mount=tmp_path) == Path("/content/artifacts")


def test_on_this_computer_the_research_artifacts_folder_is_used_when_it_exists(tmp_path):
    shared = make_mount(tmp_path, f"ResearchArtifacts/{paths.PROJECT}") / "ResearchArtifacts" / paths.PROJECT
    assert paths.artifact_root({}, on_colab=False, home=tmp_path) == shared


def test_on_this_computer_without_that_folder_artifacts_sits_in_the_project(tmp_path):
    assert paths.artifact_root({}, on_colab=False, home=tmp_path) == paths.project_root() / "artifacts"


def test_run_dir_builds_the_expected_path(tmp_path):
    assert paths.run_dir("exp-002", "run-007", tmp_path) == tmp_path / "experiments" / "exp-002" / "run-007"
    assert paths.run_dir("scratch", "smoke-001", tmp_path) == tmp_path / "scratch" / "smoke-001"


@pytest.mark.parametrize("exp, run_id", [("exp-1", "run-001"), ("exp-001", "run-1"), ("exp-001", "smoke-001"),
                                         ("scratch", "run-001"), ("experiment", "run-001")])
def test_bad_names_are_rejected(exp, run_id):
    with pytest.raises(ValueError):
        paths.check_names(exp, run_id)


def test_the_work_data_folder_is_the_machine_disk_on_colab():
    assert paths.work_data_dir({}, on_colab=True) == Path("/content/data")


def test_the_work_data_folder_on_this_computer_is_the_artifacts_data_folder(tmp_path):
    shared = make_mount(tmp_path, f"ResearchArtifacts/{paths.PROJECT}") / "ResearchArtifacts" / paths.PROJECT
    assert paths.work_data_dir({}, on_colab=False, home=tmp_path) == shared / "data"


def test_the_work_data_folder_follows_the_artifacts_fallback_when_the_shared_folder_is_missing(tmp_path):
    assert paths.work_data_dir({}, on_colab=False, home=tmp_path) == paths.project_root() / "artifacts" / "data"


def test_the_work_data_environment_variable_wins():
    assert paths.work_data_dir({"WORK_DATA_DIR": "/somewhere/else"}, on_colab=True) == Path("/somewhere/else")


def test_data_and_figure_folders(tmp_path):
    assert paths.data_dir(tmp_path) == tmp_path / "data"
    assert paths.figure_dir("02_pipeline", tmp_path) == tmp_path / "scratch" / "figures" / "02_pipeline"


# --- The four top-level folders, and the optional target level inside three of them ---


def test_the_four_top_level_folders(tmp_path):
    assert paths.experiments_dir(tmp_path) == tmp_path / "experiments"
    assert paths.exports_dir(tmp_path) == tmp_path / "exports"
    assert paths.scratch_dir(tmp_path) == tmp_path / "scratch"
    assert paths.data_dir(tmp_path) == tmp_path / "data"


def test_this_project_lists_its_four_detection_targets():
    # Cells and plaques are trained by the code here; colonies and viruses are built on their own branches and
    # already have runs in the artifacts folder, so every one of the four has to resolve to a path.
    assert paths.TARGETS == ("cells", "plaques", "colonies", "viruses")


@pytest.mark.parametrize("call", [
    lambda root: paths.experiments_dir(root, target="cells"),
    lambda root: paths.exports_dir(root, target="cells"),
    lambda root: paths.scratch_dir(root, target="cells"),
    lambda root: paths.exp_dir("exp-001", root, target="cells"),
    lambda root: paths.run_dir("exp-001", "run-001", root, target="cells"),
    lambda root: paths.figure_dir("02_pipeline", root, target="cells"),
    lambda root: paths.model_export_dir("exp-001-run-001", root, target="cells"),
    lambda root: paths.inferra_export_dir(root, target="cells"),
])
def test_any_target_is_refused_when_the_project_has_none(tmp_path, call, monkeypatch):
    monkeypatch.setattr(paths, "TARGETS", ())       # a project with one detection task has no target level
    with pytest.raises(ValueError, match="no targets"):
        call(tmp_path)


def test_a_target_outside_the_list_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TARGETS", ("cells", "plaques"))
    with pytest.raises(ValueError, match="colonies"):
        paths.experiments_dir(tmp_path, target="colonies")


@pytest.mark.parametrize("target", ["..", "cells/x", "cells\\x", "C:", "", " cells", "Cells"])
def test_a_target_that_is_not_a_plain_name_is_refused_even_when_it_is_listed(tmp_path, monkeypatch, target):
    monkeypatch.setattr(paths, "TARGETS", (target,))     # a project may not open a way out of the artifacts folder
    with pytest.raises(ValueError):
        paths.experiments_dir(tmp_path, target=target)


def test_the_target_level_sits_under_each_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TARGETS", ("cells", "plaques"))
    assert paths.experiments_dir(tmp_path, target="cells") == tmp_path / "experiments" / "cells"
    assert paths.exports_dir(tmp_path, target="plaques") == tmp_path / "exports" / "plaques"
    assert paths.scratch_dir(tmp_path, target="cells") == tmp_path / "scratch" / "cells"


def test_experiments_and_scratch_with_a_target(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TARGETS", ("cells",))
    assert paths.exp_dir("exp-002", tmp_path, target="cells") == tmp_path / "experiments" / "cells" / "exp-002"
    assert paths.run_dir("exp-002", "run-007", tmp_path, target="cells") == tmp_path / "experiments" / "cells" / "exp-002" / "run-007"
    assert paths.exp_dir("scratch", tmp_path, target="cells") == tmp_path / "scratch" / "cells"
    assert paths.run_dir("scratch", "smoke-001", tmp_path, target="cells") == tmp_path / "scratch" / "cells" / "smoke-001"
    assert paths.figure_dir("02_pipeline", tmp_path, target="cells") == tmp_path / "scratch" / "cells" / "figures" / "02_pipeline"


def test_exp_dir_without_a_target(tmp_path):
    assert paths.exp_dir("exp-002", tmp_path) == tmp_path / "experiments" / "exp-002"
    assert paths.exp_dir("scratch", tmp_path) == tmp_path / "scratch"


# --- Exports ---


def test_the_export_folders(tmp_path):
    assert paths.model_export_dir("exp-001-run-001", tmp_path) == tmp_path / "exports" / "models" / "exp-001-run-001"
    assert paths.inferra_export_dir(tmp_path) == tmp_path / "exports" / "inferra"


def test_the_export_folders_with_a_target(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TARGETS", ("plaques",))
    assert paths.model_export_dir("plaques-exp-001-run-001", tmp_path, target="plaques") == \
        tmp_path / "exports" / "plaques" / "models" / "plaques-exp-001-run-001"
    assert paths.inferra_export_dir(tmp_path, target="plaques") == tmp_path / "exports" / "plaques" / "inferra"


@pytest.mark.parametrize("model_id", ["..", "a/b", "a\\b", "", " x"])
def test_a_model_id_that_is_not_a_plain_name_is_refused(tmp_path, model_id):
    with pytest.raises(ValueError):
        paths.model_export_dir(model_id, tmp_path)


# --- One dataset: its folder, its raw files and its prepared copy ---


def test_the_dataset_folders(tmp_path):
    assert paths.dataset_dir("MNIST", tmp_path) == tmp_path / "data" / "MNIST"
    assert paths.raw_dir("MNIST", tmp_path) == tmp_path / "data" / "MNIST" / "raw"
    assert paths.prepared_dir("MNIST", tmp_path) == tmp_path / "data" / "MNIST" / "prepared"


@pytest.mark.parametrize("name", ["..", ".", "a/b", "a\\b", "C:", "", " MNIST", "MNIST "])
def test_a_dataset_name_that_is_not_one_plain_folder_name_is_refused(tmp_path, name):
    for build in (paths.dataset_dir, paths.raw_dir, paths.prepared_dir):
        with pytest.raises(ValueError):
            build(name, tmp_path)


# --- Nothing in the template points at the old unsynced cache folder ---


def test_the_template_no_longer_names_the_old_cache_folder():
    needle = "research" + "-data"          # built in two pieces so this test is not its own match
    template = Path(__file__).resolve().parents[1]
    checked, offenders = 0, []
    for path in sorted(template.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".ipynb", ".md", ".toml", ".cfg"):
            continue
        if "__pycache__" in path.parts or ".pytest_cache" in path.parts or path.name == Path(__file__).name:
            continue
        checked += 1
        if needle in path.read_text(encoding="utf-8", errors="replace"):
            offenders.append(path.relative_to(template).as_posix())
    assert checked > 10, "the scan found almost no template files, so it would pass for the wrong reason"
    assert offenders == []


def test_only_a_folder_that_drive_syncs_counts_as_synced(tmp_path, monkeypatch):
    # The two folders artifact_root falls back to are not synced: the Colab machine's own disk, and the git-ignored
    # folder inside the code folder. A test run refuses them, so its reading cannot be lost.
    monkeypatch.setattr(paths, "project_root", lambda: tmp_path / "proj")
    assert paths.is_synced(Path("/content/artifacts")) is False
    assert paths.is_synced("/content/artifacts/") is False
    assert paths.is_synced(tmp_path / "proj" / "artifacts") is False
    assert paths.is_synced(tmp_path / "home" / paths.ARTIFACTS_PARENT / paths.PROJECT) is True
    assert paths.is_synced(Path("/content/drive/MyDrive") / paths.ARTIFACTS_PARENT / paths.PROJECT) is True

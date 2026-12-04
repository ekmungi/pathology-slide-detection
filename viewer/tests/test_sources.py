"""Images added from the viewer's plus button: folders and pictures listed where they are."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from slideviewer import sources
from slideviewer.library import Library
from slideviewer.server import create_app


def picture(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((64, 64, 3), 180, dtype=np.uint8)).save(path)
    return path


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "data"
    picture(data / "inflammation" / "inside.png")
    outside = tmp_path / "elsewhere"
    picture(outside / "a.png")
    picture(outside / "deeper" / "b.jpg")
    picture(outside / ".hidden" / "c.png")
    (outside / "notes.txt").write_text("not an image")
    return data, outside


def test_no_file_means_no_added_images(folders):
    data, _ = folders
    assert sources.read_sources(data) == []
    assert sources.list_added(data) == []


def test_a_broken_file_is_read_as_empty(folders):
    data, _ = folders
    (data / sources.SOURCES_FILE).write_text("{not json")
    assert sources.read_sources(data) == []


def test_an_added_folder_lists_its_images_where_they_are(folders):
    data, outside = folders
    added = sources.add_sources(data, "inflammation", [outside])
    assert added.added == 2 and not added.refused
    images = sources.list_added(data)
    assert sorted(i.path.name for i in images) == ["a.png", "b.jpg"]  # no hidden folder, no text file
    assert all(i.task == "inflammation" for i in images)
    assert sorted(i.label for i in images) == ["elsewhere/a.png", "elsewhere/deeper/b.jpg"]
    assert not (data / "inflammation" / "a.png").exists()  # nothing is copied


def test_added_pictures_keep_their_ids_across_reads(folders):
    data, outside = folders
    sources.add_sources(data, "inflammation", [outside / "a.png"])
    first = sources.list_added(data)
    assert [i.label for i in first] == ["a.png"]
    assert [i.id for i in sources.list_added(data)] == [i.id for i in first]
    assert json.loads((data / sources.SOURCES_FILE).read_text())[0]["task"] == "inflammation"


def test_adding_the_same_path_twice_lists_it_once(folders):
    data, outside = folders
    sources.add_sources(data, "inflammation", [outside / "a.png"])
    again = sources.add_sources(data, "inflammation", [outside / "a.png", outside])
    assert again.added == 1  # only b.jpg is new
    assert len(sources.read_sources(data)) == 2
    assert len(sources.list_added(data)) == 2


def test_paths_that_cannot_be_added_are_refused_with_a_reason(folders):
    data, outside = folders
    added = sources.add_sources(
        data, "inflammation", [outside / "notes.txt", outside / "missing.png", data / "inflammation", outside.parent / "rel"]
    )
    assert added.added == 0
    assert len(added.refused) == 4
    assert sources.read_sources(data) == []


def test_an_added_path_that_disappears_is_skipped(folders):
    data, outside = folders
    sources.add_sources(data, "inflammation", [outside / "a.png"])
    (outside / "a.png").unlink()
    assert sources.list_added(data) == []


def test_the_library_lists_added_images_with_the_task(folders, tmp_path):
    data, outside = folders
    library = Library(data, tmp_path / "models", device="cpu")
    assert len(library.images("inflammation")) == 1
    sources.add_sources(data, "inflammation", [outside])
    library.forget_scan()
    names = sorted(i.label for i in library.images("inflammation").values())
    assert names == ["elsewhere/a.png", "elsewhere/deeper/b.jpg", "inside.png"]
    added_id = next(i.id for i in library.images().values() if i.path.name == "a.png")
    assert library.thumbnail(added_id).startswith(b"\xff\xd8")


@pytest.fixture
def client(folders, tmp_path):
    data, _ = folders
    (tmp_path / "models").mkdir()
    return TestClient(create_app(data, tmp_path / "models", device="cpu"), base_url="http://127.0.0.1:8000")


def test_the_plus_button_adds_what_the_dialog_returns(client, folders, monkeypatch):
    _, outside = folders
    asked = []
    monkeypatch.setattr(sources, "choose_paths", lambda kind: asked.append(kind) or [outside / "a.png"])
    answer = client.post("/api/sources", json={"task": "inflammation", "kind": "files"})
    assert answer.status_code == 200, answer.text
    assert answer.json()["added"] == 1 and asked == ["files"]
    labels = [i["name"] for i in client.get("/api/images?task=inflammation").json()]
    assert "a.png" in labels


def test_a_cancelled_dialog_adds_nothing(client, monkeypatch):
    monkeypatch.setattr(sources, "choose_paths", lambda kind: [])
    answer = client.post("/api/sources", json={"task": "inflammation", "kind": "folder"})
    assert answer.status_code == 200 and answer.json() == {"added": 0, "refused": [], "cancelled": True}


def test_the_plus_button_needs_a_known_task_and_kind(client, monkeypatch):
    monkeypatch.setattr(sources, "choose_paths", lambda kind: pytest.fail("no dialog should open"))
    assert client.post("/api/sources", json={"task": "no-such-task", "kind": "files"}).status_code == 404
    assert client.post("/api/sources", json={"task": "inflammation", "kind": "anything"}).status_code == 422


def test_another_site_cannot_open_the_dialog(client, monkeypatch):
    monkeypatch.setattr(sources, "choose_paths", lambda kind: pytest.fail("no dialog should open"))
    refused = client.post("/api/sources", json={"task": "inflammation", "kind": "files"}, headers={"Sec-Fetch-Site": "cross-site"})
    assert refused.status_code == 403


def test_the_dialog_offers_every_kind_of_image_the_viewer_opens():
    from slideviewer import dialog

    assert set(dialog.PATTERNS.split()) == {f"*{s}" for s in sources.SUFFIXES}
    assert dialog.main(["anything"]) == 2


def test_one_folder_added_to_two_tasks_shows_in_both(folders):
    data, outside = folders
    sources.add_sources(data, "inflammation", [outside])
    again = sources.add_sources(data, "viral-plaques", [outside])
    assert again.added == 2
    tasks = sorted({i.task for i in sources.list_added(data)})
    assert tasks == ["inflammation", "viral-plaques"]
    assert len(sources.list_added(data)) == 4


def test_a_folder_holding_the_data_folder_is_refused(folders):
    data, _ = folders
    added = sources.add_sources(data, "inflammation", [data.parent])
    assert added.added == 0 and "holds the viewer's data folder" in added.refused[0]


def test_an_unreadable_list_is_never_overwritten(folders):
    data, outside = folders
    (data / sources.SOURCES_FILE).write_text('[{"task": "inflammation", "path": "x"},]')  # a hand edit gone wrong
    with pytest.raises(sources.SourcesUnreadable):
        sources.add_sources(data, "inflammation", [outside / "a.png"])
    assert (data / sources.SOURCES_FILE).read_text().endswith(",]")

"""Tasks: one image folder per task, the task's models, thumbnails, and scored runs on labelled pictures."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from skimage.draw import disk

from slideviewer.server import create_app

CENTRES = [(40, 40), (40, 120), (120, 80), (200, 200)]  # (y, x) of the nuclei drawn on the labelled tile


@pytest.fixture
def client(tmp_path):
    data, models = tmp_path / "data", tmp_path / "models"
    (data / "inflammation").mkdir(parents=True)
    (data / "viral-plaques").mkdir()
    models.mkdir()
    pixels = np.full((256, 256, 3), (232, 182, 212), dtype=np.uint8)
    for y, x in CENTRES:
        rr, cc = disk((y, x), 5, shape=pixels.shape[:2])
        pixels[rr, cc] = (70, 40, 140)
    Image.fromarray(pixels).save(data / "inflammation" / "tile.png")
    (data / "inflammation" / "tile.json").write_text(json.dumps({"mpp": 0.5}))
    cells = [{"x": x, "y": y, "cls": "lymphocyte"} for y, x in CENTRES[:3]]  # the fourth nucleus is not marked
    (data / "inflammation" / "tile.truth.json").write_text(json.dumps({"note": "Development split.", "cells": cells}))
    Image.fromarray(pixels).save(data / "viral-plaques" / "plate.png")
    Image.fromarray(pixels).save(data / "loose.png")  # outside any task folder
    return TestClient(create_app(data, models, device="cpu"), base_url="http://127.0.0.1:8000")


def test_tasks_come_from_the_image_folders_and_the_models(client):
    tasks = {t["id"]: t for t in client.get("/api/tasks").json()}
    assert list(tasks) == ["inflammation", "viral-plaques"]  # the default task first
    assert tasks["inflammation"]["images"] == 2 and tasks["inflammation"]["models"] >= 1  # tile.png and loose.png
    assert tasks["viral-plaques"] == {"id": "viral-plaques", "name": "Viral plaques", "images": 1, "models": 0, "protocol": {}}


def test_images_are_listed_per_task_with_a_thumbnail(client):
    shown = [i for i in client.get("/api/images", params={"task": "inflammation"}).json() if i["name"] == "tile.png"]
    assert [(i["name"], i["labelled"]) for i in shown] == [("tile.png", True)]
    assert len(client.get("/api/images").json()) == 3  # without a task, every image
    thumb = client.get(f"/api/images/{shown[0]['id']}/thumbnail")
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"


def test_models_carry_their_task(client):
    assert {m["task"] for m in client.get("/api/models").json()} == {"inflammation"}


def test_a_run_on_a_labelled_picture_is_scored_against_the_marked_cells(client):
    tile = client.get("/api/images", params={"task": "inflammation"}).json()[0]["id"]
    info = client.get(f"/api/images/{tile}").json()
    assert info["labelled"] and len(info["truth"]) == 3 and info["truth_note"] == "Development split."
    assert not info["mpp_assumed"]  # tile.json beside tile.png gives the resolution
    body = {"image": tile, "model": "classic", "x": 0, "y": 0, "w": 256, "h": 256, "group": "selection-1"}
    result = client.post("/api/detect", json=body).json()
    assert len(result["cells"]) == 4 and len(result["truth"]) == 3
    assert all(t["matched"] for t in result["truth"])  # the classical finder has no classes, so class is ignored
    assert sum(not c["matched"] for c in result["cells"]) == 1  # the unmarked nucleus has no partner
    total = next(r for r in result["rows"] if r["name"] == "any nucleus")
    assert (total["true"], total["found"], total["tp"]) == (3, 4, 3)


def test_a_region_scores_only_the_cells_inside_it(client):
    tile = client.get("/api/images", params={"task": "inflammation"}).json()[0]["id"]
    body = {"image": tile, "model": "classic", "x": 0, "y": 0, "w": 160, "h": 100}  # the two top nuclei
    result = client.post("/api/detect", json=body).json()
    assert len(result["cells"]) == 2 and len(result["truth"]) == 2


def test_only_the_last_images_opened_stay_open_and_thumbnails_are_cached_on_disk(tmp_path):
    from slideviewer.library import OPEN_IMAGES, THUMBNAIL_FOLDER, Library

    data = tmp_path / "data" / "inflammation"
    data.mkdir(parents=True)
    for i in range(OPEN_IMAGES + 2):
        Image.fromarray(np.full((64, 64, 3), 40 * i, dtype=np.uint8)).save(data / f"p{i}.png")
    library = Library(tmp_path / "data", tmp_path / "models", device="cpu")
    ids = list(library.images())
    library.thumbnail(ids[0])
    assert not library._sources  # a thumbnail does not keep its image open
    assert len(list((tmp_path / "data" / THUMBNAIL_FOLDER).glob("*.jpg"))) == 1
    assert len(library.images()) == OPEN_IMAGES + 2  # the thumbnail folder holds no images to list
    for image_id in ids:
        library.source(image_id)
    assert list(library._sources) == ids[-OPEN_IMAGES:]  # the image on screen and the ones just before


def test_a_case_file_says_which_models_have_seen_the_picture_and_a_protocol_sets_the_layout(tmp_path):
    data, models = tmp_path / "data", tmp_path / "models"
    (data / "inflammation").mkdir(parents=True)
    models.mkdir()
    Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8)).save(data / "inflammation" / "tile.png")
    case = {"source": "dpath", "split": "test", "note": "CoNIC test tile.",
            "seen": {"kongnet-conic": "seen", "ours": "not seen", "odd": "perhaps"}}
    (data / "inflammation" / "tile.case.json").write_text(json.dumps(case))
    protocol = {"panes": 2, "line_up": ["truth", "kongnet-conic"], "marks": False,
                "colors": {"found": {"lymphocyte": "#ff0000", "plasma": "red"}}}
    (data / "inflammation" / "protocol.json").write_text(json.dumps(protocol))
    client = TestClient(create_app(data, models, device="cpu"), base_url="http://127.0.0.1:8000")
    image = client.get("/api/images", params={"task": "inflammation"}).json()[0]
    assert image["case"]["seen"] == {"kongnet-conic": "seen", "ours": "not seen"}  # an unknown wording is dropped
    assert client.get(f"/api/images/{image['id']}").json()["case"]["split"] == "test"
    task = client.get("/api/tasks").json()[0]
    assert task["protocol"] == {"panes": 2, "line_up": ["truth", "kongnet-conic"], "marks": False,
                                "colors": {"found": {"lymphocyte": "#ff0000"}}}  # only #rrggbb colours


def test_a_broken_case_file_is_ignored(tmp_path):
    from slideviewer.library import read_case

    broken = tmp_path / "x.case.json"
    broken.write_text("{not json")
    assert read_case(broken) == {"source": "", "split": "", "note": "", "seen": {}}


def test_images_at_the_root_of_the_data_folder_belong_to_the_default_task(client):
    """A data folder from before tasks existed keeps working: its images join the default task."""
    shown = client.get("/api/images", params={"task": "inflammation"}).json()
    assert sorted(i["name"] for i in shown) == ["loose.png", "tile.png"]
    assert all(i["task"] == "inflammation" for i in shown)


def test_a_truth_file_that_cannot_be_read_leaves_the_picture_unlabelled(tmp_path):
    data = tmp_path / "data" / "inflammation"
    data.mkdir(parents=True)
    Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8)).save(data / "plate.png")
    (data / "plate.truth.json").write_text(json.dumps({"cells": [{"x": 5, "y": 5, "cls": "plaque"}]}))  # not a CoNIC class
    Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8)).save(data / "broken.png")
    (data / "broken.truth.json").write_text("{not json")
    client = TestClient(create_app(tmp_path / "data", tmp_path / "models", device="cpu"), base_url="http://127.0.0.1:8000")
    shown = client.get("/api/images", params={"task": "inflammation"})
    assert shown.status_code == 200
    assert {i["name"]: i["labelled"] for i in shown.json()} == {"broken.png": False, "plate.png": False}


def test_the_image_list_scans_the_data_folder_once(tmp_path, monkeypatch):
    """Listing many images must not rescan the folder for every image's marks and case file."""
    import slideviewer.library as library_module
    from slideviewer.library import Library

    data = tmp_path / "data" / "inflammation"
    data.mkdir(parents=True)
    for n in range(20):
        Image.fromarray(np.full((16, 16, 3), 200, dtype=np.uint8)).save(data / f"tile-{n}.png")
    scans = []
    real = library_module.list_images
    monkeypatch.setattr(library_module, "list_images", lambda folder: scans.append(folder) or real(folder))
    library = Library(tmp_path / "data", tmp_path / "models", device="cpu")
    for image_id in library.images("inflammation"):
        library.truth(image_id)
        library.case(image_id)
    assert len(scans) == 1


def test_thumbnails_asked_for_at_once_all_arrive(tmp_path):
    """The start-up thumbnail pass and the page can ask for the same thumbnail at the same time."""
    from concurrent.futures import ThreadPoolExecutor

    from slideviewer.library import THUMBNAIL_FOLDER, Library

    data = tmp_path / "data" / "inflammation"
    data.mkdir(parents=True)
    Image.fromarray(np.full((512, 512, 3), 200, dtype=np.uint8)).save(data / "tile.png")
    library = Library(tmp_path / "data", tmp_path / "models", device="cpu")
    image_id = next(iter(library.images()))
    for _ in range(10):
        for cached in (tmp_path / "data" / THUMBNAIL_FOLDER).glob("*"):
            cached.unlink()
        with ThreadPoolExecutor(4) as pool:
            pictures = list(pool.map(lambda _: library.thumbnail(image_id), range(4)))
        assert all(p.startswith(b"\xff\xd8") for p in pictures)  # every caller got a JPEG
    assert not list((tmp_path / "data" / THUMBNAIL_FOLDER).glob("*.part"))  # no half-written file is left

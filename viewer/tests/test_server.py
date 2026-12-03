"""The web server: image list, viewer tiles, model list and detection runs."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from skimage.draw import disk

from slideviewer.server import create_app


@pytest.fixture
def client(tmp_path):
    data, models = tmp_path / "data", tmp_path / "models"
    data.mkdir()
    models.mkdir()
    pixels = np.full((600, 600, 3), (232, 182, 212), dtype=np.uint8)
    for x in range(30, 600, 60):
        for y in range(30, 600, 60):
            rr, cc = disk((y, x), 5, shape=pixels.shape[:2])
            pixels[rr, cc] = (70, 40, 140)
    Image.fromarray(pixels).save(data / "tissue.png")
    # The address a browser on this computer uses; the server refuses any other Host header.
    return TestClient(create_app(data, models, device="cpu"), base_url="http://127.0.0.1:8000")


def image_id(client):
    return client.get("/api/images").json()[0]["id"]


def test_image_list_and_info(client):
    images = client.get("/api/images").json()
    assert [i["name"] for i in images] == ["tissue.png"]
    info = client.get(f"/api/images/{images[0]['id']}").json()
    assert info["width"] == 600 and info["mpp"] == 0.5


def test_requests_naming_another_host_are_refused(client):
    # A web page that points its own domain name at 127.0.0.1 (DNS rebinding) still sends its
    # own name in the Host header, so the server must refuse it before reading any slide.
    assert client.get("/api/images", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/dz/nope.dzi", headers={"Host": "evil.example:8000"}).status_code == 400


def test_requests_naming_this_computer_are_served(client):
    for host in ("127.0.0.1:8766", "localhost:8000", "localhost"):
        assert client.get("/api/images", headers={"Host": host}).status_code == 200


def test_posts_from_other_sites_are_refused(client):
    # A page elsewhere could otherwise cancel a run or start one with a plain cross-site POST
    assert client.post("/api/cancel", headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.post("/api/cancel", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.post("/api/cancel", headers={"Origin": "http://127.0.0.1:8766", "Sec-Fetch-Site": "same-origin"}).status_code == 200


def test_page_and_scripts_are_revalidated_on_every_load(client):
    # After an update the browser must fetch the new page, never show a cached old one
    assert client.get("/").headers["Cache-Control"] == "no-cache"
    assert client.get("/static/app.js").headers["Cache-Control"] == "no-cache"


def test_unknown_image_is_404(client):
    assert client.get("/api/images/nope").status_code == 404
    assert client.get("/dz/nope.dzi").status_code == 404


def test_deep_zoom_descriptor_and_tiles(client):
    iid = image_id(client)
    assert "Image" in client.get(f"/dz/{iid}.dzi").text
    level = client.get(f"/api/images/{iid}").json()["dz_levels"] - 1
    tile = client.get(f"/dz/{iid}_files/{level}/0_0.jpeg")
    assert tile.status_code == 200 and tile.headers["content-type"] == "image/jpeg"
    assert client.get(f"/dz/{iid}_files/{level}/50_50.jpeg").status_code == 404
    assert client.get(f"/dz/{iid}_files/{level}/x_y.jpeg").status_code == 404


def test_model_list(client):
    models = {m["id"]: m for m in client.get("/api/models").json()}
    assert models["classic"]["available"]
    assert not models["kongnet-conic"]["available"]


def test_detect_counts_cells(client):
    body = {"image": image_id(client), "model": "classic", "x": 0, "y": 0, "w": 600, "h": 600}
    result = client.post("/api/detect", json=body).json()
    assert abs(result["counts"]["nucleus"] - 100) <= 3
    assert len(result["cells"]) == result["counts"]["nucleus"]


def test_detect_validates_input(client):
    iid = image_id(client)
    base = {"image": iid, "model": "classic", "x": 0, "y": 0, "w": 100, "h": 100}
    assert client.post("/api/detect", json={**base, "w": 0}).status_code == 422
    assert client.post("/api/detect", json={**base, "model": "nope"}).status_code == 404
    assert client.post("/api/detect", json={**base, "image": "nope"}).status_code == 404
    assert client.post("/api/detect", json={**base, "x": 5000, "y": 5000}).status_code == 400
    missing = client.post("/api/detect", json={**base, "model": "kongnet-conic"})
    assert missing.status_code == 503 and "weights" in missing.json()["detail"]


def test_page_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "openseadragon" in page.text.lower()

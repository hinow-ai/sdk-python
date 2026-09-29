"""The optional HTTP API, driven through FastAPI's test client."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from hinow_vision import ImageIndex  # noqa: E402
from hinow_vision.server import create_app  # noqa: E402

RED = (220, 40, 40)
BLUE = (40, 40, 220)
ANA = (10, 200, 10)
JACKET = (255, 0, 0)
DENIM = (60, 90, 180)


@pytest.fixture
def client(tmp_path, visual_encoder, face_encoder, region_encoder):
    with ImageIndex(
        tmp_path / "server.db",
        visual_encoder=visual_encoder,
        face_encoder=face_encoder,
        region_encoder=region_encoder,
    ) as index:
        yield TestClient(create_app(index))


def upload(path):
    return {"file": (path.name, path.read_bytes(), "image/png")}


def test_index_then_search(client, make_image):
    red = make_image("red.png", RED)
    response = client.post("/images", files=upload(red), data={"spaces": "visual"})
    assert response.status_code == 200
    assert response.json()["visual"] is True

    client.post("/images", files=upload(make_image("blue.png", BLUE)), data={"spaces": "visual"})

    query = make_image("nearly-red.png", (215, 45, 45))
    matches = client.post("/search?top_k=1", files=upload(query)).json()["matches"]

    assert matches[0]["path"] == "red.png"


def test_identify(client, make_image):
    client.post(
        "/images",
        files=upload(make_image("ana.png", RED, faces=[ANA])),
        data={"person": "Ana Souza"},
    )

    query = make_image("ana-elsewhere.png", BLUE, faces=[ANA])
    people = client.post("/identify", files=upload(query)).json()["people"]

    assert people[0]["person"] == "Ana Souza"
    assert client.get("/persons").json() == [{"person": "Ana Souza", "faces": 1}]


def test_identify_without_a_face_is_422(client, make_image):
    response = client.post("/identify", files=upload(make_image("landscape.png", BLUE)))

    assert response.status_code == 422


def test_regions(client, make_image):
    client.post(
        "/images",
        files=upload(make_image("shop.png", RED, regions=[(JACKET, DENIM)])),
        data={"spaces": "region"},
    )

    query = make_image("street.png", BLUE, regions=[(JACKET, DENIM)])
    regions = client.post("/regions", files=upload(query)).json()["regions"]

    assert regions[0]["label"] == "jacket"
    assert regions[0]["matches"][0]["path"] == "shop.png"
    assert client.get("/labels").json() == [{"label": "jacket", "vectors": 1}]


def test_regions_without_objects_is_422(client, make_image):
    response = client.post("/regions", files=upload(make_image("empty.png", RED)))

    assert response.status_code == 422


def test_search_text(client, make_image):
    client.post("/images", files=upload(make_image("red.png", RED)), data={"spaces": "visual"})
    client.post("/images", files=upload(make_image("blue.png", BLUE)), data={"spaces": "visual"})

    matches = client.get("/search-text", params={"q": "a red thing", "top_k": 1}).json()["matches"]

    assert matches[0]["path"] == "red.png"


def test_search_text_against_a_space_that_cannot_read_text_is_501(client, make_image):
    client.post("/images", files=upload(make_image("ana.png", RED, faces=[ANA])))

    response = client.get("/search-text", params={"q": "a person", "space": "face"})

    assert response.status_code == 501


def test_a_malformed_upload_never_reaches_the_index(client, make_image):
    """Starlette rejects a nameless part during validation, before the handler."""
    response = client.post("/images", files={"file": ("", b"not-an-image", "image/png")})

    assert response.status_code == 422
    assert client.get("/stats").json()["images"] == 0


def test_an_explicit_path_overrides_the_filename(client, make_image):
    red = make_image("red.png", RED)

    response = client.post(
        "/images",
        files=upload(red),
        data={"path": "catalogue/sku-A100.png", "spaces": "visual"},
    )

    assert response.status_code == 200
    assert response.json()["path"] == "catalogue/sku-A100.png"


def test_stats(client, make_image):
    client.post("/images", files=upload(make_image("red.png", RED)), data={"spaces": "visual"})

    stats = client.get("/stats").json()

    assert stats["images"] == 1
    assert stats["visual_vectors"] == 1

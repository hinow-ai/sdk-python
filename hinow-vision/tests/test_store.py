from __future__ import annotations

import numpy as np
import pytest

from hinow_vision.errors import DimensionMismatch, ImageNotIndexed
from hinow_vision.store import Store


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "store.db") as opened:
        yield opened


def _vec(*values: float) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_add_image_is_idempotent_per_path(store):
    first = store.add_image("/photos/a.png", "sha-a", 10, 20)
    second = store.add_image("/photos/a.png", "sha-a", 10, 20)
    assert first.id == second.id
    assert len(store.images()) == 1


def test_search_ranks_by_cosine(store):
    image = store.add_image("/photos/a.png", "sha-a", 4, 4)
    other = store.add_image("/photos/b.png", "sha-b", 4, 4)
    store.add_vector(image.id, "visual", "enc", _vec(1, 0, 0))
    store.add_vector(other.id, "visual", "enc", _vec(0, 1, 0))

    results = store.search("visual", "enc", _vec(1, 0.1, 0), top_k=2)

    assert [row["path"] for row in results] == ["/photos/a.png", "/photos/b.png"]
    assert results[0]["score"] > results[1]["score"]


def test_search_honours_min_score(store):
    image = store.add_image("/photos/a.png", "sha-a", 4, 4)
    store.add_vector(image.id, "visual", "enc", _vec(1, 0, 0))

    assert store.search("visual", "enc", _vec(0, 1, 0), top_k=5, min_score=0.5) == []


def test_search_excludes_images(store):
    first = store.add_image("/photos/a.png", "sha-a", 4, 4)
    second = store.add_image("/photos/b.png", "sha-b", 4, 4)
    store.add_vector(first.id, "visual", "enc", _vec(1, 0, 0))
    store.add_vector(second.id, "visual", "enc", _vec(1, 0, 0))

    results = store.search("visual", "enc", _vec(1, 0, 0), top_k=5, exclude_image_ids=[first.id])

    assert [row["path"] for row in results] == ["/photos/b.png"]


def test_search_persons_only_skips_unlabelled(store):
    known = store.add_image("/photos/known.png", "sha-k", 4, 4)
    stranger = store.add_image("/photos/stranger.png", "sha-s", 4, 4)
    store.add_vector(known.id, "face", "enc", _vec(1, 0, 0), person="Ana")
    store.add_vector(stranger.id, "face", "enc", _vec(1, 0, 0))

    results = store.search("face", "enc", _vec(1, 0, 0), top_k=5, persons_only=True)

    assert [row["person"] for row in results] == ["Ana"]


def test_overfetch_still_fills_top_k_when_most_rows_are_filtered(store):
    """The ranked window is widened until top_k survivors are found."""
    target = store.add_image("/photos/target.png", "sha-t", 4, 4)
    store.add_vector(target.id, "face", "enc", _vec(0, 0, 1), person="Ana")
    # 200 closer-but-unlabelled faces sit between the query and the target.
    for position in range(200):
        noise = store.add_image(f"/photos/noise-{position}.png", f"sha-{position}", 4, 4)
        store.add_vector(noise.id, "face", "enc", _vec(1, 0, 0.01 * position))

    results = store.search("face", "enc", _vec(1, 0, 0.2), top_k=1, persons_only=True)

    assert [row["person"] for row in results] == ["Ana"]


def test_dimension_mismatch_on_write(store):
    image = store.add_image("/photos/a.png", "sha-a", 4, 4)
    store.add_vector(image.id, "visual", "enc", _vec(1, 0, 0))

    with pytest.raises(DimensionMismatch):
        store.add_vector(image.id, "visual", "enc", _vec(1, 0, 0, 0))


def test_dimension_mismatch_on_query(store):
    image = store.add_image("/photos/a.png", "sha-a", 4, 4)
    store.add_vector(image.id, "visual", "enc", _vec(1, 0, 0))

    with pytest.raises(DimensionMismatch):
        store.search("visual", "enc", _vec(1, 0, 0, 0), top_k=1)


def test_removing_an_image_drops_its_vectors(store):
    image = store.add_image("/photos/a.png", "sha-a", 4, 4)
    store.add_vector(image.id, "visual", "enc", _vec(1, 0, 0))

    assert store.remove_image("/photos/a.png") is True
    assert store.count_vectors() == 0
    assert store.search("visual", "enc", _vec(1, 0, 0), top_k=5) == []
    assert store.remove_image("/photos/a.png") is False


def test_label_image_faces_requires_a_known_image(store):
    with pytest.raises(ImageNotIndexed):
        store.label_image_faces(999, "Ana")


def test_persons_counts_faces(store):
    image = store.add_image("/photos/a.png", "sha-a", 4, 4)
    store.add_vector(image.id, "face", "enc", _vec(1, 0, 0), person="Ana")
    store.add_vector(image.id, "face", "enc", _vec(0, 1, 0), person="Ana")

    assert store.persons() == [("Ana", 2)]


def test_index_survives_reopening(tmp_path):
    path = tmp_path / "persisted.db"
    with Store(path) as store:
        image = store.add_image("/photos/a.png", "sha-a", 4, 4)
        store.add_vector(image.id, "visual", "enc", _vec(1, 0, 0))

    with Store(path) as reopened:
        results = reopened.search("visual", "enc", _vec(1, 0, 0), top_k=1)
        assert results[0]["path"] == "/photos/a.png"


def test_search_can_be_restricted_to_labels(store):
    jacket = store.add_image("/photos/jacket.png", "sha-j", 4, 4)
    shoe = store.add_image("/photos/shoe.png", "sha-s", 4, 4)
    store.add_vector(jacket.id, "region", "enc", _vec(1, 0, 0), extra={"label": "jacket"})
    store.add_vector(shoe.id, "region", "enc", _vec(1, 0, 0), extra={"label": "shoe"})

    results = store.search("region", "enc", _vec(1, 0, 0), top_k=5, labels=["jacket"])

    assert [row["path"] for row in results] == ["/photos/jacket.png"]


def test_label_filtering_survives_the_overfetch_path(store):
    """The wanted label sits below 200 better-scoring rows of another label."""
    target = store.add_image("/photos/jacket.png", "sha-j", 4, 4)
    store.add_vector(target.id, "region", "enc", _vec(0, 0, 1), extra={"label": "jacket"})
    for position in range(200):
        other = store.add_image(f"/photos/shoe-{position}.png", f"sha-{position}", 4, 4)
        store.add_vector(
            other.id, "region", "enc", _vec(1, 0, 0.01 * position), extra={"label": "shoe"}
        )

    results = store.search("region", "enc", _vec(1, 0, 0.2), top_k=1, labels=["jacket"])

    assert [row["path"] for row in results] == ["/photos/jacket.png"]


def test_labels_reports_what_is_stored(store):
    image = store.add_image("/photos/a.png", "sha-a", 4, 4)
    store.add_vector(image.id, "region", "enc", _vec(1, 0, 0), extra={"label": "jacket"})
    store.add_vector(image.id, "region", "enc", _vec(0, 1, 0), extra={"label": "jacket"})
    store.add_vector(image.id, "region", "enc", _vec(0, 0, 1), extra={"label": "bag"})

    assert store.labels() == [("jacket", 2), ("bag", 1)]


def test_vectors_without_a_label_are_not_reported(store):
    image = store.add_image("/photos/a.png", "sha-a", 4, 4)
    store.add_vector(image.id, "face", "enc", _vec(1, 0, 0))

    assert store.labels("face") == []

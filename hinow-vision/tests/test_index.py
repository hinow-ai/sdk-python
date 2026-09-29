from __future__ import annotations

import pytest

from hinow_vision.errors import ImageNotIndexed, NoFaceDetected

RED = (220, 40, 40)
BLUE = (40, 40, 220)
ANA = (10, 200, 10)
BRUNO = (200, 10, 200)


def test_add_records_both_spaces(index, make_image):
    photo = make_image("ana.png", RED, faces=[ANA])

    result = index.add(photo)

    assert result.visual is True
    assert result.faces == 1
    assert result.skipped is False
    assert index.stats()["images"] == 1


def test_re_adding_the_same_path_is_a_no_op(index, make_image):
    photo = make_image("ana.png", RED, faces=[ANA])
    index.add(photo)

    again = index.add(photo)

    assert again.skipped is True
    assert index.stats()["vectors"] == 2  # one visual + one face, not four


def test_reindex_forces_a_rewrite(index, make_image):
    photo = make_image("ana.png", RED, faces=[ANA])
    index.add(photo)

    index.add(photo, reindex=True)

    assert index.stats()["vectors"] == 4


def test_visual_search_puts_the_closest_look_alike_first(index, make_image):
    index.add(make_image("red.png", RED), spaces=["visual"])
    index.add(make_image("blue.png", BLUE), spaces=["visual"])
    query = make_image("nearly-red.png", (215, 45, 45))

    matches = index.search(query, top_k=2)

    assert matches[0].image.path.endswith("red.png")
    assert matches[0].score > matches[1].score


def test_search_skips_the_query_image_itself(index, make_image):
    photo = make_image("red.png", RED)
    index.add(photo, spaces=["visual"])
    index.add(make_image("blue.png", BLUE), spaces=["visual"])

    matches = index.search(photo, top_k=5)

    assert [m.image.path for m in matches] == [str(make_image("blue.png", BLUE))]


def test_search_can_include_the_query_image(index, make_image):
    photo = make_image("red.png", RED)
    index.add(photo, spaces=["visual"])

    matches = index.search(photo, top_k=5, exclude_self=False)

    assert matches[0].image.path == str(photo)
    assert matches[0].score == pytest.approx(1.0, abs=1e-5)


def test_identify_finds_the_enrolled_person(index, make_image):
    index.add(make_image("ana-1.png", RED, faces=[ANA]), person="Ana Souza")
    index.add(make_image("bruno-1.png", BLUE, faces=[BRUNO]), person="Bruno Lima")
    query = make_image("ana-at-the-beach.png", (90, 160, 200), faces=[ANA])

    people = index.identify(query)

    assert people[0].person == "Ana Souza"
    assert people[0].score > index.face_threshold


def test_identify_ignores_faces_nobody_named(index, make_image):
    index.add(make_image("stranger.png", RED, faces=[ANA]))  # indexed, unlabelled
    query = make_image("query.png", RED, faces=[ANA])

    assert index.identify(query) == []


def test_identify_reads_every_face_when_asked(index, make_image):
    index.add(make_image("ana.png", RED, faces=[ANA]), person="Ana Souza")
    index.add(make_image("bruno.png", BLUE, faces=[BRUNO]), person="Bruno Lima")
    group = make_image("group.png", (128, 128, 128), faces=[ANA, BRUNO])

    largest_only = index.identify(group)
    everyone = index.identify(group, max_faces=None)

    assert len(largest_only) == 1
    assert {person.person for person in everyone} == {"Ana Souza", "Bruno Lima"}


def test_search_faces_returns_one_result_per_face(index, make_image):
    index.add(make_image("ana.png", RED, faces=[ANA]), person="Ana Souza")
    group = make_image("group.png", (128, 128, 128), faces=[ANA, BRUNO])

    queries = index.search_faces(group)

    assert len(queries) == 2
    assert queries[0].best is not None and queries[0].best.person == "Ana Souza"
    assert queries[1].matches == []  # Bruno is not in the index


def test_face_search_on_a_faceless_image_raises(index, make_image):
    index.add(make_image("ana.png", RED, faces=[ANA]), person="Ana Souza")

    with pytest.raises(NoFaceDetected):
        index.identify(make_image("landscape.png", BLUE))


def test_label_names_an_already_indexed_image(index, make_image):
    photo = make_image("ana.png", RED, faces=[ANA])
    index.add(photo)
    assert index.identify(make_image("q.png", BLUE, faces=[ANA])) == []

    labelled = index.label(photo, "Ana Souza")

    assert labelled == 1
    assert index.identify(make_image("q.png", BLUE, faces=[ANA]))[0].person == "Ana Souza"


def test_adding_with_a_person_labels_existing_faces(index, make_image):
    photo = make_image("ana.png", RED, faces=[ANA])
    index.add(photo)

    result = index.add(photo, person="Ana Souza")

    assert result.faces == 1
    assert index.persons() == [("Ana Souza", 1)]


def test_label_rejects_unknown_images(index, make_image):
    with pytest.raises(ImageNotIndexed):
        index.label(make_image("never-indexed.png", RED), "Ana Souza")


def test_add_dir_walks_recursively(index, make_image, tmp_path):
    make_image("album/a.png", RED)
    make_image("album/nested/b.png", BLUE)
    (tmp_path / "album" / "notes.txt").write_text("not an image")

    results = index.add_dir(tmp_path / "album")

    assert len(results) == 2


def test_remove_drops_the_image(index, make_image):
    photo = make_image("red.png", RED)
    index.add(photo, spaces=["visual"])

    assert index.remove(photo) is True
    assert index.stats()["images"] == 0


def test_add_accepts_raw_bytes_with_an_explicit_path(index, make_image):
    payload = make_image("red.png", RED).read_bytes()

    result = index.add(payload, path="uploads/red.png", spaces=["visual"])

    assert result.image.path.endswith("uploads/red.png")
    assert result.visual is True


def test_add_rejects_bytes_without_a_path(index, make_image):
    payload = make_image("red.png", RED).read_bytes()

    with pytest.raises(ValueError):
        index.add(payload, spaces=["visual"])


def test_add_paths_can_skip_broken_files(index, tmp_path):
    broken = tmp_path / "broken.png"
    broken.write_text("this is not a PNG")

    assert index.add_paths([broken], on_error="skip") == []
    with pytest.raises(OSError):  # PIL raises UnidentifiedImageError
        index.add_paths([broken], on_error="raise")


def test_stats_reports_the_encoders_in_use(index, make_image):
    index.add(make_image("ana.png", RED, faces=[ANA]), person="Ana Souza")

    stats = index.stats()

    assert stats["visual_vectors"] == 1
    assert stats["face_vectors"] == 1
    assert stats["persons"] == 1
    assert {item["space"] for item in stats["encoders"]} == {"visual", "face"}

"""Per-object indexing and search — the clothing/product path."""

from __future__ import annotations

import numpy as np
import pytest

from hinow_vision.errors import NoRegionDetected, TextQueryUnsupported

RED = (220, 40, 40)
BLUE = (40, 40, 220)
GREY = (128, 128, 128)

# Row-1 marker colours, from conftest.REGION_LABELS
JACKET = (255, 0, 0)
SHOE = (0, 255, 0)
BAG = (0, 0, 255)

# Row-2 appearance colours: what the garment actually looks like.
DENIM = (60, 90, 180)
DENIM_WORN = (62, 92, 182)
LEATHER = (90, 60, 40)


def test_regions_are_indexed_one_vector_each(index, make_image):
    photo = make_image("outfit.png", GREY, regions=[(JACKET, DENIM), (SHOE, LEATHER)])

    result = index.add(photo, spaces=["region"])

    assert result.regions == 2
    assert index.stats()["region_vectors"] == 2


def test_the_region_space_is_opt_in(index, make_image):
    """Adding without asking for regions must not run the detector."""
    photo = make_image("outfit.png", GREY, regions=[(JACKET, DENIM)])

    result = index.add(photo)

    assert result.regions == 0
    assert index.stats()["region_vectors"] == 0


def test_a_similar_garment_is_found(index, make_image):
    index.add(make_image("shop-a.png", RED, regions=[(JACKET, DENIM)]), spaces=["region"])
    index.add(make_image("shop-b.png", BLUE, regions=[(JACKET, LEATHER)]), spaces=["region"])
    worn = make_image("street.png", GREY, regions=[(JACKET, DENIM_WORN)])

    queries = index.search_regions(worn)

    assert len(queries) == 1
    assert queries[0].region.label == "jacket"
    assert queries[0].best.image.path.endswith("shop-a.png")
    assert queries[0].best.score > 0.99


def test_each_region_is_matched_separately(index, make_image):
    index.add(make_image("a.png", RED, regions=[(JACKET, DENIM)]), spaces=["region"])
    index.add(make_image("b.png", BLUE, regions=[(SHOE, LEATHER)]), spaces=["region"])
    outfit = make_image("outfit.png", GREY, regions=[(JACKET, DENIM), (SHOE, LEATHER)])

    queries = index.search_regions(outfit)

    assert [query.region.label for query in queries] == ["jacket", "shoe"]
    assert queries[0].best.image.path.endswith("a.png")
    assert queries[1].best.image.path.endswith("b.png")


def test_a_region_only_matches_its_own_kind_by_default(index, make_image):
    """A red jacket and a red shoe look identical here; the label separates them."""
    index.add(make_image("shoe.png", RED, regions=[(SHOE, DENIM)]), spaces=["region"])
    query = make_image("jacket.png", RED, regions=[(JACKET, DENIM)])

    # Same appearance vector on both sides ...
    assert index.search_regions(query)[0].matches == []
    # ... so only the label filter is keeping them apart.
    assert index.search_regions(query, labels=["shoe"])[0].best.score > 0.99


def test_labels_can_be_widened_explicitly(index, make_image):
    index.add(make_image("bag.png", RED, regions=[(BAG, DENIM)]), spaces=["region"])
    index.add(make_image("shoe.png", RED, regions=[(SHOE, DENIM)]), spaces=["region"])
    query = make_image("jacket.png", RED, regions=[(JACKET, DENIM)])

    matches = index.search_regions(query, labels=["bag", "shoe"])[0].matches

    assert {match.label for match in matches} == {"bag", "shoe"}


def test_searching_an_image_with_no_objects_raises(index, make_image):
    index.add(make_image("a.png", RED, regions=[(JACKET, DENIM)]), spaces=["region"])

    with pytest.raises(NoRegionDetected) as error:
        index.search_regions(make_image("empty.png", RED))

    assert "jacket" in str(error.value)  # the message names what it looked for


def test_matches_carry_the_label_and_box(index, make_image):
    index.add(make_image("a.png", RED, regions=[(JACKET, DENIM)]), spaces=["region"])
    query = make_image("q.png", GREY, regions=[(JACKET, DENIM_WORN)])

    match = index.search_regions(query)[0].best

    assert match.label == "jacket"
    assert match.bbox is not None and len(match.bbox) == 4
    assert match.space == "region"


def test_labels_lists_what_is_indexed(index, make_image):
    index.add(make_image("a.png", RED, regions=[(JACKET, DENIM)]), spaces=["region"])
    index.add(
        make_image("b.png", BLUE, regions=[(JACKET, LEATHER), (SHOE, LEATHER)]), spaces=["region"]
    )

    assert index.labels() == [("jacket", 2), ("shoe", 1)]


def test_the_query_image_is_excluded_from_its_own_results(index, make_image):
    photo = make_image("a.png", RED, regions=[(JACKET, DENIM)])
    index.add(photo, spaces=["region"])

    assert index.search_regions(photo)[0].matches == []
    assert index.search_regions(photo, exclude_self=False)[0].best.score > 0.99


# --------------------------------------------------------------- text search


def test_text_finds_the_image_it_describes(index, make_image):
    index.add(make_image("red.png", RED), spaces=["visual"])
    index.add(make_image("blue.png", BLUE), spaces=["visual"])

    matches = index.search_text("a red thing", top_k=2)

    assert matches[0].image.path.endswith("red.png")
    assert matches[0].score > matches[1].score


def test_text_can_search_the_region_space(index, make_image):
    """Matching a phrase against cropped garments, not whole photos."""
    index.add(make_image("a.png", RED, regions=[(JACKET, (40, 40, 220))]), spaces=["region"])
    index.add(make_image("b.png", RED, regions=[(SHOE, (220, 40, 40))]), spaces=["region"])

    matches = index.search_text("blue", space="region", top_k=1)

    assert matches[0].label == "jacket"


def test_text_search_can_be_restricted_by_label(index, make_image):
    index.add(make_image("a.png", RED, regions=[(JACKET, (40, 40, 220))]), spaces=["region"])
    index.add(make_image("b.png", RED, regions=[(SHOE, (40, 40, 220))]), spaces=["region"])

    matches = index.search_text("blue", space="region", labels=["shoe"], top_k=5)

    assert [match.label for match in matches] == ["shoe"]


def test_text_search_needs_an_encoder_that_understands_text(index, make_image):
    index.add(make_image("ana.png", RED, faces=[(10, 200, 10)]))

    # The face encoder embeds faces, not phrases.
    with pytest.raises(TextQueryUnsupported):
        index.search_text("a person", space="face")


def test_text_queries_are_unit_length(visual_encoder):
    vector = visual_encoder.encode_text("a red jacket")

    assert np.linalg.norm(vector) == pytest.approx(1.0)
    assert vector.dtype == np.float32

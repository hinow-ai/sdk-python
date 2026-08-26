from __future__ import annotations

import json

import pytest

from imgsim.cli import main

RED = (220, 40, 40)
BLUE = (40, 40, 220)
ANA = (10, 200, 10)

pytestmark = pytest.mark.usefixtures("fake_defaults")


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "cli.db")


def run(capsys, *argv):
    capsys.readouterr()  # drop output from any earlier call in the test
    code = main(list(argv))
    return code, capsys.readouterr()


def test_add_then_search(db, make_image, capsys):
    red = make_image("red.png", RED)
    blue = make_image("blue.png", BLUE)
    assert main(["--db", db, "add", str(red), str(blue), "--spaces", "visual"]) == 0

    query = make_image("nearly-red.png", (215, 45, 45))
    code, output = run(capsys, "--db", db, "--json", "search", str(query), "-k", "1")

    assert code == 0
    assert json.loads(output.out)[0]["path"] == str(red)


def test_add_dir_and_stats(db, make_image, tmp_path, capsys):
    make_image("album/a.png", RED)
    make_image("album/b.png", BLUE)

    assert main(["--db", db, "add-dir", str(tmp_path / "album"), "--spaces", "visual"]) == 0
    code, output = run(capsys, "--db", db, "--json", "stats")

    assert code == 0
    assert json.loads(output.out)["images"] == 2


def test_identify_and_persons(db, make_image, capsys):
    ana = make_image("ana.png", RED, faces=[ANA])
    assert main(["--db", db, "add", str(ana), "--person", "Ana Souza"]) == 0

    query = make_image("ana-elsewhere.png", BLUE, faces=[ANA])
    code, output = run(capsys, "--db", db, "--json", "identify", str(query))
    assert code == 0
    assert json.loads(output.out)[0]["person"] == "Ana Souza"

    code, output = run(capsys, "--db", db, "--json", "persons")
    assert code == 0
    assert json.loads(output.out) == [{"person": "Ana Souza", "faces": 1}]


def test_faces_command_lists_each_face(db, make_image, capsys):
    ana = make_image("ana.png", RED, faces=[ANA])
    main(["--db", db, "add", str(ana), "--person", "Ana Souza"])

    query = make_image("group.png", BLUE, faces=[ANA, (200, 10, 200)])
    code, output = run(capsys, "--db", db, "--json", "faces", str(query))

    payload = json.loads(output.out)
    assert code == 0
    assert len(payload) == 2
    assert payload[0]["matches"][0]["person"] == "Ana Souza"


def test_label_command(db, make_image, capsys):
    ana = make_image("ana.png", RED, faces=[ANA])
    main(["--db", db, "add", str(ana)])

    code, output = run(capsys, "--db", db, "--json", "label", str(ana), "Ana Souza")

    assert code == 0
    assert json.loads(output.out) == {"person": "Ana Souza", "faces": 1}


def test_meta_is_stored_and_returned(db, make_image, capsys):
    red = make_image("red.png", RED)
    main(["--db", db, "add", str(red), "--spaces", "visual", "--meta", "sku=A-100"])

    query = make_image("nearly-red.png", (215, 45, 45))
    main(["--db", db, "search", str(query)])  # smoke: table output path

    from imgsim import ImageIndex

    with ImageIndex(db) as index:
        assert index.images()[0].meta == {"sku": "A-100"}


def test_remove_reports_a_miss(db, make_image, capsys):
    code, _ = run(capsys, "--db", db, "remove", str(make_image("ghost.png", RED)))
    assert code == 1


def test_identify_without_a_face_is_an_error(db, make_image, capsys):
    main(["--db", db, "add", str(make_image("ana.png", RED, faces=[ANA])), "--person", "Ana"])

    code, output = run(capsys, "--db", db, "identify", str(make_image("landscape.png", BLUE)))

    assert code == 2
    assert "no face" in output.err


def test_unknown_space_is_rejected(db, make_image):
    with pytest.raises(SystemExit):
        main(["--db", db, "add", str(make_image("red.png", RED)), "--spaces", "sound"])

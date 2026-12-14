from PIL import Image

import document_sorter
from rename_workflow import run_rotation_only


def _make_image(path, color):
    image = Image.new("RGB", (3, 2), "white")
    image.putpixel((0, 0), color)
    image.save(path, format="PNG")


def test_photo_first_is_not_rotated_and_document_types_are_rotated(tmp_path, monkeypatch):
    # Deliberately put the photo first. The classifier, not upload position,
    # determines which files rotate.
    kinds = {
        "person_photo.png": "photo",
        "passport_front.png": "passport_front",
        "entry_stamp.png": "entry_seal",
        "passport_back.png": "passport_back",
        "visa.png": "visa",
        "unknown.png": None,
    }
    sources = []
    for index, name in enumerate(kinds):
        source = tmp_path / name
        _make_image(source, (index * 20, 0, 0))
        sources.append(source)

    monkeypatch.setattr(document_sorter, "_tesseract_executable", lambda: "fake-tesseract")
    monkeypatch.setattr(
        document_sorter,
        "_analyse",
        lambda path, executable: (None, None, kinds[path.name], ""),
    )

    output = tmp_path / "output"
    result = run_rotation_only(sources, output)

    assert result["total"] == len(sources)
    assert result["saved"] == [p.name for p in sources]
    for name in ("passport_front.png", "entry_stamp.png", "passport_back.png"):
        with Image.open(output / name) as image:
            assert image.size == (2, 3)
    for name in ("person_photo.png", "visa.png", "unknown.png"):
        assert (output / name).read_bytes() == (tmp_path / name).read_bytes()


def test_all_images_are_classified_independently_of_selection_order(tmp_path, monkeypatch):
    kinds = {
        "visa.png": "visa",
        "photo.png": "photo",
        "back.png": "passport_back",
        "front.png": "passport_front",
    }
    sources = []
    for name in kinds:
        source = tmp_path / name
        _make_image(source, (255, 0, 0))
        sources.append(source)

    monkeypatch.setattr(document_sorter, "_tesseract_executable", lambda: "fake-tesseract")
    monkeypatch.setattr(
        document_sorter,
        "_analyse",
        lambda path, executable: (None, None, kinds[path.name], ""),
    )

    output = tmp_path / "output"
    run_rotation_only(sources, output)
    assert Image.open(output / "back.png").size == (2, 3)
    assert Image.open(output / "front.png").size == (2, 3)
    assert (output / "visa.png").read_bytes() == (tmp_path / "visa.png").read_bytes()
    assert (output / "photo.png").read_bytes() == (tmp_path / "photo.png").read_bytes()


def test_existing_output_is_not_overwritten(tmp_path, monkeypatch):
    source = tmp_path / "one.png"
    _make_image(source, (0, 255, 0))
    output = tmp_path / "output"
    output.mkdir()
    existing = output / source.name
    existing.write_bytes(b"keep this")

    monkeypatch.setattr(document_sorter, "_tesseract_executable", lambda: "fake-tesseract")
    monkeypatch.setattr(document_sorter, "_analyse", lambda path, executable: (None, None, "photo", ""))

    result = run_rotation_only([source], output)
    assert result["saved"] == []
    assert result["errors"]
    assert existing.read_bytes() == b"keep this"

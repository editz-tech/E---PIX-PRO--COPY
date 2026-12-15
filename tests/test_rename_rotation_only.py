from PIL import Image

import document_sorter
from rename_workflow import run_rotation_only


def _make_image(path):
    image = Image.new("RGB", (3, 2), "white")
    image.putpixel((0, 0), (0, 0, 0))
    image.save(path, format="PNG")


def _mock_analysis(monkeypatch, cases):
    monkeypatch.setattr(document_sorter, "_tesseract_executable", lambda: "fake-tesseract")
    def analyse(path, executable):
        angle, kind = cases[path.name]
        with Image.open(path) as source:
            oriented = source.copy().rotate(angle, expand=True) if angle else source.copy()
        return oriented, None, kind, "", angle
    monkeypatch.setattr(document_sorter, "_analyse_with_orientation", analyse)


def test_only_misoriented_passport_pages_are_corrected(tmp_path, monkeypatch):
    cases = {
        "sideways_front.png": (90, "passport_front"),
        "upside_down_back.png": (180, "passport_back"),
        "sideways_stamp.png": (270, "entry_seal"),
        "inside_passport_visa_page.png": (90, "passport_page"),
        "already_upright.png": (0, "passport_front"),
        "standalone_visa.png": (90, "visa"),
        "person_photo.png": (90, "photo"),
        "unknown.png": (90, None),
    }
    sources = []
    for name in cases:
        source = tmp_path / name
        _make_image(source)
        sources.append(source)

    _mock_analysis(monkeypatch, cases)
    output = tmp_path / "output"
    result = run_rotation_only(sources, output)

    assert result["total"] == len(sources)
    assert result["saved"] == [p.name for p in sources]
    for name in ("sideways_front.png", "sideways_stamp.png",
                 "inside_passport_visa_page.png"):
        with Image.open(output / name) as image:
            assert image.size == (2, 3)
    # A 180-degree correction changes pixels but not the canvas dimensions.
    assert (output / "upside_down_back.png").read_bytes() != (
        tmp_path / "upside_down_back.png"
    ).read_bytes()
    for name in ("already_upright.png", "standalone_visa.png",
                 "person_photo.png", "unknown.png"):
        assert (output / name).read_bytes() == (tmp_path / name).read_bytes()


def test_passport_booklet_visa_page_is_distinguished_from_standalone_visa():
    assert document_sorter._label_document(
        "VISA PAGE 3 OBSERVATIONS ENDORSEMENTS"
    ) == "passport_page"
    assert document_sorter._label_document(
        "E-VISA ENTRY PERMIT PASSPORT NO 123456"
    ) == "visa"


def test_existing_output_is_not_overwritten(tmp_path, monkeypatch):
    source = tmp_path / "one.png"
    _make_image(source)
    output = tmp_path / "output"
    output.mkdir()
    existing = output / source.name
    existing.write_bytes(b"keep this")

    _mock_analysis(monkeypatch, {"one.png": (0, "photo")})
    result = run_rotation_only([source], output)
    assert result["saved"] == []
    assert result["errors"]
    assert existing.read_bytes() == b"keep this"

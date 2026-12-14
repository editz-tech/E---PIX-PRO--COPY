from pathlib import Path

from PIL import Image

from rename_workflow import run_rotation_only


def _make_image(path, color):
    image = Image.new("RGB", (3, 2), "white")
    image.putpixel((0, 0), color)
    image.save(path, format="PNG")


def test_first_three_images_rotate_left_and_remaining_images_copy_unchanged(tmp_path):
    sources = []
    for index in range(4):
        source = tmp_path / f"input_{index + 1}.png"
        _make_image(source, (255, 0, 0))
        sources.append(source)

    output = tmp_path / "output"
    result = run_rotation_only(sources, output)

    assert result["total"] == 4
    assert result["saved"] == [p.name for p in sources]
    for source in sources[:3]:
        with Image.open(output / source.name) as image:
            assert image.size == (2, 3)
            assert image.getpixel((0, 2)) == (255, 0, 0)

    # Fourth and later images are byte-for-byte copies, not re-encoded.
    assert (output / sources[3].name).read_bytes() == sources[3].read_bytes()


def test_rotation_only_does_not_read_spreadsheet_values(tmp_path):
    source = tmp_path / "one.png"
    _make_image(source, (0, 255, 0))
    result = run_rotation_only([source], tmp_path / "output")
    assert result["saved"] == ["one.png"]
    assert result["errors"] == []


def test_existing_output_is_not_overwritten(tmp_path):
    source = tmp_path / "one.png"
    _make_image(source, (0, 255, 0))
    output = tmp_path / "output"
    output.mkdir()
    existing = output / source.name
    existing.write_bytes(b"keep this")

    result = run_rotation_only([source], output)
    assert result["saved"] == []
    assert result["errors"]
    assert existing.read_bytes() == b"keep this"

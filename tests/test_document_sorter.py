import tempfile
from pathlib import Path
from PIL import Image

from document_sorter import _label_document, _mrz_passport_number, _passport_number_from_text


def test_extract_td3_passport_number():
    mrz = "P<INDAMRITPAL<SINGH<<<<<<<<<<<<<<<<<<<<<<\nR6591358<0IND9607158M2712066<<<<<<<<<<<<<<04"
    assert _mrz_passport_number(mrz) == "R6591358"


def test_extract_labelled_passport_number():
    assert _passport_number_from_text("PASSPORT NO: R6591358") == "R6591358"


def test_extract_passport_number_with_period():
    assert _passport_number_from_text("Passport No. R6591358") == "R6591358"


def test_spreadsheet_corrects_common_ocr_confusions():
    text = "UNITED ARAB EMIRATES VISA PASSPORT N0 R659I358"
    assert _passport_number_from_text(text, ["R6591358"]) == "R6591358"


def test_no_guess_without_document_context():
    assert _passport_number_from_text("INVOICE R659I358", ["R6591358"]) is None


def test_front_page_classification_from_mrz():
    image = Image.new("RGB", (200, 300), "white")
    text = "P<INDASINGH<<<<<<<<<<<<<<<<<<<<<<<<<<<<\nR6591358<0IND9607158M2712066<<<<<<<<<<<<<<04"
    assert _label_document(text, image) == "passport_front"


def test_back_page_classification():
    image = Image.new("RGB", (200, 300), "white")
    text = "NAME OF FATHER ADDRESS FILE NO PIN: 143401 PUNJAB"
    assert _label_document(text, image) == "passport_back"


def test_stamp_page_classification():
    image = Image.new("RGB", (200, 300), "white")
    assert _label_document("10 DEC 2026 ENTRY IMMIGRATION", image) == "entry_seal"


def test_visa_classification():
    image = Image.new("RGB", (200, 300), "white")
    assert _label_document("UAE E-VISA ENTRY PERMIT NO PASSPORT NO R6591358", image) == "visa"


def test_passport_front_stamp_and_back_rotate_clockwise_exactly_once():
    from rename_workflow import _required_output_rotation

    for kind in ("passport_front", "entry_seal", "passport_back"):
        image = Image.new("RGB", (3, 2), "white")
        image.putpixel((0, 0), (255, 0, 0))
        result = _required_output_rotation(image, kind)

        # A single 90-degree clockwise turn swaps width/height
        # and moves the original top-left pixel to the top-right.
        assert result.size == (2, 3), kind
        assert result.getpixel((1, 0)) == (255, 0, 0), kind


def test_visa_is_not_rotated():
    from rename_workflow import _required_output_rotation

    image = Image.new("RGB", (3, 2), "white")
    image.putpixel((0, 0), (255, 0, 0))
    result = _required_output_rotation(image, "visa")
    assert result.size == (3, 2)
    assert result.getpixel((0, 0)) == (255, 0, 0)


def test_review_stamp_copy_also_rotates_clockwise():
    from rename_workflow import _review_output_image
    image = Image.new("RGB", (3, 2), "white")
    image.putpixel((0, 0), (255, 0, 0))
    # The OCR candidate may be unrotated; review export must still obey the
    # fixed user rule for a recognized stamp page.
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "stamp.png"
        image.save(source)
        result = _review_output_image(source, "entry_seal", image)
    assert result.size == (2, 3)
    assert result.getpixel((1, 0)) == (255, 0, 0)

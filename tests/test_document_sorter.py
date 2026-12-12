from document_sorter import _mrz_passport_number, _label_document
from PIL import Image


def test_extract_td3_passport_number():
    mrz = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
    assert _mrz_passport_number(mrz) == "L898902C3"


def test_unknown_document_is_not_guessed():
    image = Image.new("RGB", (120, 160), "white")
    assert _label_document("random unreadable text", image) is None


def test_visa_classification():
    image = Image.new("RGB", (120, 160), "white")
    assert _label_document("UNITED ARAB EMIRATES VISA ENTRY PERMIT", image) == "visa"

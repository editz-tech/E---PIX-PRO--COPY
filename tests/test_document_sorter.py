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



def test_extract_labelled_passport_number():
    from document_sorter import _passport_number_from_text
    assert _passport_number_from_text("PASSPORT NO: S2185989") == "S2185989"


def test_extract_passport_number_on_following_line():
    from document_sorter import _passport_number_from_text
    assert _passport_number_from_text("Passport Number\nV0456247") == "V0456247"


def test_unlabelled_random_number_is_not_a_passport_match():
    from document_sorter import _passport_number_from_text
    assert _passport_number_from_text("INVOICE TOTAL 12345678") is None



def test_extract_passport_number_with_hash_label():
    from document_sorter import _passport_number_from_text
    assert _passport_number_from_text("PASSPORT # AJ231308") == "AJ231308"


def test_extract_passport_number_with_document_no_label():
    from document_sorter import _passport_number_from_text
    assert _passport_number_from_text("DOCUMENT NO: AJ231308") == "AJ231308"



def test_extract_sample_passport_number_from_mrz():
    from document_sorter import _passport_number_from_text
    mrz = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\nAJ231308<7UTO7408122F1204159<<<<<<<<<<<<<<04"
    assert _passport_number_from_text(mrz) == "AJ231308"


def test_extract_labelled_passport_number_with_trailing_period():
    from document_sorter import _passport_number_from_text
    assert _passport_number_from_text("PASSPORT NO. AJ231308") == "AJ231308"

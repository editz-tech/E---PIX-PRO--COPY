"""Offline passport OCR helpers for E-PIX PRO RENAME.

The spreadsheet supplies the authoritative passport numbers. OCR tries several
orientations and image enhancements; uncertain matches are never guessed.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from PIL import Image, ImageOps, ImageFilter

PASSPORT_RE = re.compile(r"^[A-Z0-9]{6,12}$")


def _tesseract_executable():
    import sys
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    candidates = (
        base / "tesseract" / "tesseract.exe",
        base / "vendor" / "tesseract" / "tesseract.exe",
        Path(shutil.which("tesseract") or "tesseract"),
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError("Offline OCR engine is missing. Rebuild E-PIX PRO with bundled Tesseract.")


def _ocr(image, executable):
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = executable
    gray = ImageOps.autocontrast(ImageOps.grayscale(image.convert("RGB")))
    if gray.width < 1800:
        scale = min(2.5, 1800 / max(1, gray.width))
        gray = gray.resize((int(gray.width * scale), int(gray.height * scale)), Image.Resampling.LANCZOS)
    sharp = gray.filter(ImageFilter.UnsharpMask(radius=1.4, percent=170, threshold=3))
    threshold = sharp.point(lambda px: 255 if px > 155 else 0)
    # Indian passport number appears in the highlighted field and the MRZ.
    # Visa number is normally near a "Passport No." label.
    bottom = sharp.crop((0, int(sharp.height * 0.48), sharp.width, sharp.height))
    attempts = (
        (sharp, "--oem 1 --psm 6"),
        (sharp, "--oem 1 --psm 11"),
        (threshold, "--oem 1 --psm 6"),
        (bottom, "--oem 1 --psm 6"),
        (bottom, "--oem 1 --psm 11"),
    )
    results = []
    seen = set()
    for candidate, config in attempts:
        value = pytesseract.image_to_string(candidate, lang="eng", config=config)
        value = value.strip()
        if value and value not in seen:
            results.append(value)
            seen.add(value)
    return "\n".join(results)


def _mrz_passport_number(text):
    for line in text.upper().splitlines():
        line = re.sub(r"[^A-Z0-9<]", "", line)
        if len(line) >= 28 and re.match(r"^[A-Z0-9<]{9}[0-9<][A-Z]{3}", line):
            value = line[:9].replace("<", "")
            if 6 <= len(value) <= 9 and value.isalnum():
                return value
    return None


def _normal(value):
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def _passport_number_from_text(text, expected_numbers=()):
    """Extract labelled/MRZ number, then narrowly match OCR variants to sheet values."""
    upper = text.upper()
    mrz = _mrz_passport_number(upper)
    if mrz:
        return mrz

    patterns = (
        r"(?:PAS+PORT\s*(?:N[O0]|NUMBER)\.?\s*|PAS+PORT\s*#\s*|DOCUMENT\s*(?:N[O0]|NUMBER)\.?\s*)(?:[:#-]\s*)?([A-Z0-9]{6,12})",
        r"N[O0]\s*OF\s*PAS+PORT\s*[:#-]?\s*([A-Z0-9]{6,12})",
    )
    for pattern in patterns:
        match = re.search(pattern, upper)
        if match:
            candidate = _normal(match.group(1))
            if 6 <= len(candidate) <= 12:
                return candidate

    lines = upper.splitlines()
    for i, line in enumerate(lines):
        if re.search(r"PAS+PORT|DOCUMENT\s*(?:NO|NUMBER|#)", line):
            nearby = " ".join(lines[i:i + 3])
            candidates = re.findall(r"\b[A-Z0-9]{6,12}\b", nearby)
            for candidate in candidates:
                candidate = _normal(candidate)
                if 6 <= len(candidate) <= 12:
                    return candidate

    # The sheet is a whitelist, not a source for guessing. Only compare OCR
    # tokens when passport/visa context is actually present on the page.
    if expected_numbers and re.search(r"PAS+PORT|DOCUMENT|VISA|ENTRY PERMIT|<", upper):
        import difflib
        tokens = re.findall(r"[A-Z0-9]{6,12}", upper)
        expected = [_normal(v) for v in expected_numbers]
        for wanted in expected:
            if not wanted:
                continue
            for token in tokens:
                if abs(len(token) - len(wanted)) > 1:
                    continue
                # OCR confusions: O/0, I/1, L/1, S/5, B/8, Z/2.
                translate = str.maketrans({"O": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2"})
                a, b = token.translate(translate), wanted.translate(translate)
                if a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.86:
                    return wanted
    return None


def _label_document(text, image=None):
    upper = re.sub(r"\s+", " ", text.upper())
    lines = text.upper().splitlines()
    has_mrz = any(len(re.sub(r"[^A-Z0-9<]", "", line)) >= 28 and "<" in line for line in lines)

    # Explicit standalone e-visas and entry permits must never be mistaken
    # for passport booklet stamp pages.
    if any(term in upper for term in (
        "E-VISA", "E VISA", "ELECTRONIC VISA", "ENTRY PERMIT",
        "RESIDENCE PERMIT", "EMPLOYMENT VISA", "ENTRY VISA",
    )):
        return "visa"

    # Stamp pages are commonly mostly blank except for an ENTRY impression.
    # Test this before visa because the page footer can also say VISA.
    stamp_terms = ("ENTRY", "ARRIVAL", "DEPARTURE", "IMMIGRATION", "ADMITTED")
    if any(term in upper for term in stamp_terms) and any(
        term in upper for term in ("DATE", "PORT", "OFFICER", "IMMIGRATION", "ENTRY")
    ):
        if not any(term in upper for term in ("ENTRY PERMIT NO", "EMPLOYMENT", "RESIDENCE PERMIT")):
            return "entry_seal"

    if has_mrz or ("PASSPORT" in upper and any(x in upper for x in ("DATE OF ISSUE", "DATE OF EXPIRY", "NATIONALITY"))):
        return "passport_front"

    # Indian passport back page: address/parent details and file number/barcode.
    back_signals = sum(term in upper for term in (
        "ADDRESS", "NAME OF FATHER", "NAME OF MOTHER", "FILE NO", "OLD PASSPORT",
        "SPOUSE", "PIN:", "PIN CODE", "TARN", "PUNJAB",
    ))
    if back_signals >= 2 or ("FILE NO" in upper and "ADDRESS" in upper):
        return "passport_back"

    # Passport booklet visa pages have page headings unlike separate e-visas.
    booklet_page_terms = ("VISAS", "OBSERVATIONS", "ENDORSEMENTS", "IMMIGRATION")
    if "VISA" in upper and any(term in upper for term in booklet_page_terms):
        return "passport_page"

    # Standalone visa / entry-permit documents are deliberately not rotated.
    if "VISA" in upper:
        return "visa"

    return None


def _analyse_with_orientation(path, executable, expected_passports=()):
    """Return the OCR-best readable orientation and correction angle."""
    with Image.open(path) as opened:
        original = ImageOps.exif_transpose(opened).convert("RGB")
    best = None
    for angle in (0, 90, 180, 270):
        candidate = original.rotate(angle, expand=True) if angle else original.copy()
        text = _ocr(candidate, executable)
        passport = _passport_number_from_text(text, expected_passports)
        kind = _label_document(text, candidate)
        score = min(len(text), 2500)
        if passport:
            score += 2500
        if kind:
            score += 1000
        if _mrz_passport_number(text):
            score += 1500
        score -= {0: 0, 90: 1, 270: 1, 180: 2}[angle]
        if best is None or score > best[0]:
            best = (score, candidate.copy(), passport, kind, text, angle)
    _, oriented, passport, kind, text, angle = best
    if passport and not PASSPORT_RE.fullmatch(passport):
        passport = None
    return oriented, passport, kind, text, angle


def _analyse(path, executable, expected_passports=()):
    """Backward-compatible four-value OCR analysis result."""
    oriented, passport, kind, text, _angle = _analyse_with_orientation(
        path, executable, expected_passports
    )
    return oriented, passport, kind, text

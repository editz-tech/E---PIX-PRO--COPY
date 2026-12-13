"""Offline passport-document sorting for E-PIX PRO.

The sorter never edits source files. It OCRs copies in memory, rotates images
for readable OCR, groups only by confidently extracted passport number, and
sends uncertain pages to a review folder.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DOC_ORDER = ("passport_front", "passport_back", "visa", "photo", "entry_seal")
DOC_LABELS = {
    "passport_front": "Passport_Front",
    "passport_back": "Passport_Back",
    "visa": "Visa",
    "photo": "Photo",
    "entry_seal": "Entry_Seal",
}
REQUIRED = ("passport_front", "passport_back", "visa", "photo")
PASSPORT_RE = re.compile(r"^[A-Z0-9<]{7,10}$")


def _tesseract_executable():
    import sys
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    candidates = [
        base / "tesseract" / "tesseract.exe",
        base / "vendor" / "tesseract" / "tesseract.exe",
        Path(shutil.which("tesseract") or ""),
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    ]
    for candidate in candidates:
        if str(candidate) and candidate.is_file():
            return str(candidate)
    raise RuntimeError("Offline OCR engine is missing. Rebuild E-PIX PRO with bundled Tesseract.")


def _ocr(image, executable):
    """Run several offline OCR layouts on enhanced full-page and MRZ-region images."""
    import pytesseract
    from PIL import ImageEnhance, ImageFilter

    pytesseract.pytesseract.tesseract_cmd = executable
    rgb = image.convert("RGB")
    gray = ImageOps.grayscale(rgb)
    gray = ImageOps.autocontrast(gray)
    if gray.width < 1600:
        scale = min(2.0, 1600 / max(1, gray.width))
        gray = gray.resize((int(gray.width * scale), int(gray.height * scale)), Image.Resampling.LANCZOS)
    sharp = gray.filter(ImageFilter.UnsharpMask(radius=1.5, percent=170, threshold=3))
    threshold = sharp.point(lambda px: 255 if px > 155 else 0)
    # Passport MRZ is usually near the bottom. OCR this region independently
    # so small MRZ characters are not lost in the full-page layout.
    mrz_top = int(sharp.height * 0.58)
    mrz = sharp.crop((0, mrz_top, sharp.width, sharp.height))
    if mrz.width < 1800:
        scale = min(2.0, 1800 / max(1, mrz.width))
        mrz = mrz.resize((int(mrz.width * scale), int(mrz.height * scale)), Image.Resampling.LANCZOS)
    outputs = []
    attempts = (
        (sharp, "--oem 1 --psm 6"),
        (sharp, "--oem 1 --psm 11"),
        (threshold, "--oem 1 --psm 6"),
        (mrz, "--oem 1 --psm 6"),
        (mrz, "--oem 1 --psm 7"),
    )
    seen = set()
    for candidate, config in attempts:
        value = pytesseract.image_to_string(candidate, lang="eng", config=config)
        normalized = value.strip()
        if normalized and normalized not in seen:
            outputs.append(normalized)
            seen.add(normalized)
    return "\\n".join(outputs)


def _mrz_passport_number(text):
    # TD3 passport MRZ: document number occupies positions 1..9 on line 2.
    for line in text.upper().splitlines():
        line = re.sub(r"[^A-Z0-9<]", "", line)
        if len(line) >= 28 and line.startswith(("P<", "P")):
            continue
        if len(line) >= 28 and re.match(r"^[A-Z0-9<]{9}[0-9<][A-Z]{3}", line):
            number = line[:9].replace("<", "")
            if len(number) >= 6 and number.isalnum():
                return number
    # Some OCR output merges both MRZ rows; scan long tokens.
    compact = re.sub(r"[^A-Z0-9<\n]", "", text.upper())
    for line in compact.splitlines():
        if len(line) >= 28 and re.match(r"^[A-Z0-9<]{9}[0-9<][A-Z]{3}", line):
            number = line[:9].replace("<", "")
            if len(number) >= 6 and number.isalnum():
                return number
    return None


def _passport_number_from_text(text, expected_numbers=()):
    """Read a labelled passport field/MRZ, or resolve a near-read OCR value
    against the spreadsheet's explicit passport number list.
    Spreadsheet-assisted correction is allowed only when the page contains
    passport/document/visa evidence; it never assigns by upload position.
    """
    mrz = _mrz_passport_number(text)
    if mrz:
        return mrz
    normalized = text.upper()
    patterns = (
        r"(?:PAS+PORT\\s*(?:N[O0]|NUMBER)\\.?|PAS+PORT\\s*#|DOCUMENT\\s*(?:N[O0]|NUMBER)\\.?)\\s*[:#-]?\\s*([A-Z0-9]{6,12})",
        r"N[O0]\\s*OF\\s*PAS+PORT\\s*[:#-]?\\s*([A-Z0-9]{6,12})",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            value = re.sub(r"[^A-Z0-9]", "", match.group(1))
            if len(value) >= 6:
                return value
    lines = normalized.splitlines()
    for index, line in enumerate(lines):
        if re.search(r"(?:PAS+PORT|DOCUMENT)\\s*(?:N[O0]|NUMBER|#)", line):
            for candidate_line in lines[index + 1:index + 3]:
                candidate = re.sub(r"[^A-Z0-9]", "", candidate_line)
                if 6 <= len(candidate) <= 12 and candidate.isalnum():
                    return candidate

    # OCR often confuses 0/O, 1/I and similar glyphs. Compare candidate
    # tokens with the user's spreadsheet values, but only on a page whose OCR
    # also contains passport/document/visa wording or MRZ-like separators.
    if expected_numbers and re.search(r"PAS+PORT|DOCUMENT|VISA|ENTRY PERMIT|<", normalized):
        import difflib
        tokens = re.findall(r"[A-Z0-9]{6,12}", normalized)
        expected = [re.sub(r"[^A-Z0-9]", "", str(value).upper()) for value in expected_numbers]
        for wanted in expected:
            if not wanted:
                continue
            for token in tokens:
                if abs(len(token) - len(wanted)) <= 1 and difflib.SequenceMatcher(None, token, wanted).ratio() >= 0.875:
                    return wanted
    return None


def _label_document(text, image):
    upper = re.sub(r"\s+", " ", text.upper())
    has_mrz = any(len(re.sub(r"[^A-Z0-9<]", "", line)) >= 28 and "<" in line
                  for line in text.upper().splitlines())
    if has_mrz or ("PASSPORT" in upper and ("DATE OF ISSUE" in upper or "DATE OF EXPIRY" in upper)):
        # MRZ is a strong front-page signal. Back pages are only labelled when
        # their wording is explicit; otherwise require manual review.
        if has_mrz or "REPUBLIC" in upper or "NATIONALITY" in upper or "SURNAME" in upper:
            return "passport_front"
    if "PASSPORT" in upper and any(k in upper for k in ("SIGNATURE", "OBSERVATIONS", "ENDORSEMENTS", "BEARER")):
        return "passport_back"
    if any(k in upper for k in ("VISA", "ENTRY PERMIT", "RESIDENCE PERMIT", "PERMIT NO")):
        return "visa"
    if any(k in upper for k in ("ENTRY", "ARRIVAL", "DEPARTURE", "IMMIGRATION", "ADMITTED")) and any(
        k in upper for k in ("DATE", "PORT", "OFFICER", "IMMIGRATION")
    ):
        return "entry_seal"
    # Photo detection is deliberately conservative: a face alone is not enough
    # to group a person. Passport number is taken from the other pages.
    try:
        import cv2
        import numpy as np
        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45))
        if len(faces) == 1 and len(upper.strip()) < 80:
            return "photo"
    except Exception:
        pass
    return None


def _analyse(path, executable, expected_passports=()):
    with Image.open(path) as opened:
        original = ImageOps.exif_transpose(opened).convert("RGB")
    best = None
    # Try all quarter-turns. Each angle receives enhanced full-page and MRZ OCR.
    for angle in (0, 90, 180, 270):
        candidate = original.rotate(angle, expand=True) if angle else original
        text = _ocr(candidate, executable)
        passport_candidate = _passport_number_from_text(text, expected_passports)
        kind_candidate = _label_document(text, candidate)
        score = len(text.strip())
        if passport_candidate:
            score += 1200
        if kind_candidate:
            score += 500
        if _mrz_passport_number(text):
            score += 700
        if best is None or score > best[0]:
            best = (score, candidate.copy(), text, passport_candidate, kind_candidate)
    _, oriented, text, passport, kind = best
    if passport and not PASSPORT_RE.fullmatch(passport):
        passport = None
    return oriented, passport, kind, text


def sort_documents(files, output_dir, progress=None):
    """Sort selected image files; returns summary dict. Original files are untouched."""
    executable = _tesseract_executable()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    review = output / "REVIEW_REQUIRED"
    groups = defaultdict(dict)
    uncertain = []
    errors = []
    sources = [Path(p) for p in files if Path(p).suffix.lower() in IMAGE_EXTENSIONS]
    total = len(sources)

    for index, source in enumerate(sources, 1):
        try:
            oriented, passport, kind, text = _analyse(source, executable)
            if kind == "photo" and not passport:
                unassigned_photos.append((source, oriented, passport, kind))
            elif not passport or not kind:
                uncertain.append((source, oriented, passport, kind, "Passport number or document type could not be identified confidently"))
            elif kind in groups[passport]:
                uncertain.append((source, oriented, passport, kind, "Duplicate document type for this passport number"))
            else:
                groups[passport][kind] = (source, oriented)
        except Exception as exc:
            errors.append((source, str(exc)))
        if progress:
            progress(index, total, source.name)

    # A standalone face photo has no passport number to OCR. Associate it
    # automatically only in the unambiguous single-person batch case.
    if len(groups) == 1 and len(unassigned_photos) == 1:
        only_passport = next(iter(groups))
        if "photo" not in groups[only_passport]:
            source, image, passport, kind = unassigned_photos.pop()
            groups[only_passport]["photo"] = (source, image)
    for source, image, passport, kind in unassigned_photos:
        uncertain.append((source, image, passport, kind, "Photo cannot be safely matched to a person in a multi-person batch; manual review required"))

    saved = 0
    missing = []
    used_names = set()
    for passport, docs in sorted(groups.items()):
        for order, kind in enumerate(DOC_ORDER, 1):
            if kind not in docs:
                if kind in REQUIRED:
                    missing.append(f"{passport}: missing {DOC_LABELS[kind].replace('_', ' ')}")
                continue
            source, image = docs[kind]
            name = f"{passport}_{order:02d}_{DOC_LABELS[kind]}.jpg"
            if name.casefold() in used_names or (output / name).exists():
                errors.append((source, f"Output already exists: {name}; no file overwritten"))
                continue
            image.save(output / name, "JPEG", quality=95, optimize=True)
            used_names.add(name.casefold())
            saved += 1

    if uncertain or errors:
        review.mkdir(parents=True, exist_ok=True)
    for index, (source, image, passport, kind, reason) in enumerate(uncertain, 1):
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", source.stem)[:60]
        destination = review / f"REVIEW_{index:03d}_{safe}.jpg"
        image.save(destination, "JPEG", quality=92)
    if uncertain:
        report = ["MANUAL REVIEW REQUIRED", ""]
        report += [f"{p.name}: {reason}; passport={passport or 'unknown'}; type={kind or 'unknown'}" for p, _, passport, kind, reason in uncertain]
        (review / "review_report.txt").write_text("\n".join(report), encoding="utf-8")
    if errors:
        with (review / "processing_errors.txt").open("w", encoding="utf-8") as stream:
            for source, reason in errors:
                stream.write(f"{source.name}: {reason}\n")

    return {
        "processed": total, "groups": len(groups), "saved": saved,
        "missing": missing, "review": len(uncertain), "errors": len(errors),
        "review_folder": str(review) if uncertain or errors else "",
    }

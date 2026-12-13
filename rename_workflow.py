"""Badge-driven passport document identification and rename workflow.

Nothing in this module runs until the RENAME spreadsheet START handler calls
run_badge_rename(). Photo Number is the photo's filename (without its
extension), not a position or count in the selected upload list. Source files
are never modified.
"""
from __future__ import annotations

import re
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
OUTPUT_SUFFIX = {
    "passport_front": "PPT_Front",
    "passport_back": "PPT_Back",
    "visa": "E-Visa",
    "photo": "Photo",
    "entry_seal": "Stamp",
}
REQUIRED = ("passport_front", "passport_back", "visa", "photo")
SAVE_ORDER = ("passport_front", "passport_back", "visa", "photo", "entry_seal")


def _safe_badge(value: str) -> str:
    value = value.strip()
    if not value or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", value):
        raise ValueError(f"Invalid Badge Number: {value!r}. Use letters, numbers, _ or -.")
    return value


def _normal_passport(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def run_badge_rename(files, output_dir, spreadsheet_rows, progress=None, output_callback=None):
    """Run OCR, grouping, rotation and badge naming only when explicitly called by START."""
    from document_sorter import _analyse

    if not str(output_dir or "").strip():
        raise ValueError("Choose an Output Folder on the main dashboard.")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in files]
    unsupported = [p.name for p in paths if p.suffix.lower() not in IMAGE_EXTENSIONS]
    paths = [p for p in paths if p.suffix.lower() in IMAGE_EXTENSIONS]
    if unsupported:
        raise ValueError("These selected files are not supported image documents: " + ", ".join(unsupported[:12]))
    if not paths:
        raise ValueError("No supported images are selected in the main dashboard.")
    if any(not p.is_file() for p in paths):
        raise ValueError("One or more selected files are no longer available. Select the files again.")

    # Index photos by their actual filename (without extension). The number
    # entered in the spreadsheet must match that filename, e.g. 711 -> 711.jpg.
    photos_by_name = {}
    for path in paths:
        key = path.stem.strip().casefold()
        photos_by_name.setdefault(key, []).append(path)

    rows = []
    seen_badges, seen_passports, seen_photo_numbers = set(), set(), set()
    for line, raw in enumerate(spreadsheet_rows, 1):
        badge, passport, photo_number = (str(v or "").strip() for v in raw)
        if not (badge or passport or photo_number):
            continue
        if not (badge and passport and photo_number):
            raise ValueError(f"Spreadsheet row {line}: Badge, Passport No. and Photo Number are all required.")
        badge = _safe_badge(badge)
        passport_key = _normal_passport(passport)
        if len(passport_key) < 6:
            raise ValueError(f"Spreadsheet row {line}: Passport Number is too short or invalid.")
        photo_key = photo_number.casefold()
        matches = photos_by_name.get(photo_key, [])
        if not matches:
            raise ValueError(f"Spreadsheet row {line}: photograph named '{photo_number}' was not found. Make sure a selected photo file is named '{photo_number}' (for example, {photo_number}.jpg).")
        if len(matches) > 1:
            raise ValueError(f"Spreadsheet row {line}: more than one selected file has the photo name '{photo_number}'. Keep only one matching photograph.")
        if badge.casefold() in seen_badges:
            raise ValueError(f"Spreadsheet row {line}: duplicate Badge Number {badge}.")
        if passport_key in seen_passports:
            raise ValueError(f"Spreadsheet row {line}: duplicate Passport Number {passport}.")
        if photo_key in seen_photo_numbers:
            raise ValueError(f"Spreadsheet row {line}: photo name '{photo_number}' is assigned more than once.")
        seen_badges.add(badge.casefold())
        seen_passports.add(passport_key)
        seen_photo_numbers.add(photo_key)
        rows.append({"badge": badge, "passport": passport_key, "photo_name": photo_key, "photo_path": matches[0], "docs": {}})

    if not rows:
        raise ValueError("Enter at least one complete spreadsheet row before pressing START.")

    # Never overwrite a prior batch's files. Check all target names before OCR
    # so a collision cannot leave a half-written set of documents.
    planned = [f"{row['badge']}_{OUTPUT_SUFFIX[kind]}.jpg"
               for row in rows for kind in SAVE_ORDER]
    existing = [name for name in planned if (output / name).exists()]
    if existing:
        raise FileExistsError("Output file(s) already exist; nothing was processed or overwritten: "
                              + ", ".join(existing[:12]))

    photo_paths = {row["photo_name"]: row["photo_path"] for row in rows}
    photo_path_set = {p.resolve() for p in photo_paths.values()}
    passport_to_row = {row["passport"]: row for row in rows}
    review, errors, saved = [], [], []
    document_paths = [p for p in paths if p.resolve() not in photo_path_set]
    total = len(document_paths)
    executable = _tesseract_executable()

    for index, source in enumerate(document_paths, 1):
        try:
            oriented, passport, kind, ocr_text = _analyse(source, executable, expected_passports=passport_to_row.keys())
            passport_key = _normal_passport(passport or "")
            if not passport_key or passport_key not in passport_to_row:
                review.append((source, oriented, f"Passport number could not be confidently matched (OCR: {passport or 'not found'}). OCR text: {' '.join(ocr_text.split())[:1200]}"))
            elif kind not in ("passport_front", "passport_back", "visa", "entry_seal"):
                review.append((source, oriented, f"Document type could not be confidently identified (passport {passport_key}). OCR text: {' '.join(ocr_text.split())[:1200]}"))
            else:
                row = passport_to_row[passport_key]
                if kind in row["docs"]:
                    review.append((source, oriented, f"Duplicate {kind} for passport {passport_key}; not overwritten."))
                else:
                    # Save a confidently matched document immediately. The
                    # dashboard receives the output event without waiting for
                    # OCR to finish on every remaining document.
                    filename = f"{row['badge']}_{OUTPUT_SUFFIX[kind]}.jpg"
                    destination = output / filename
                    try:
                        oriented.convert("RGB").save(destination, "JPEG", quality=95, optimize=True)
                        row["docs"][kind] = (source, oriented)
                        saved.append(filename)
                        if output_callback:
                            output_callback(filename, str(destination))
                    except Exception as exc:
                        errors.append(f"{source.name}: could not save {filename}: {exc}")
        except Exception as exc:
            errors.append(f"{source.name}: {exc}")
        if progress:
            progress(index, max(1, total), source.name)

    for row in rows:
        photo_path = row["photo_path"]
        try:
            with Image.open(photo_path) as opened:
                row["docs"]["photo"] = (photo_path, ImageOps.exif_transpose(opened).convert("RGB").copy())
        except Exception as exc:
            errors.append(f"{photo_path.name}: could not read assigned photo: {exc}")

    missing = []
    for row in rows:
        badge = row["badge"]
        for kind in REQUIRED:
            if kind not in row["docs"]:
                missing.append(f"{badge} (passport {row['passport']}): missing {OUTPUT_SUFFIX[kind]}")
        # Photograph names are assigned by the spreadsheet's Photo Number;
        # save each one after it has been matched to its exact filename.
        kind = "photo"
        if kind in row["docs"]:
            source, image = row["docs"][kind]
            filename = f"{badge}_{OUTPUT_SUFFIX[kind]}.jpg"
            destination = output / filename
            try:
                image.convert("RGB").save(destination, "JPEG", quality=95, optimize=True)
                saved.append(filename)
                if output_callback:
                    output_callback(filename, str(destination))
            except Exception as exc:
                errors.append(f"{source.name}: could not save {filename}: {exc}")

    review_dir = output / "REVIEW_REQUIRED"
    if review or errors:
        review_dir.mkdir(parents=True, exist_ok=True)
    for number, (source, image, reason) in enumerate(review, 1):
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", source.stem)[:60]
        image.convert("RGB").save(review_dir / f"REVIEW_{number:03d}_{safe}.jpg", "JPEG", quality=92)
    if review or errors:
        lines = ["MANUAL REVIEW REQUIRED", ""]
        lines.extend(f"{source.name}: {reason}" for source, _, reason in review)
        lines.extend(errors)
        (review_dir / "review_report.txt").write_text("\n".join(lines), encoding="utf-8")

    return {
        "people": len(rows), "saved": saved, "missing": missing,
        "review_count": len(review), "errors": errors,
        "review_folder": str(review_dir) if review or errors else "",
    }


def _tesseract_executable():
    import shutil
    import sys
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    candidates = (
        base / "tesseract" / "tesseract.exe",
        base / "vendor" / "tesseract" / "tesseract.exe",
        Path(shutil.which("tesseract") or "tesseract"),
        Path(r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError("Offline OCR engine is missing. Rebuild E-PIX PRO with bundled Tesseract.")

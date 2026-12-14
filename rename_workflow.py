"""Spreadsheet-controlled passport document identification and badge renaming.

All processing begins only when the in-app RENAME sheet's START is clicked.
Photo Number is the actual photo filename (stem), never an upload-list index.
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
DOC_KINDS = ("passport_front", "passport_back", "visa", "entry_seal")


def _safe_badge(value):
    value = value.strip()
    if not value or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", value):
        raise ValueError(f"Invalid Badge Number: {value!r}.")
    return value


def _normal(value):
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def _load_image(path):
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB").copy()


def _required_output_rotation(image, kind):
    """Apply the demonstrated final orientation to saved document images.

    The previous counter-clockwise transform was the wrong direction for
    the user's source scans. These three pages must turn 90 degrees clockwise
    so the passport photograph panel is at the bottom. E-Visa stays unchanged.
    """
    rotate_clockwise_kinds = {"passport_front", "passport_back", "entry_seal"}
    if kind in rotate_clockwise_kinds:
        return image.transpose(Image.Transpose.ROTATE_270)
    if kind == "visa":
        return image.copy()
    raise ValueError(f"Unknown document type for output rotation: {kind!r}")

def _review_output_image(source, kind, ocr_oriented):
    """Review copies must obey the same fixed rotation as successful outputs."""
    if kind in ("passport_front", "passport_back", "entry_seal", "visa"):
        return _required_output_rotation(_load_image(source), kind)
    return ocr_oriented.copy()


def run_badge_rename(files, output_dir, spreadsheet_rows, progress=None, output_callback=None):
    from document_sorter import _analyse, _tesseract_executable

    if not str(output_dir or "").strip():
        raise ValueError("Choose an Output Folder on the main dashboard.")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in files]
    unsupported = [p.name for p in paths if p.suffix.lower() not in IMAGE_EXTENSIONS]
    paths = [p for p in paths if p.suffix.lower() in IMAGE_EXTENSIONS]
    if unsupported:
        raise ValueError("Unsupported selected files: " + ", ".join(unsupported[:12]))
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError("No valid selected image files were found.")

    # Photo Number is the literal photo filename, e.g. 725.jpg -> 725.
    photos_by_name = {}
    for path in paths:
        photos_by_name.setdefault(path.stem.strip().casefold(), []).append(path)

    rows = []
    badges, passports, photo_names = set(), set(), set()
    for row_no, raw in enumerate(spreadsheet_rows, 1):
        badge, passport, photo_number = (str(v or "").strip() for v in raw)
        if not (badge or passport or photo_number):
            continue
        if not (badge and passport and photo_number):
            raise ValueError(f"Spreadsheet row {row_no}: Badge, Passport No. and Photo Number are required.")
        badge = _safe_badge(badge)
        passport_key = _normal(passport)
        if not 6 <= len(passport_key) <= 12:
            raise ValueError(f"Spreadsheet row {row_no}: invalid Passport Number.")
        photo_key = photo_number.casefold()
        matches = photos_by_name.get(photo_key, [])
        if len(matches) != 1:
            if not matches:
                raise ValueError(f"Spreadsheet row {row_no}: photo named '{photo_number}' was not selected.")
            raise ValueError(f"Spreadsheet row {row_no}: multiple selected images are named '{photo_number}'.")
        if badge.casefold() in badges or passport_key in passports or photo_key in photo_names:
            raise ValueError(f"Spreadsheet row {row_no}: duplicate Badge, Passport Number, or Photo Number.")
        badges.add(badge.casefold())
        passports.add(passport_key)
        photo_names.add(photo_key)
        rows.append({"badge": badge, "passport": passport_key, "photo": matches[0], "docs": {}})

    if not rows:
        raise ValueError("Enter at least one complete spreadsheet row before pressing START.")

    passport_to_row = {row["passport"]: row for row in rows}
    photo_paths = {row["photo"].resolve() for row in rows}
    document_paths = [p for p in paths if p.resolve() not in photo_paths]
    executable = _tesseract_executable()
    review, errors, saved = [], [], []
    total = len(document_paths)

    # The user's demonstrated sequence rule is narrow and explicit:
    # a stamp page belongs to the open passport group after its front page
    # and before its visa. It is optional if no stamp appears in that interval.
    open_stamp_passport = None
    for index, source in enumerate(document_paths, 1):
        try:
            oriented, found_passport, kind, ocr_text = _analyse(
                source, executable, expected_passports=passport_to_row.keys()
            )
            passport_key = _normal(found_passport or "")
            row = passport_to_row.get(passport_key) if passport_key else None

            if kind == "entry_seal" and not passport_key:
                if open_stamp_passport and open_stamp_passport in passport_to_row:
                    row = passport_to_row[open_stamp_passport]
                    passport_key = open_stamp_passport
                else:
                    review.append((source, _review_output_image(source, kind, oriented), "Stamp page found outside an unambiguous Passport Front-to-Visa sequence."))
                    if progress:
                        progress(index, max(1, total), source.name)
                    continue

            if not row:
                reason = f"Passport number could not be matched to the spreadsheet. OCR read: {found_passport or 'not found'}."
                review.append((source, _review_output_image(source, kind, oriented), reason + " OCR text: " + " ".join(ocr_text.split())[:900]))
            elif kind not in DOC_KINDS:
                review.append((source, _review_output_image(source, kind, oriented), f"Document type not confidently identified for passport {passport_key}. OCR: " + " ".join(ocr_text.split())[:900]))
            elif kind in row["docs"]:
                review.append((source, _review_output_image(source, kind, oriented), f"Duplicate {kind} for passport {passport_key}; not overwritten."))
            else:
                # Apply the exact source-image rotation demonstrated by the user.
                # OCR's best-orientation copy is used only for recognition; it is
                # not rotated a second time during export.
                source_image = _load_image(source)
                saved_image = _required_output_rotation(source_image, kind)
                filename = f"{row['badge']}_{OUTPUT_SUFFIX[kind]}.jpg"
                destination = output / filename
                if destination.exists():
                    errors.append(f"{source.name}: output already exists; not overwritten: {filename}")
                else:
                    saved_image.convert("RGB").save(destination, "JPEG", quality=95, optimize=True)
                    row["docs"][kind] = (source, saved_image)
                    saved.append(filename)
                    if output_callback:
                        output_callback(filename, str(destination))

            if kind == "passport_front" and row:
                open_stamp_passport = passport_key
            elif kind == "visa" and row and open_stamp_passport == passport_key:
                open_stamp_passport = None

        except Exception as exc:
            errors.append(f"{source.name}: {type(exc).__name__}: {exc}")
        if progress:
            progress(index, max(1, total), source.name)

    # Attach and save exactly the spreadsheet-selected photograph.
    for row in rows:
        try:
            photo = _load_image(row["photo"])
            filename = f"{row['badge']}_Photo.jpg"
            destination = output / filename
            if destination.exists():
                errors.append(f"{row['photo'].name}: output already exists; not overwritten: {filename}")
            else:
                photo.save(destination, "JPEG", quality=95, optimize=True)
                row["docs"]["photo"] = (row["photo"], photo)
                saved.append(filename)
                if output_callback:
                    output_callback(filename, str(destination))
        except Exception as exc:
            errors.append(f"{row['photo'].name}: could not save assigned photo: {exc}")

    missing = []
    for row in rows:
        for kind in REQUIRED:
            if kind not in row["docs"]:
                missing.append(f"{row['badge']} (passport {row['passport']}): missing {OUTPUT_SUFFIX[kind]}")

    review_dir = output / "REVIEW_REQUIRED"
    if review or errors:
        review_dir.mkdir(parents=True, exist_ok=True)
        report = ["MANUAL REVIEW REQUIRED", ""]
        for number, (source, image, reason) in enumerate(review, 1):
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", source.stem)[:60]
            image.convert("RGB").save(review_dir / f"REVIEW_{number:03d}_{safe}.jpg", "JPEG", quality=92)
            report.append(f"{source.name}: {reason}")
        report.extend(errors)
        (review_dir / "review_report.txt").write_text("\n".join(report), encoding="utf-8")

    return {
        "people": len(rows), "saved": saved, "missing": missing,
        "review_count": len(review), "errors": errors,
        "review_folder": str(review_dir) if review or errors else "",
    }



def run_rotation_only(files, output_dir, progress=None, output_callback=None):
    """Copy selected images to output; rotate only positions 1–3 90° left.

    Upload order is authoritative:
      1. Passport Front — rotate left once.
      2. Stamp — rotate left once.
      3. Passport Back — rotate left once.
      4. Every remaining image — copy unchanged.

    Spreadsheet cells, OCR, passport numbers, document classification and
    filename renaming are intentionally not consulted.
    """
    import shutil
    from PIL import Image, ImageOps

    if not str(output_dir or "").strip():
        raise ValueError("Choose an Output Folder on the main dashboard.")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    supported = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    paths = [Path(p).expanduser().resolve() for p in files]
    if not paths:
        raise ValueError("Choose one or more images on the main dashboard first.")
    invalid = [p.name for p in paths if p.suffix.lower() not in supported]
    if invalid:
        raise ValueError("Unsupported image file(s): " + ", ".join(invalid[:10]))

    saved = []
    errors = []
    total = len(paths)
    for index, source in enumerate(paths):
        if not source.is_file():
            errors.append(f"{source.name}: source file not found.")
        else:
            destination = output / source.name
            if destination.resolve() == source:
                errors.append(f"{source.name}: output folder is the same as the source folder.")
            elif destination.exists():
                errors.append(f"{source.name}: output already exists; not overwritten.")
            else:
                try:
                    if index < 3:
                        # Normalize any EXIF orientation first, then apply one
                        # true 90-degree counter-clockwise (left) rotation.
                        with Image.open(source) as opened:
                            image = ImageOps.exif_transpose(opened)
                            image.load()
                            rotated = image.rotate(90, expand=True)
                            fmt = (opened.format or source.suffix.lstrip(".")).upper()
                            if fmt == "JPG":
                                fmt = "JPEG"
                            if fmt == "JPEG":
                                rotated = rotated.convert("RGB")
                                rotated.save(destination, format=fmt, quality=95, optimize=True)
                            elif fmt == "PNG":
                                rotated.save(destination, format=fmt, optimize=True)
                            elif fmt == "WEBP":
                                rotated.save(destination, format=fmt, quality=95, method=4)
                            elif fmt == "TIFF":
                                rotated.save(destination, format=fmt, compression="tiff_lzw")
                            else:
                                rotated.save(destination, format=fmt)
                    else:
                        # All images after the first three are byte-for-byte copies.
                        shutil.copy2(source, destination)
                    saved.append(destination.name)
                    if output_callback:
                        output_callback(destination.name, str(destination))
                except Exception as exc:
                    errors.append(f"{source.name}: {type(exc).__name__}: {exc}")

        if progress:
            progress(index + 1, total, source.name)

    return {"saved": saved, "errors": errors, "total": total}

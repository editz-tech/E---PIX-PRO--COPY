from __future__ import annotations
import os, sys, traceback, time, base64, json, threading
from io import BytesIO
from pathlib import Path
import cv2
from portrait_alignment import straighten_portrait
from shadow_matte import build_subject_alpha
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, ImageFilter, ImageChops, ImageEnhance
from rename_workflow import run_badge_rename
from PySide6.QtCore import QObject, Signal, QThread, QTimer, Qt, QUrl, QSettings, QPoint
from PySide6.QtGui import QKeyEvent, QPixmap, QDesktopServices, QIcon, QFont, QColor, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, QLabel, QFileDialog, QLineEdit, QProgressBar, QCheckBox, QTextEdit, QGroupBox, QMessageBox, QFrame, QSizePolicy, QDialog, QSlider, QScrollArea, QToolButton, QMenu, QTabWidget, QComboBox, QColorDialog, QInputDialog, QTableWidget, QTableWidgetItem, QHeaderView, QStyledItemDelegate, QListWidget, QListWidgetItem)

APP_NAME = "E-PIX PRO"
RATIO = 35 / 45
# Match the supplied demo image's pixel dimensions and preserve 35 × 45 mm print sizing.
OUTPUT_SIZE = (1103, 1426)
DPI = (800, 805)

def resource_path(name):
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / name

class U2NetSession:
    """Direct full U2Net inference without rembg, pymatting or numba."""
    def __init__(self, model_path):
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Avoid CPU oversubscription on common Windows desktops while keeping
        # ONNX inference parallel. One inter-op worker is enough for this graph.
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def remove_background(self, image):
        rgb = image.convert("RGB")
        resized = rgb.resize((320, 320), Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = ((pixels - mean) / std).transpose(2, 0, 1)[None, ...].astype(np.float32)
        prediction = self.session.run(None, {self.input_name: tensor})[0][0, 0]
        low, high = float(prediction.min()), float(prediction.max())
        if high - low < 1e-8:
            raise RuntimeError("AI model returned an invalid foreground mask.")
        mask_image = build_subject_alpha(prediction, rgb)

        # Preserve transparent pixels introduced by expand=True rotation.
        # The RGB inference input cannot represent transparency, so explicitly
        # intersect the AI mask with the rotated source-image validity alpha.
        source_alpha = image.convert("RGBA").getchannel("A")
        mask_image = ImageChops.multiply(mask_image, source_alpha)

        rgba = rgb.convert("RGBA")
        rgba.putalpha(mask_image)
        return rgba


def output_path_for(source, output_dir):
    # Keep the exact original filename. Never silently append suffixes or overwrite.
    target = output_dir / source.name
    if target.resolve() == source.resolve():
        raise FileExistsError("Output folder is the same as the source location; choose a separate output folder.")
    if target.exists():
        raise FileExistsError(f"An output file named '{source.name}' already exists. Move it or choose another output folder.")
    return target

class FaceAnalyzer:
    """Face framing plus shoulder-line detection for level ID portraits."""
    def __init__(self):
        import mediapipe as mp
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.60
        )
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True, model_complexity=1,
            enable_segmentation=False, min_detection_confidence=0.55
        )

    def analyze_face(self, image):
        """Run only FaceMesh when face landmarks are needed."""
        rgb = np.asarray(image.convert("RGB"))
        height, width = rgb.shape[:2]
        face_box, face_roll = None, 0.0
        face_result = self._mesh.process(rgb)
        if face_result.multi_face_landmarks:
            points = face_result.multi_face_landmarks[0].landmark
            xs = np.array([p.x * width for p in points], dtype=np.float32)
            ys = np.array([p.y * height for p in points], dtype=np.float32)
            x0, x1 = int(max(0, np.floor(xs.min()))), int(min(width, np.ceil(xs.max())))
            y0, y1 = int(max(0, np.floor(ys.min()))), int(min(height, np.ceil(ys.max())))
            # Estimate head roll from both eye centres, not just the outer corners.
            right_eye = ((points[33].x + points[133].x) / 2.0,
                         (points[33].y + points[133].y) / 2.0)
            left_eye = ((points[362].x + points[263].x) / 2.0,
                        (points[362].y + points[263].y) / 2.0)
            dx = (left_eye[0] - right_eye[0]) * width
            dy = (left_eye[1] - right_eye[1]) * height
            face_roll = float(np.degrees(np.arctan2(dy, dx)))
            if x1 > x0 and y1 > y0:
                face_box = (x0, y0, x1 - x0, y1 - y0)
        return face_box, face_roll

    def analyze_pose(self, image):
        """Run only Pose when shoulder landmarks are needed."""
        rgb = np.asarray(image.convert("RGB"))
        height, width = rgb.shape[:2]
        shoulder_roll = None
        pose_result = self._pose.process(rgb)
        if pose_result.pose_landmarks:
            lm = pose_result.pose_landmarks.landmark
            left_shoulder, right_shoulder = lm[11], lm[12]
            if min(left_shoulder.visibility, right_shoulder.visibility) >= 0.45:
                dx = (right_shoulder.x - left_shoulder.x) * width
                dy = (right_shoulder.y - left_shoulder.y) * height
                angle = float(np.degrees(np.arctan2(dy, dx)))
                shoulder_roll = ((angle + 90.0) % 180.0) - 90.0
        return shoulder_roll

    def analyze(self, image):
        """Compatibility wrapper returning face and shoulder measurements."""
        face_box, face_roll = self.analyze_face(image)
        shoulder_roll = self.analyze_pose(image)
        return face_box, face_roll, shoulder_roll

    def close(self):
        self._mesh.close()
        self._pose.close()


def straighten_roll(image, analyzer):
    """Straighten the face first, then level only the lower shoulder/body region.

    The face is never locally warped. Expanded rotation uses replicated edge
    pixels instead of transparent fill, preventing white/transparent wedges
    from appearing in the shirt after background removal.
    """
    face_box, face_roll, shoulder_roll = analyzer.analyze(image)

    # The eye line is the authority for head alignment.
    if face_box is not None:
        roll = face_roll
    elif shoulder_roll is not None:
        roll = shoulder_roll
    else:
        roll = 0.0

    applied = max(-8.0, min(8.0, roll)) if abs(roll) >= 0.5 else 0.0

    if applied:
        # Expand the canvas while replicating boundary pixels. This is
        # important at the lower corners: shirt pixels are continued instead
        # of introducing transparent triangles that become white in the JPEG.
        arr = np.asarray(image.convert("RGBA"))
        h, w = arr.shape[:2]
        center = (w / 2.0, h / 2.0)
        matrix = cv2.getRotationMatrix2D(center, applied, 1.0)
        cos_a = abs(matrix[0, 0])
        sin_a = abs(matrix[0, 1])
        new_w = int(round((h * sin_a) + (w * cos_a)))
        new_h = int(round((h * cos_a) + (w * sin_a)))
        matrix[0, 2] += (new_w / 2.0) - center[0]
        matrix[1, 2] += (new_h / 2.0) - center[1]
        rotated = cv2.warpAffine(
            arr, matrix, (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        image = Image.fromarray(rotated, mode="RGBA")
        face_box, _, shoulder_roll = analyzer.analyze(image)

    # Level the shoulder line with a gradual vertical shear confined to the
    # neck/body and shirt below the detected face. The face and hair region
    # remain untouched; no face pixels are reconstructed or reshaped.
    pose_result = analyzer._pose.process(np.asarray(image.convert("RGB")))
    if pose_result.pose_landmarks and face_box is not None:
        lm = pose_result.pose_landmarks.landmark
        ls, rs = lm[11], lm[12]
        if min(ls.visibility, rs.visibility) >= 0.55:
            h, w = image.height, image.width
            x1, y1 = ls.x * w, ls.y * h
            x2, y2 = rs.x * w, rs.y * h
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) > 1.0:
                shoulder_angle = float(np.degrees(np.arctan2(dy, dx)))
                # Do not apply extreme corrections to naturally sloped poses.
                limited_angle = max(-5.0, min(5.0, shoulder_angle))
                slope = float(np.tan(np.radians(limited_angle)))
                if abs(limited_angle) >= 0.8:
                    center_x = (x1 + x2) / 2.0
                    shoulder_y = (y1 + y2) / 2.0
                    face_bottom = float(face_box[1] + face_box[3])
                    start_y = min(float(h - 2), max(face_bottom + 2.0, 0.0))
                    end_y = max(start_y + 1.0, min(float(h - 1), shoulder_y))
                    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                    blend = np.clip((yy - start_y) / (end_y - start_y), 0.0, 1.0)
                    map_x = xx
                    map_y = yy + (slope * (xx - center_x) * blend).astype(np.float32)
                    src = np.asarray(image.convert("RGBA"))
                    leveled = cv2.remap(
                        src, map_x, map_y, interpolation=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE
                    )
                    image = Image.fromarray(leveled, mode="RGBA")

    # Refresh face bounds after the lower-body warp for accurate crop placement.
    face_box, _, _ = analyzer.analyze(image)
    return image, face_box, applied


def passport_crop(subject_rgba, face_box=None):
    """Build a face-scaled 35:45 ID portrait with safe, level edges.

    A fixed full-frame resize makes faces too small when the camera framing
    differs. When landmarks are available, derive the crop from face height,
    leave room above the forehead for hair and below the chin for shoulders,
    and centre horizontally on the face. Out-of-frame crop areas stay
    transparent and are composited as pure white, never as rotated wedges.
    """
    rgba = subject_rgba.convert("RGBA")
    src_w, src_h = rgba.size
    target_ratio = RATIO

    if face_box:
        fx, fy, fw, fh = face_box
        fh = max(1.0, float(fh))
        face_cx = float(fx) + float(fw) / 2.0

        # Match the approved reference framing consistently across batch jobs:
        # a larger, clearly readable head; visible hairline/headroom; balanced
        # side space around the head; and shoulders/upper chest retained below.
        # The prior 0.34 value made faces noticeably too small in the final frame.
        FACE_HEIGHT_TARGET = 0.45
        TOP_WHITE_MARGIN = 0.025
        crop_h = fh / FACE_HEIGHT_TARGET
        crop_w = crop_h * target_ratio
        left = face_cx - crop_w / 2.0

        # Detect thin flyaway hair as well as the dense hair mass. The old
        # row threshold ignored sparse crown strands and clipped the top margin.
        alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
        foreground_rows = np.count_nonzero(alpha > 48, axis=1)
        min_row_pixels = max(4, int(round(src_w * 0.0045)))
        visible_rows = np.flatnonzero(foreground_rows >= min_row_pixels)
        if visible_rows.size:
            hair_top = float(visible_rows[0])
            top = hair_top - (TOP_WHITE_MARGIN * crop_h)
        else:
            # Conservative fallback if the foreground mask is empty.
            top = float(fy) - (0.45 * fh)
        # Use the last substantial foreground row as the lower boundary.
        # This removes both out-of-bounds transparent padding and an existing
        # blank white strip at the bottom of the source cutout.
        content_bottom = float(visible_rows[-1] + 1) if visible_rows.size else float(src_h)
        top = min(top, content_bottom - crop_h)
        crop_box = (
            int(round(left)), int(round(top)),
            int(round(left + crop_w)), int(round(top + crop_h))
        )
        rgba = rgba.crop(crop_box)
    else:
        # Landmark fallback: use the AI foreground mask to remove excess
        # blank space above the hair before making the 35:45 crop. The old
        # centre-crop fallback preserved the camera's original head position;
        # this left some batch outputs with 15–25% empty space above the head.
        alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
        foreground_rows = np.count_nonzero(alpha > 48, axis=1)
        min_row_pixels = max(4, int(round(src_w * 0.0045)))
        visible_rows = np.flatnonzero(foreground_rows >= min_row_pixels)
        if visible_rows.size:
            hair_top = int(visible_rows[0])
            top = max(0, int(round(hair_top - (0.025 * src_h))))
            crop_h = max(1, src_h - top)
            crop_w = max(1, int(round(crop_h * target_ratio)))
            if crop_w <= src_w:
                # Keep the face centred and preserve a balanced amount of
                # space on both sides; the lower shoulders may naturally
                # reach the frame edges, as in the supplied reference.
                left = (src_w - crop_w) // 2
                rgba = rgba.crop((left, top, left + crop_w, src_h))
            else:
                crop_h = max(1, int(round(src_w / target_ratio)))
                crop_top = max(0, src_h - crop_h)
                rgba = rgba.crop((0, crop_top, src_w, crop_top + crop_h))
        else:
            # Empty/invalid mask: retain a safe centred ratio crop.
            source_ratio = src_w / max(1, src_h)
            if source_ratio > target_ratio:
                crop_w = max(1, int(round(src_h * target_ratio)))
                left = (src_w - crop_w) // 2
                rgba = rgba.crop((left, 0, left + crop_w, src_h))
            elif source_ratio < target_ratio:
                crop_h = max(1, int(round(src_w / target_ratio)))
                top = max(0, (src_h - crop_h) // 2)
                rgba = rgba.crop((0, top, src_w, top + crop_h))

    rgba = rgba.resize(OUTPUT_SIZE, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", OUTPUT_SIZE, (255, 255, 255, 255))
    canvas.alpha_composite(rgba, (0, 0))
    return canvas.convert("RGB")


def apply_photo_adjustments(image, adjustments):
    """Apply the user's shared light/color settings to every finished ID photo."""
    values = {key: int(adjustments.get(key, 0)) for key in (
        "brightness", "exposure", "contrast", "highlights",
        "shadows", "vignette", "saturation", "warmth"
    )}
    if not any(values.values()):
        return image
    result = image.convert("RGB")
    if values["exposure"]:
        result = ImageEnhance.Brightness(result).enhance(2.0 ** (values["exposure"] / 100.0))
    if values["brightness"]:
        result = ImageEnhance.Brightness(result).enhance(max(0.0, 1.0 + values["brightness"] / 100.0))
    if values["contrast"]:
        result = ImageEnhance.Contrast(result).enhance(max(0.0, 1.0 + values["contrast"] / 100.0))
    if values["saturation"]:
        result = ImageEnhance.Color(result).enhance(max(0.0, 1.0 + values["saturation"] / 100.0))

    if values["highlights"] or values["shadows"] or values["warmth"] or values["vignette"]:
        pixels = np.asarray(result, dtype=np.float32).copy()
        luminance = (0.2126 * pixels[:, :, 0] + 0.7152 * pixels[:, :, 1] +
                     0.0722 * pixels[:, :, 2]) / 255.0
        amount = values["highlights"] / 100.0
        if amount:
            mask = np.clip((luminance - 0.35) / 0.65, 0.0, 1.0) ** 1.5
            if amount > 0:
                pixels += (255.0 - pixels) * (mask[:, :, None] * amount * 0.55)
            else:
                pixels *= (1.0 - mask[:, :, None] * abs(amount) * 0.65)
        amount = values["shadows"] / 100.0
        if amount:
            mask = np.clip((0.65 - luminance) / 0.65, 0.0, 1.0) ** 1.5
            if amount > 0:
                pixels += (255.0 - pixels) * (mask[:, :, None] * amount * 0.55)
            else:
                pixels *= (1.0 - mask[:, :, None] * abs(amount) * 0.65)
        warmth = values["warmth"] / 100.0 * 0.22
        if warmth:
            pixels[:, :, 0] *= (1.0 + warmth)
            pixels[:, :, 2] *= (1.0 - warmth)
        vignette = values["vignette"] / 100.0 * 0.65
        if vignette:
            height, width = pixels.shape[:2]
            yy, xx = np.ogrid[-1.0:1.0:complex(height), -1.0:1.0:complex(width)]
            radius = np.sqrt(xx * xx + yy * yy) / np.sqrt(2.0)
            falloff = np.clip(radius, 0.0, 1.0) ** 1.7
            pixels *= (1.0 - vignette * falloff)[:, :, None]
        result = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), "RGB")
    return result



def process_photo(source, destination, session, face_analyzer, adjustments=None):
    with Image.open(source) as opened:
        original = ImageOps.exif_transpose(opened).convert("RGBA")

    original, face_box, roll, shoulder_angle = straighten_portrait(original, face_analyzer)
    cutout = session.remove_background(original)
    # Skip optional per-photo lighting/tone normalization for a faster, neutral pipeline.
    # Use the post-straightening face position to centre the final portrait.
    result = passport_crop(cutout, face_box)
    result = apply_photo_adjustments(result, adjustments or {})
    result = result.filter(ImageFilter.UnsharpMask(radius=0.9, percent=105, threshold=3))
    output_dpi = DPI
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = destination.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        result.save(destination, "JPEG", quality=96, dpi=output_dpi, optimize=False)
    elif suffix == ".png":
        result.save(destination, "PNG", dpi=output_dpi, optimize=False, compress_level=3)
    elif suffix in (".tif", ".tiff"):
        result.save(destination, "TIFF", dpi=output_dpi, compression="tiff_lzw")
    elif suffix == ".bmp":
        result.save(destination, "BMP", dpi=output_dpi)
    elif suffix == ".webp":
        result.save(destination, "WEBP", quality=96, method=4)
    else:
        raise ValueError(f"Unsupported output format: {suffix}")
    if face_box is None:
        return "face not detected — centered fallback; retake/review recommended"
    shoulder_status = "not detected — manual review required" if shoulder_angle is None else f"residual {shoulder_angle:.1f}°"
    review = " • REVIEW: shoulder line may still be uneven" if shoulder_angle is None or abs(shoulder_angle) > 2.0 else ""
    return f"face roll corrected {roll:.1f}°; shoulder line {shoulder_status}{review}"

def process_white_background_photo(source, destination, session):
    """Replace only the background with pure white; preserve original framing and subject."""
    with Image.open(source) as opened:
        source_dpi = opened.info.get("dpi", DPI)
        original = ImageOps.exif_transpose(opened).convert("RGBA")
    cutout = session.remove_background(original)
    white_canvas = Image.new("RGBA", original.size, (255, 255, 255, 255))
    white_canvas.alpha_composite(cutout)
    result = white_canvas.convert("RGB")
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = destination.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        result.save(destination, "JPEG", quality=96, dpi=source_dpi, optimize=False)
    elif suffix == ".png":
        result.save(destination, "PNG", dpi=source_dpi, optimize=False, compress_level=3)
    elif suffix in (".tif", ".tiff"):
        result.save(destination, "TIFF", dpi=source_dpi, compression="tiff_lzw")
    elif suffix == ".bmp":
        result.save(destination, "BMP", dpi=source_dpi)
    elif suffix == ".webp":
        result.save(destination, "WEBP", quality=96, method=4)
    else:
        raise ValueError(f"Unsupported output format: {suffix}")
    return "background changed to pure white only"


class Worker(QObject):
    progress = Signal(int, int, str)
    done = Signal(int, int)
    failed = Signal(str)
    def __init__(self, files, output, adjustments=None, pause_event=None, cancel_event=None, mode="passport"):
        super().__init__()
        self.files, self.output = files, output
        self.adjustments = dict(adjustments or {})
        self.mode = mode
        self.pause_event = pause_event or threading.Event()
        self.pause_event.set()
        self.cancel_event = cancel_event or threading.Event()
    def run(self):
        try:
            model_dir = resource_path("models")
            os.environ["U2NET_HOME"] = str(model_dir)
            model = model_dir / "u2net.onnx"
            if not model.exists():
                raise RuntimeError("Offline AI model missing. Reinstall the application.")
            self.progress.emit(0, 100, "Loading offline portrait AI models…")
            session = U2NetSession(model)
            face_analyzer = FaceAnalyzer() if self.mode == "passport" else None
            ok = errors = 0
            total_photos = max(1, len(self.files))
            for i, src in enumerate(self.files, 1):
                # Pause/cancel are checked between photos so an in-flight photo
                # can finish safely without leaving a partially-written output.
                while not self.cancel_event.is_set() and not self.pause_event.wait(0.1):
                    pass
                if self.cancel_event.is_set():
                    break
                try:
                    base_percent = int(((i - 1) / total_photos) * 100)
                    self.progress.emit(
                        base_percent, 100,
                        f"Preparing photo {i} of {len(self.files)}: {src.name}"
                    )
                    target = output_path_for(src, self.output)

                    if self.mode == "white_bg":
                        framing = process_white_background_photo(src, target, session)
                    else:
                        framing = process_photo(
                            src, target, session, face_analyzer, self.adjustments
                        )
                    ok += 1
                    self.progress.emit(
                        int((i / total_photos) * 100), 100,
                        f"Saved ({framing}): {src.name} → {target.name}"
                    )
                except Exception as exc:
                    errors += 1
                    self.progress.emit(
                        int((i / total_photos) * 100), 100,
                        f"FAILED: {src.name}: {exc}"
                    )
            if face_analyzer is not None:
                face_analyzer.close()
            self.done.emit(ok, errors)
        except Exception:
            self.failed.emit(traceback.format_exc())


class AdjustmentDialog(QDialog):
    """Borderless transparent photo adjustment controls."""
    adjustmentsChanged = Signal()
    CONTROL_SPECS = (
        ("brightness", "☼", "Brightness"), ("exposure", "◉", "Exposure"),
        ("contrast", "◐", "Contrast"), ("highlights", "◌", "Highlights"),
        ("shadows", "◍", "Shadows"), ("vignette", "●", "Vignette"),
        ("saturation", "✎", "Saturation"), ("warmth", "♨", "Warmth"),
    )

    def __init__(self, parent=None, settings=None):
        super().__init__(parent)
        self.setWindowTitle("Photo Adjustments")
        self.setModal(False)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setMinimumSize(430, 620)
        self.resize(455, 700)
        self.settings = settings
        self.controls = {}
        self.value_labels = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 16)
        outer.setSpacing(10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: 0; } QScrollArea > QWidget > QWidget { background: transparent; }")
        body = QWidget()
        body.setAttribute(Qt.WA_TranslucentBackground, True)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(13)
        title = QLabel("ADJUSTMENTS")
        title.setObjectName("adjustSection")
        layout.addWidget(title)
        for key, glyph, caption in self.CONTROL_SPECS:
            row = QHBoxLayout()
            name = QLabel(f"{glyph}  {caption}")
            name.setObjectName("adjustName")
            value = QLabel("0")
            value.setObjectName("adjustValue")
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value.setMinimumWidth(36)
            row.addWidget(name, 1)
            row.addWidget(value)
            layout.addLayout(row)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(-100, 100)
            slider.setValue(0)
            slider.setTracking(True)
            slider.setSingleStep(1)
            slider.setPageStep(5)
            slider.setObjectName("photoAdjustmentSlider")
            slider.valueChanged.connect(lambda v, label=value: label.setText(str(v)))
            slider.valueChanged.connect(lambda _value: self.adjustmentsChanged.emit())
            self.controls[key] = slider
            self.value_labels[key] = value
            layout.addWidget(slider)
            layout.addSpacing(3)
        layout.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        buttons = QHBoxLayout()
        reset = QPushButton("Reset")
        reset.clicked.connect(self.reset_values)
        done = QPushButton("Done")
        done.setObjectName("adjustDone")
        done.clicked.connect(self.reject)
        buttons.addWidget(reset)
        buttons.addStretch(1)
        buttons.addWidget(done)
        outer.addLayout(buttons)
        self.setStyleSheet("""
            QDialog { background:transparent; border:0; color:#f1f1f1; font-family:"Segoe UI"; }
            QWidget { background:transparent; }
            QScrollArea, QScrollArea QWidget { background:transparent; border:0; }
            QLabel { color:#f1f1f1; font-size:11pt; }
            QLabel#adjustSection { font-size:11pt; font-weight:800; padding:5px 0; letter-spacing:0.6px; }
            QLabel#adjustName, QLabel#adjustValue { font-size:10pt; }
            QSlider#photoAdjustmentSlider { min-height:28px; }
            QSlider#photoAdjustmentSlider::groove:horizontal { height:5px; background:#555555; border-radius:2px; }
            QSlider#photoAdjustmentSlider::sub-page:horizontal { background:#42aee8; border-radius:2px; }
            QSlider#photoAdjustmentSlider::add-page:horizontal { background:#555555; border-radius:2px; }
            QSlider#photoAdjustmentSlider::handle:horizontal {
                background:#f5f5f5; border:2px solid #42aee8;
                width:16px; height:16px; margin:-7px 0; border-radius:9px;
            }
            QSlider#photoAdjustmentSlider::handle:horizontal:hover { background:#ffffff; border:3px solid #42c5ff; }
            QPushButton {
                background:#303030; color:#f5f5f5; border:1px solid #555555;
                border-radius:9px; padding:9px 18px; min-width:75px;
            }
            QPushButton:hover { background:#3a3a3a; border-color:#777777; }
            QPushButton#adjustDone { background:#343434; border-color:#777777; font-weight:700; }
        """)

    def values(self):
        return {key: slider.value() for key, slider in self.controls.items()}

    def set_values(self, values):
        for key, slider in self.controls.items():
            slider.blockSignals(True)
            slider.setValue(int(values.get(key, 0)))
            slider.blockSignals(False)
            self.value_labels[key].setText(str(slider.value()))
        self.adjustmentsChanged.emit()

    def reset_values(self):
        self.set_values({key: 0 for key, _glyph, _caption in self.CONTROL_SPECS})


class SecretSealDialog(QDialog):
    """Hidden creator seal shown from the tiny camera in the brand logo."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint)
        self.setObjectName("secretSealPopup")
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setStyleSheet("QDialog#secretSealPopup { background:#000000; border:0; }")

        seal_path = resource_path("assets/secret_seal.png.b64")
        seal_bytes = base64.b64decode(seal_path.read_text(encoding="ascii").strip())
        seal_pixmap = QPixmap()
        if not seal_pixmap.loadFromData(seal_bytes, "PNG"):
            raise ValueError("The supplied E-PIX PRO secret seal could not be loaded")

        # Show only the user's supplied seal, preserving its full square-ish
        # composition and avoiding any generated, redrawn, or substitute art.
        display = seal_pixmap.scaled(
            560, 554, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        image = QLabel(self)
        image.setPixmap(display)
        image.setAlignment(Qt.AlignCenter)
        image.setStyleSheet("background:#000000;border:0;")
        image.setFixedSize(display.size())
        self.setFixedSize(display.size())

    def show_centered(self):
        if self.parentWidget() is not None:
            parent = self.parentWidget()
            center = parent.mapToGlobal(parent.rect().center())
            self.move(center.x() - self.width() // 2,
                      center.y() - self.height() // 2)
        self.show()



class VisibleTextDelegate(QStyledItemDelegate):
    """Plain inline editor: no nested box, border, or password masking."""
    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        editor.setEchoMode(QLineEdit.Normal)
        editor.setInputMask("")
        editor.setFrame(False)
        editor.setContentsMargins(0, 0, 0, 0)
        editor.setFont(QFont("Arial", 14, QFont.Normal))
        editor.setInputMethodHints(Qt.ImhNone)
        editor.setStyleSheet(
            "QLineEdit { background:transparent; color:#ffffff; "
            "selection-background-color:#555555; selection-color:#ffffff; "
            "border:0; outline:0; padding:0 4px; "
            "font-family:Arial; font-size:14pt; font-weight:400; }"
        )
        return editor

    def setEditorData(self, editor, index):
        editor.setEchoMode(QLineEdit.Normal)
        editor.setInputMask("")
        editor.setText(str(index.data(Qt.EditRole) or ""))
        editor.setCursorPosition(len(editor.text()))

    def setModelData(self, editor, model, index):
        model.setData(index, editor.text(), Qt.EditRole)

class RenameTableWidget(QTableWidget):
    """Temporary spreadsheet grid with clipboard shortcuts and Excel-style fill handle."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fill_drag_origin = None
        self._fill_drag_target = None
        self._undo_history = []
        self._redo_history = []
        self._last_snapshot = []
        self.itemChanged.connect(self._record_cell_change)

    def _snapshot(self):
        state = []
        for row in range(self.rowCount()):
            row_state = []
            for col in range(self.columnCount()):
                item = self.item(row, col)
                if item is None:
                    row_state.append(None)
                else:
                    row_state.append({
                        "text": item.text(),
                        "font": QFont(item.font()),
                        "foreground": QColor(item.foreground().color()),
                        "background": QColor(item.background().color()),
                    })
            state.append(row_state)
        return state

    def initialize_undo_history(self):
        self._undo_history.clear()
        self._redo_history.clear()
        self._last_snapshot = self._snapshot()

    def _record_cell_change(self, _item):
        if not self._last_snapshot:
            self._last_snapshot = self._snapshot()
            return
        self._undo_history.append(self._last_snapshot)
        if len(self._undo_history) > 250:
            self._undo_history.pop(0)
        self._redo_history.clear()
        self._last_snapshot = self._snapshot()

    def _restore_snapshot(self, state):
        self.blockSignals(True)
        self.setRowCount(len(state))
        for row, row_state in enumerate(state):
            for col, cell in enumerate(row_state):
                if cell is None:
                    self.takeItem(row, col)
                    continue
                item = self.item(row, col) or QTableWidgetItem("")
                item.setText(cell["text"])
                item.setFont(cell["font"])
                item.setForeground(cell["foreground"])
                item.setBackground(cell["background"])
                self.setItem(row, col, item)
        self.blockSignals(False)
        self._last_snapshot = self._snapshot()
        self.viewport().update()

    def undo_edit(self):
        if not self._undo_history:
            return
        self._redo_history.append(self._snapshot())
        self._restore_snapshot(self._undo_history.pop())

    def redo_edit(self):
        if not self._redo_history:
            return
        self._undo_history.append(self._snapshot())
        self._restore_snapshot(self._redo_history.pop())

    def paintEvent(self, event):
        super().paintEvent(event)
        indexes = self.selectedIndexes()
        if not indexes:
            return
        rows = [index.row() for index in indexes]
        cols = [index.column() for index in indexes]
        bottom = max(rows)
        right = max(cols)
        if right <= 0:
            return
        rect = self.visualRect(self.model().index(bottom, right))
        if not rect.isValid():
            return
        painter = QPainter(self.viewport())
        painter.setPen(QPen(QColor("#ffffff"), 1))
        painter.setBrush(QColor("#ffffff"))
        painter.drawRect(rect.right() - 4, rect.bottom() - 4, 6, 6)
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            indexes = self.selectedIndexes()
            if indexes:
                bottom = max(index.row() for index in indexes)
                right = max(index.column() for index in indexes)
                if right > 0:
                    rect = self.visualRect(self.model().index(bottom, right))
                    handle = rect.adjusted(rect.width() - 9, rect.height() - 9, 3, 3)
                    if handle.contains(event.position().toPoint()):
                        self._fill_drag_origin = (bottom, right, min(index.row() for index in indexes), min(index.column() for index in indexes))
                        self._fill_drag_target = (bottom, right)
                        return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._fill_drag_origin and (event.buttons() & Qt.LeftButton):
            index = self.indexAt(event.position().toPoint())
            if index.isValid() and index.column() > 0:
                self._fill_drag_target = (index.row(), index.column())
                self.viewport().update()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._fill_drag_origin and event.button() == Qt.LeftButton:
            source_row, source_col, top_row, left_col = self._fill_drag_origin
            target_row, target_col = self._fill_drag_target or (source_row, source_col)
            source = self.item(source_row, source_col)
            if source:
                if target_col == source_col and target_row != source_row:
                    seed_text = source.text().strip()
                    try:
                        seed = float(seed_text.replace(",", ""))
                        direction = 1 if target_row > source_row else -1
                        start = source_row + direction
                        stop = target_row + direction
                        for row in range(start, stop, direction):
                            value = seed + (row - source_row)
                            text = str(int(value)) if value.is_integer() else f"{value:g}"
                            item = self.item(row, source_col) or QTableWidgetItem("")
                            item.setText(text)
                            item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                            self.setItem(row, source_col, item)
                    except ValueError:
                        direction = 1 if target_row > source_row else -1
                        for row in range(source_row + direction, target_row + direction, direction):
                            item = self.item(row, source_col) or QTableWidgetItem("")
                            item.setText(seed_text)
                            self.setItem(row, source_col, item)
                elif target_row == source_row and target_col != source_col:
                    direction = 1 if target_col > source_col else -1
                    for col in range(source_col + direction, target_col + direction, direction):
                        if col > 0:
                            item = self.item(source_row, col) or QTableWidgetItem("")
                            item.setText(source.text())
                            self.setItem(source_row, col, item)
            self._fill_drag_origin = None
            self._fill_drag_target = None
            self.viewport().update()
            return
        self._fill_drag_origin = None
        self._fill_drag_target = None
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        ctrl = bool(event.modifiers() & Qt.ControlModifier)
        if ctrl and key == Qt.Key_Z:
            self.undo_edit()
            return
        if ctrl and key == Qt.Key_Y:
            self.redo_edit()
            return
        if ctrl and key in (Qt.Key_C, Qt.Key_X):
            ranges = self.selectedRanges()
            if ranges:
                area = ranges[0]
                lines = []
                for row in range(area.topRow(), area.bottomRow() + 1):
                    vals = [self.item(row, col).text() if self.item(row, col) else '' for col in range(area.leftColumn(), area.rightColumn() + 1)]
                    lines.append(chr(9).join(vals))
                QApplication.clipboard().setText(chr(10).join(lines))
                if key == Qt.Key_X:
                    for row in range(area.topRow(), area.bottomRow() + 1):
                        for col in range(area.leftColumn(), area.rightColumn() + 1):
                            item = self.item(row, col)
                            if item and item.flags() & Qt.ItemIsEditable: item.setText('')
            return
        if ctrl and key == Qt.Key_V:
            pasted = QApplication.clipboard().text()
            if pasted:
                start_row, start_col = max(0, self.currentRow()), max(1, self.currentColumn())
                for ro, line in enumerate(pasted.splitlines()):
                    row = start_row + ro
                    if row >= self.rowCount():
                        self.setRowCount(row + 1)
                        serial = QTableWidgetItem(str(row + 1))
                        serial.setFlags(serial.flags() & ~Qt.ItemIsEditable)
                        serial.setTextAlignment(Qt.AlignCenter)
                        self.setItem(row, 0, serial)
                    for co, value in enumerate(line.split(chr(9))):
                        col = start_col + co
                        if col >= self.columnCount(): break
                        item = self.item(row, col)
                        if item and item.flags() & Qt.ItemIsEditable: item.setText(value)
            return
        if key in (Qt.Key_Delete, Qt.Key_Backspace):
            for index in self.selectedIndexes():
                item = self.item(index.row(), index.column())
                if item and item.flags() & Qt.ItemIsEditable: item.setText('')
            return
        if ctrl and key == Qt.Key_A:
            self.selectAll()
            return
        if key in (Qt.Key_Return, Qt.Key_Enter):
            self.setCurrentCell(min(self.currentRow() + 1, self.rowCount() - 1), max(1, self.currentColumn()))
            return
        super().keyPressEvent(event)

class BadgeRenameWorker(QObject):
    progress = Signal(int, int, str)
    output = Signal(str, str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, files, output_dir, rows):
        super().__init__()
        self.files = list(files)
        self.output_dir = str(output_dir)
        self.rows = list(rows)

    def run(self):
        try:
            result = run_badge_rename(
                self.files, self.output_dir, self.rows,
                progress=lambda current, total, name: self.progress.emit(current, total, name),
                output_callback=lambda name, path: self.output.emit(name, path)
            )
            self.done.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        icon_path = resource_path("assets/epix_icon.png.b64")
        if icon_path.exists():
            try:
                icon_bytes = base64.b64decode(icon_path.read_text(encoding="ascii"))
                icon_pixmap = QPixmap()
                if icon_pixmap.loadFromData(icon_bytes, "PNG"):
                    self.setWindowIcon(QIcon(icon_pixmap))
            except Exception as icon_error:
                print(f"Warning: E-PIX application icon could not be loaded: {icon_error}")
        self.resize(1100, 760)
        self.setMinimumSize(980, 640)
        self.files = []
        self.settings = QSettings("EPIX", "E-PIX PRO")
        self.processing_started = None
        self.thread = None
        self.worker = None
        self.pause_event = None
        self.cancel_event = None
        self.is_paused = False
        self.clear_when_stopped = False
        self.processing_active = False
        self.rename_thread = None
        self.rename_worker = None
        self.rename_active = False
        self.rename_dialog = None

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        page = QVBoxLayout(root)
        page.setContentsMargins(16, 10, 16, 12)
        page.setSpacing(10)

        # Brand header: match the supplied reference header proportions and spacing.
        header = QHBoxLayout()
        header.setSpacing(18)
        header.addSpacing(34)
        self.logo_label = QLabel()
        self.logo_label.setFixedSize(560, 170)
        self.logo_label.setStyleSheet("background:transparent;border:0;")
        logo_path = resource_path("assets/epix_logo.png.b64")
        logo_loaded = False
        if logo_path.exists():
            try:
                logo_bytes = base64.b64decode(logo_path.read_text(encoding="ascii"))
                pix = QPixmap()
                if not pix.loadFromData(logo_bytes, "PNG"):
                    raise ValueError("The packaged E-PIX logo PNG is invalid")
                pix = pix.scaled(560, 170, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.logo_label.setPixmap(pix.scaled(self.logo_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self.logo_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                logo_loaded = True
            except Exception as logo_error:
                print(f"Warning: E-PIX logo could not be loaded: {logo_error}")
        if not logo_loaded:
            self.logo_label.setText("E-PIX <span style='color:#1685ff'>PRO</span>")
            self.logo_label.setTextFormat(Qt.RichText)
            self.logo_label.setStyleSheet(
                "background:transparent;border:0;font-size:27px;font-weight:800;"
                "letter-spacing:2px;color:#ffffff;"
            )
            self.logo_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        # Invisible Easter-egg hit target placed over the tiny camera in
        # the supplied E-PIX PRO logo. It does not alter the visible branding.
        self.secret_camera_button = QPushButton("", self.logo_label)
        self.secret_camera_button.setGeometry(374, 97, 52, 48)
        self.secret_camera_button.setCursor(Qt.PointingHandCursor)
        self.secret_camera_button.setFocusPolicy(Qt.NoFocus)
        self.secret_camera_button.setToolTip("")
        self.secret_camera_button.setStyleSheet(
            "QPushButton { background:transparent; border:0; padding:0; }"
            "QPushButton:hover { background:transparent; border:0; }"
            "QPushButton:pressed { background:transparent; border:0; }"
        )
        self.secret_camera_button.clicked.connect(self.show_secret_seal)
        self.secret_camera_button.raise_()
        header.addWidget(self.logo_label)
        header.addStretch(1)

        # Round RENAME shortcut, matching the sun button's white circular outline.
        self.rename_button = QPushButton("")
        self.rename_button.setFixedSize(58, 58)
        self.rename_button.setCursor(Qt.PointingHandCursor)
        self.rename_button.setToolTip("Open the temporary in-app rename workspace.")
        self.rename_button.setStyleSheet("""
            QPushButton {
                background:#000000; border:1px solid #777777;
                border-radius:29px; padding:0px;
            }
            QPushButton:hover { border-color:#ffffff; background:#171717; }
            QPushButton:pressed { background:#292929; }
        """)
        rename_button_label = QLabel(
            "<span style='font-size:21px;font-weight:700;'>✎</span>"
            "<br><span style='font-size:8px;font-weight:700;letter-spacing:0.3px;'>RENAME</span>",
            self.rename_button
        )
        rename_button_label.setAlignment(Qt.AlignCenter)
        rename_button_label.setGeometry(0, 1, 58, 56)
        rename_button_label.setStyleSheet("color:#ffffff;background:transparent;border:0;")
        rename_button_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.rename_button.clicked.connect(lambda checked=False: self._launch_rename_workspace())
        header.addWidget(self.rename_button)

        # Sun-only icon control opens the photo-wide light and color tools.
        self.adjust_button = QPushButton("☼")
        self.adjust_button.setCheckable(True)
        self.adjust_button.setFixedSize(58, 58)
        self.adjust_button.setCursor(Qt.PointingHandCursor)
        self.adjust_button.setToolTip("Open photo light and color adjustments")
        self.adjust_button.setStyleSheet("""
            QPushButton {
                background:#000000; color:#ffffff; border:1px solid #777777;
                border-radius:29px; padding:8px; font-size:26px; font-weight:700;
            }
            QPushButton:hover { border-color:#ffffff; background:#171717; }
            QPushButton:checked { background:#000000; color:#ffffff; border-color:#ffffff; }
        """)
        self.adjustments_dialog = AdjustmentDialog(self, self.settings)
        self.preview_source_image = None
        self.preview_source_path = None
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(False)
        self.preview_timer.setInterval(30)
        self.preview_dirty = False
        self.preview_timer.timeout.connect(self.render_pending_preview)
        self.adjustments_dialog.adjustmentsChanged.connect(self.schedule_preview_update)
        self.adjust_button.toggled.connect(self.toggle_adjustments)
        self.adjustments_dialog.finished.connect(lambda _result: self.adjust_button.setChecked(False))
        header.addWidget(self.adjust_button)
        header.addSpacing(14)  # Nudge the sun control slightly left from the window edge.

        page.addLayout(header)

        hero = QHBoxLayout()
        hero.addStretch(1)
        self.selection_summary = QLabel("0 PHOTOS SELECTED")
        self.selection_summary.setStyleSheet("color:#f2f2f2;font-size:9pt;font-weight:700;letter-spacing:1px;")
        hero.addWidget(self.selection_summary)
        page.addLayout(hero)

        content = QHBoxLayout()
        content.setSpacing(16)

        # Left card: live source-photo preview.
        preview_card = QFrame()
        preview_card.setObjectName("panel")
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(16, 16, 16, 16)
        preview_layout.setSpacing(12)
        preview_heading = QHBoxLayout()
        preview_head = QLabel("PHOTO PREVIEW")
        preview_head.setObjectName("panelTitle")
        preview_heading.addWidget(preview_head)
        preview_heading.addStretch(1)
        preview_layout.addLayout(preview_heading)
        self.preview = QLabel("Choose photos to preview\n\n35 × 45 mm ID format")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(220, 250)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.preview.setObjectName("photoPreview")
        preview_layout.addWidget(self.preview, 1)
        content.addWidget(preview_card, 5)

        # Centre card: quick actions and output destination.
        actions_card = QFrame()
        actions_card.setObjectName("panel")
        actions_layout = QVBoxLayout(actions_card)
        actions_layout.setContentsMargins(16, 16, 16, 16)
        actions_layout.setSpacing(14)
        actions_title = QLabel("QUICK ACTIONS")
        actions_title.setObjectName("panelTitle")
        actions_layout.addWidget(actions_title)
        actions_grid = QGridLayout()
        actions_grid.setSpacing(10)

        add_tile = QPushButton("▧  Add Photos")
        add_tile.clicked.connect(self.choose_multiple)
        folder_tile = QPushButton("▣  Choose Folder")
        folder_tile.clicked.connect(self.choose_folder)
        output_tile = QPushButton("▤  Output Folder")
        output_tile.clicked.connect(self.choose_output)
        results_tile = QPushButton("◉  View Result")
        results_tile.clicked.connect(self.open_output_folder)
        for tile in (add_tile, folder_tile, output_tile, results_tile):
            tile.setMinimumHeight(52)
            tile.setCursor(Qt.PointingHandCursor)
            tile.setStyleSheet(tile.styleSheet() + "QPushButton {font-size:11pt;font-weight:700;padding:8px;}")
        add_tile.setObjectName("primary")
        actions_grid.addWidget(add_tile, 0, 0)
        actions_grid.addWidget(folder_tile, 0, 1)
        actions_grid.addWidget(output_tile, 1, 0)
        actions_grid.addWidget(results_tile, 1, 1)
        actions_layout.addLayout(actions_grid)

        # Keep the selected destination internally. A folder becomes the
        # permanent launch default only when the user enables the checkbox.
        fallback_output = str(Path.home() / "Pictures" / "E-Pix Output")
        saved_output = str(self.settings.value("default_output", fallback_output))
        # Migrate older installs: previously selected folders were always saved.
        saved_default_enabled = self.settings.value(
            "default_output_enabled", self.settings.contains("default_output"),
            type=bool
        )
        self.output = QLineEdit(saved_output if saved_default_enabled else fallback_output)
        self.output.hide()
        self.default_output_checkbox = QCheckBox("Set as default")
        self.default_output_checkbox.setChecked(saved_default_enabled)
        self.default_output_checkbox.setToolTip(
            "Remember this output folder and automatically use it whenever E-PIX PRO opens."
        )
        self.default_output_checkbox.toggled.connect(self.set_default_output_enabled)
        actions_grid.addWidget(self.default_output_checkbox, 2, 0, alignment=Qt.AlignLeft)

        self.preserve = QCheckBox("Preserve original filenames")
        self.preserve.setChecked(True)
        self.preserve.setEnabled(False)
        actions_grid.addWidget(self.preserve, 2, 1, alignment=Qt.AlignLeft)
        processing_controls = QHBoxLayout()
        processing_controls.setSpacing(8)
        self.stop_button = QPushButton("■  STOP")
        self.stop_button.setMinimumHeight(40)
        self.stop_button.setEnabled(False)
        self.stop_button.setToolTip(
            "Stop the batch after the photo currently being processed finishes safely."
        )
        self.stop_button.clicked.connect(self.stop_processing)
        processing_controls.addWidget(self.stop_button)
        self.pause_button = QPushButton("Ⅱ  PAUSE")
        self.pause_button.setMinimumHeight(40)
        self.pause_button.setEnabled(False)
        self.pause_button.clicked.connect(self.toggle_pause)
        processing_controls.addWidget(self.pause_button)
        actions_layout.addLayout(processing_controls)
        clear_button = QPushButton("CLEAR DASHBOARD")
        clear_button.clicked.connect(self.clear_dashboard)
        clear_button.setMinimumHeight(42)
        actions_layout.addWidget(clear_button)
        content.addWidget(actions_card, 5)

        # Right card: batch progress and elapsed timer.
        progress_card = QFrame()
        progress_card.setObjectName("panel")
        progress_layout = QVBoxLayout(progress_card)
        progress_layout.setContentsMargins(16, 16, 16, 16)
        progress_layout.setSpacing(13)
        progress_title = QLabel("PROCESSING")
        progress_title.setObjectName("panelTitle")
        progress_layout.addWidget(progress_title)
        self.progress_percent = QLabel("0%")
        self.progress_percent.setAlignment(Qt.AlignCenter)
        self.progress_percent.setStyleSheet("font-size:32px;font-weight:800;color:#ffffff;")
        progress_layout.addWidget(self.progress_percent)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(13)
        progress_layout.addWidget(self.progress)
        self.status = QLabel("Ready to process")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color:#a8bad0;font-weight:600;")
        progress_layout.addWidget(self.status)
        progress_layout.addSpacing(12)
        timer_caption = QLabel("ELAPSED TIME")
        timer_caption.setObjectName("panelTitle")
        progress_layout.addWidget(timer_caption)
        self.elapsed_label = QLabel("00:00:00")
        self.elapsed_label.setStyleSheet("font-size:25px;font-weight:800;color:#ffffff;")
        progress_layout.addWidget(self.elapsed_label)
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.setInterval(250)
        self.elapsed_timer.timeout.connect(self.update_elapsed_time)
        self.batch_label = QLabel("Total: 0 photos")
        self.batch_label.setStyleSheet("color:#8ea6c2;")
        progress_layout.addWidget(self.batch_label)
        progress_layout.addStretch(1)
        self.start = QPushButton("▶  START PROCESSING")
        self.start.setObjectName("primary")
        self.start.setMinimumHeight(52)
        self.start.clicked.connect(self.start_processing)
        progress_layout.addWidget(self.start)
        self.white_bg_button = QPushButton("WHITE BG")
        self.white_bg_button.setMinimumHeight(48)
        self.white_bg_button.setToolTip(
            "Change only the photo background to pure white; keep original framing and appearance."
        )
        self.white_bg_button.clicked.connect(self.start_white_bg_processing)
        progress_layout.addWidget(self.white_bg_button)
        content.addWidget(progress_card, 3)
        page.addLayout(content, 1)

        # Activity log remains available below the dashboard.
        log_group = QGroupBox("▂▅▇  ACTIVITY / RESULTS")
        log_layout = QVBoxLayout(log_group)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(84)
        self.log.setPlaceholderText("Processing messages and saved-photo results will appear here.")
        log_layout.addWidget(self.log)
        page.addWidget(log_group)

        self.setStyleSheet("""
            QMainWindow, QWidget#root { background:#000000; color:#f5f5f5; font-family:"Segoe UI"; }
            QWidget { color:#f5f5f5; font-family:"Segoe UI"; font-size:10pt; }
            QFrame#panel {
                background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #101010,stop:0.45 #050505,stop:1 #0b0b0b);
                border:1px solid #555555; border-radius:18px;
            }
            QLabel#panelTitle { color:#f4f4f4; font-size:10pt; font-weight:800; letter-spacing:0.5px; }
            QLabel#photoPreview { background:#020202; border:1px dashed #b7b7b7; border-radius:12px; color:#eeeeee; font-size:12pt; }
            QPushButton {
                background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #242424,stop:0.5 #080808,stop:1 #171717);
                color:#f7f7f7; border:1px solid #777777; border-radius:13px;
                padding:10px 12px; min-height:20px; font-weight:650;
            }
            QPushButton:hover { background:#292929; border-color:#c8c8c8; }
            QPushButton:pressed { background:#050505; }
            QPushButton:disabled { color:#777777; background:#101010; border-color:#333333; }
            QPushButton#primary, QPushButton#navActive {
                background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #292929,stop:0.5 #080808,stop:1 #191919);
                border:1px solid #a0a0a0; color:#ffffff; font-weight:800;
            }
            QPushButton#primary:hover, QPushButton#navActive:hover { background:#303030; }
            QLineEdit, QTextEdit {
                background:#050505; color:#f5f5f5; border:1px solid #777777;
                border-radius:10px; padding:9px; selection-background-color:#555555;
            }
            QLineEdit:focus, QTextEdit:focus { border:1px solid #bdbdbd; }
            QProgressBar { background:#383838; border:0; border-radius:7px; }
            QProgressBar::chunk { background:#d8d8d8; border-radius:7px; }
            QCheckBox { spacing:7px; color:#f0f0f0; font-size:9pt; }
            QCheckBox::indicator { width:15px; height:15px; border:1px solid #b5b5b5; border-radius:3px; background:#080808; }
            QCheckBox::indicator:checked { background:#eeeeee; border:1px solid #ffffff; }
            QGroupBox {
                background:#080808; border:1px solid #555555; border-radius:15px;
                margin-top:12px; padding:12px; color:#f2f2f2; font-weight:800;
            }
            QGroupBox::title { subcontrol-origin:margin; left:14px; padding:0 6px; }
        """)

    def toggle_adjustments(self, checked):
        if checked:
            # Anchor the adjustment panel to the dashboard's right edge instead
            # of allowing Qt to centre it over the main window.
            panel_height = min(780, max(520, self.height() - 150))
            self.adjustments_dialog.resize(455, panel_height)
            top_right = self.mapToGlobal(QPoint(self.width(), 0))
            x = top_right.x() - self.adjustments_dialog.width() - 22
            y = top_right.y() + 150
            screen = self.screen()
            if screen is not None:
                available = screen.availableGeometry()
                x = max(available.left() + 10,
                        min(x, available.right() - self.adjustments_dialog.width() - 10))
                y = max(available.top() + 10,
                        min(y, available.bottom() - self.adjustments_dialog.height() - 10))
            self.adjustments_dialog.move(x, y)
            self.adjustments_dialog.show()
            self.adjustments_dialog.raise_()
            self.adjustments_dialog.activateWindow()
        else:
            self.adjustments_dialog.hide()

    def set_files(self, files):
        self.preview_timer.stop()
        self.preview_dirty = False
        self.files = list(dict.fromkeys(
            Path(f) for f in files
            if Path(f).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        ))
        self.preview_source_image = None
        self.preview_source_path = None
        count = len(self.files)
        self.selection_summary.setText(f"{count} PHOTOS SELECTED")
        self.batch_label.setText(f"Total: {count} photos")
        if self.files:
            self.update_preview()
        else:
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Choose photos to preview\n\n35 × 45 mm ID format")

    def schedule_preview_update(self):
        """Throttle preview rendering while keeping slider tracking responsive."""
        if self.files:
            self.preview_dirty = True
            if not self.preview_timer.isActive():
                self.preview_timer.start()

    def render_pending_preview(self):
        if self.preview_dirty:
            self.preview_dirty = False
            self.update_preview()
        else:
            self.preview_timer.stop()

    def update_preview(self):
        """Render a cached, downscaled preview of the first photo in the selected batch."""
        if not self.files:
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Choose photos to preview\n\n35 × 45 mm ID format")
            return
        try:
            current_path = self.files[0]
            if self.preview_source_path != current_path or self.preview_source_image is None:
                with Image.open(current_path) as opened:
                    source = ImageOps.exif_transpose(opened).convert("RGB")
                # Interactive preview uses a cached 1000px copy; batch output
                # continues to use the original full-resolution photo.
                source.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
                self.preview_source_image = source.copy()
                self.preview_source_path = current_path

            image = apply_photo_adjustments(
                self.preview_source_image.copy(), self.adjustments_dialog.values()
            )
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=88)
            pix = QPixmap()
            pix.loadFromData(buffer.getvalue(), "JPEG")
            if not pix.isNull():
                self.preview.setPixmap(pix.scaled(
                    self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                ))
                self.preview.setText("")
            else:
                self.preview.setPixmap(QPixmap())
                self.preview.setText("Preview unavailable")
        except Exception as exc:
            self.preview.setPixmap(QPixmap(str(self.files[0])).scaled(
                self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))
            self.preview.setText("")
            self.log.append(f"Adjustment preview unavailable: {exc}")

    def clear_dashboard(self):
        """Remove every selected source photo from the dashboard after processing."""
        if self.processing_active:
            QMessageBox.information(
                self, "Processing in progress",
                "Wait until processing finishes, then click CLEAR DASHBOARD."
            )
            return

        # Use the same selection-reset path as choosing an empty batch.
        self.preview_timer.stop()
        self.preview_dirty = False
        self.set_files([])
        self.files = []
        self.preview_source_image = None
        self.preview_source_path = None
        self.preview.clear()
        self.preview.setPixmap(QPixmap())
        self.preview.setText("Choose photos to preview\\n\\n35 × 45 mm ID format")
        self.preview.repaint()

        self.log.clear()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress_percent.setText("0%")
        self.status.setText("Ready to process")
        self.elapsed_timer.stop()
        self.processing_started = None
        self.elapsed_label.setText("00:00:00")
        self.batch_label.setText("Total: 0 photos")
        self.selection_summary.setText("0 PHOTOS SELECTED")
        self.start.setEnabled(True)
        self.white_bg_button.setEnabled(True)
        self.pause_button.setEnabled(False)
        self.pause_button.setText("Ⅱ  PAUSE")
        self.stop_button.setEnabled(False)
        self.is_paused = False
        self.clear_when_stopped = False

    def clear_selection(self):
        if self.thread is not None and self.thread.isRunning():
            # Cancel after the current photo finishes; do not leave a partial file.
            self.clear_when_stopped = True
            self.cancel_event.set()
            self.pause_event.set()
            self.pause_button.setEnabled(False)
            self.stop_button.setEnabled(False)
            self.start.setEnabled(False)
            self.status.setText("Stopping process and clearing dashboard…")
            self.set_files([])
            self.preview_source_image = None
            self.preview_source_path = None
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Choose photos to preview\n\n35 × 45 mm ID format")
            self.log.clear()
            self.progress.setMaximum(100)
            self.progress.setValue(0)
            self.progress_percent.setText("0%")
            self.selection_summary.setText("0 PHOTOS SELECTED")
            self.batch_label.setText("Total: 0 photos")
            self.elapsed_timer.stop()
            self.processing_started = None
            self.elapsed_label.setText("00:00:00")
            return
        self.set_files([])
        self.preview_source_image = None
        self.preview_source_path = None
        self.preview.setPixmap(QPixmap())
        self.preview.setText("Choose photos to preview\n\n35 × 45 mm ID format")
        self.log.clear()
        self.progress.setMaximum(100)
        self.progress.setValue(0)
        self.progress_percent.setText("0%")
        self.status.setText("Ready to process")
        self.elapsed_timer.stop()
        self.processing_started = None
        self.elapsed_label.setText("00:00:00")
        self.batch_label.setText("Total: 0 photos")
        self.selection_summary.setText("0 PHOTOS SELECTED")
        self.pause_button.setEnabled(False)
        self.pause_button.setText("Ⅱ  PAUSE")
        self.stop_button.setEnabled(False)
        self.is_paused = False
        self.clear_when_stopped = False

    def _launch_rename_workspace(self):
        """Launch the temporary rename workspace and show any startup error."""
        try:
            self.open_rename_register()
        except Exception as exc:
            import traceback
            details = traceback.format_exc()
            QMessageBox.critical(
                self,
                "RENAME could not open",
                "The RENAME workspace encountered an error while opening.\n\n"
                f"{type(exc).__name__}: {exc}\n\n"
                "Please send this message to support so the exact cause can be fixed."
            )
            print(details)

    def open_rename_register(self):
        """Open an in-app temporary entry grid; never creates or saves a file."""
        dialog = QDialog(self)
        dialog.setWindowTitle("E-PIX PRO — RENAME")
        dialog.setModal(False)
        dialog.resize(1050, 650)
        dialog.setMinimumSize(760, 480)
        # Use the native Windows title bar for minimize, maximize/restore, and close.
        # Do not draw duplicate in-page window-control buttons.
        dialog.setWindowFlags(
            Qt.Window
            | Qt.WindowMinimizeButtonHint
            | Qt.WindowMaximizeButtonHint
            | Qt.WindowCloseButtonHint
        )
        dialog.setStyleSheet("""
            QDialog { background:#000000; color:#ffffff; }
            QLabel { color:#ffffff; background:transparent; }
            QLineEdit {
                background-color:#000000; color:#ffffff;
                selection-background-color:#555555; selection-color:#ffffff;
                border:2px solid #ffffff; padding:6px;
                font-family:"Segoe UI"; font-size:14pt; font-weight:700;
            }
            QTableWidget {
                background:#000000; color:#ffffff; gridline-color:#333333;
                border:1px solid #555555; selection-background-color:#333333;
                selection-color:#ffffff; alternate-background-color:#080808;
            }
            QTableWidget::item { background:#000000; color:#ffffff; padding:6px; }
            QHeaderView::section {
                background:#000000; color:#ffffff; padding:10px;
                border:1px solid #444444; font-weight:700;
            }
            QScrollBar:vertical, QScrollBar:horizontal {
                background:#080808; width:12px; height:12px;
            }
            QPushButton {
                background:#080808; color:#ffffff; border:1px solid #666666;
                border-radius:8px; padding:9px 18px; font-weight:700;
            }
            QPushButton:hover { background:#202020; border-color:#ffffff; }
        """)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Full Excel-inspired ribbon, recoloured to E-PIX PRO black/white.
        ribbon = QTabWidget(dialog)
        ribbon.setDocumentMode(True)
        ribbon.setStyleSheet("""
            QTabWidget::pane { border:1px solid #343434; background:#050505; }
            QTabBar { background:#080808; }
            QTabBar::tab { background:#111111; color:#f2f2f2; padding:8px 15px;
                min-width:54px; border:1px solid #383838; margin-right:2px; }
            QTabBar::tab:selected { background:#292929; color:#ffffff; border-bottom:3px solid #ffffff; }
        """)
        layout.addWidget(ribbon)

        def add_ribbon_tab(name):
            page = QWidget()
            row = QHBoxLayout(page)
            row.setContentsMargins(7, 5, 7, 3)
            row.setSpacing(5)
            row.addStretch(1)
            ribbon.addTab(page, name)
            return row

        def add_group(row, caption):
            frame = QFrame()
            frame.setObjectName("RibbonGroup")
            frame.setStyleSheet("QFrame#RibbonGroup { background:#080808; border:1px solid #303030; border-radius:3px; }")
            outer = QVBoxLayout(frame)
            outer.setContentsMargins(5, 3, 5, 2)
            outer.setSpacing(1)
            tools = QHBoxLayout()
            tools.setContentsMargins(0, 0, 0, 0)
            tools.setSpacing(2)
            outer.addLayout(tools)
            title = QLabel(caption)
            title.setAlignment(Qt.AlignCenter)
            title.setStyleSheet("color:#aaaaaa; font-size:8pt; border:0;")
            outer.addWidget(title)
            row.insertWidget(row.count() - 1, frame)
            return tools

        def add_cmd(group, label, callback, symbol=""):
            button = QToolButton()
            # Keep the ribbon clean and legible: show only the symbol, with
            # the full command name available on hover.
            button.setText(symbol or "•")
            button.setToolButtonStyle(Qt.ToolButtonTextOnly)
            button.setToolTip(label.replace("\\n", " ").replace("\n", " "))
            button.setMinimumSize(38, 48)
            button.setMaximumWidth(48)
            button.setCursor(Qt.PointingHandCursor)
            button.setFocusPolicy(Qt.NoFocus)
            button.setStyleSheet("""
                QToolButton { background:transparent; color:#f2f2f2; border:1px solid transparent;
                    border-radius:3px; padding:2px 4px; font-size:8pt; font-weight:600; }
                QToolButton:hover { background:#292929; border:1px solid #777777; }
                QToolButton:pressed { background:#414141; }
            """)
            button.clicked.connect(callback)
            group.addWidget(button)
            return button

        def selected_items():
            indexes = table.selectedIndexes()
            if not indexes and table.currentIndex().isValid():
                indexes = [table.currentIndex()]
            return [table.item(index.row(), index.column()) for index in indexes
                    if table.item(index.row(), index.column()) is not None and index.column() > 0]

        def selected_cells():
            indexes = table.selectedIndexes()
            if not indexes and table.currentIndex().isValid():
                indexes = [table.currentIndex()]
            return [(index.row(), index.column()) for index in indexes if index.column() > 0]

        def edit_font(change):
            for item in selected_items():
                font = item.font()
                change(font)
                item.setFont(font)

        def set_alignment(alignment):
            for item in selected_items():
                item.setTextAlignment(alignment)

        def choose_font_colour():
            targets = selected_items()
            if not targets and table.currentIndex().isValid() and table.currentColumn() > 0:
                item = table.item(table.currentRow(), table.currentColumn())
                targets = [item] if item is not None else []
            if not targets:
                QMessageBox.information(dialog, "Font Colour", "Select one or more editable cells first.")
                return
            initial = targets[0].foreground().color()
            colour = QColorDialog.getColor(
                initial if initial.isValid() else QColor("#ffffff"),
                dialog, "Font Colour"
            )
            if colour.isValid():
                table.setUpdatesEnabled(False)
                for item in targets:
                    item.setForeground(colour)
                # Clear the selection overlay so the chosen text colour is visible
                # immediately rather than being masked by Qt's selected-text palette.
                table.clearSelection()
                table.setUpdatesEnabled(True)
                table.viewport().update()

        def choose_fill_colour():
            targets = selected_items()
            if not targets and table.currentIndex().isValid() and table.currentColumn() > 0:
                item = table.item(table.currentRow(), table.currentColumn())
                targets = [item] if item is not None else []
            if not targets:
                QMessageBox.information(dialog, "Fill Colour", "Select one or more editable cells first.")
                return
            initial = targets[0].background().color()
            colour = QColorDialog.getColor(
                initial if initial.isValid() else QColor("#000000"),
                dialog, "Fill Colour"
            )
            if colour.isValid():
                table.setUpdatesEnabled(False)
                for item in targets:
                    item.setBackground(colour)
                # Clear selection so the real cell fill is shown immediately.
                table.clearSelection()
                table.setUpdatesEnabled(True)
                table.viewport().update()

        def apply_number_format(kind):
            for item in selected_items():
                raw = item.text().strip().replace(",", "").replace("$", "").replace("%", "")
                try:
                    value = float(raw)
                except ValueError:
                    continue
                if kind == "Currency":
                    item.setText(f"USD {value:,.2f}")
                elif kind == "Percentage":
                    item.setText(f"{value * 100:g}%")
                elif kind in ("Comma Style", "Number"):
                    item.setText(f"{value:,.2f}")
                elif kind == "General":
                    item.setText(str(int(value)) if value.is_integer() else str(value))

        def insert_row():
            row = max(0, table.currentRow())
            table.insertRow(row)
            for col in range(table.columnCount()):
                table.setItem(row, col, QTableWidgetItem("" if col else str(row + 1)))
            for r in range(row + 1, table.rowCount()):
                if table.item(r, 0):
                    table.item(r, 0).setText(str(r + 1))

        def delete_rows():
            rows = sorted({r for r, _c in selected_cells()}, reverse=True)
            if not rows and table.currentRow() >= 0:
                rows = [table.currentRow()]
            for row in rows:
                table.removeRow(row)
            for r in range(table.rowCount()):
                if table.item(r, 0):
                    table.item(r, 0).setText(str(r + 1))

        def insert_column():
            col = max(1, table.currentColumn())
            table.insertColumn(col)
            table.setHorizontalHeaderItem(col, QTableWidgetItem("NEW COLUMN"))

        def delete_columns():
            for col in sorted({c for _r, c in selected_cells() if c > 0}, reverse=True):
                table.removeColumn(col)

        def key_action(key):
            table.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, key, Qt.ControlModifier))

        def autosum():
            col = table.currentColumn()
            if col <= 0:
                col = 1
            rows, numbers = [], []
            for r in range(table.rowCount()):
                item = table.item(r, col)
                if item:
                    try:
                        numbers.append(float(item.text().replace(",", "")))
                        rows.append(r)
                    except ValueError:
                        pass
            if not numbers:
                QMessageBox.information(dialog, "AutoSum", "No numeric values found in this column.")
                return
            target = min(table.rowCount() - 1, max(rows) + 1)
            table.setItem(target, col, QTableWidgetItem(f"{sum(numbers):g}"))
            table.setCurrentCell(target, col)

        def fill_down():
            cells = selected_cells()
            if len(cells) < 2:
                return
            first = table.item(*cells[0])
            if first:
                for row, col in cells[1:]:
                    table.item(row, col).setText(first.text())

        def clear_selected():
            for item in selected_items():
                item.setText("")

        def find_text():
            value, ok = QInputDialog.getText(dialog, "Find", "Find text:")
            if not ok or not value:
                return
            for row in range(table.rowCount()):
                for col in range(1, table.columnCount()):
                    item = table.item(row, col)
                    if item and value.casefold() in item.text().casefold():
                        table.setCurrentCell(row, col)
                        table.scrollToItem(item)
                        return
            QMessageBox.information(dialog, "Find", "No matching text was found.")

        def conditional_format():
            for row, col in selected_cells():
                item = table.item(row, col)
                if item:
                    try:
                        number = float(item.text().replace(",", ""))
                        item.setBackground(QColor("#263b26" if number >= 0 else "#4a2929"))
                    except ValueError:
                        item.setBackground(QColor("#292929"))

        def format_as_table():
            for row in range(table.rowCount()):
                for col in range(1, table.columnCount()):
                    item = table.item(row, col)
                    if item:
                        item.setBackground(QColor("#171717" if row % 2 else "#080808"))

        def cell_styles():
            for item in selected_items():
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setForeground(QColor("#ffffff"))
                item.setBackground(QColor("#252525"))

        def set_row_height():
            self._set_rename_row_height(table, dialog)

        def set_column_width():
            self._set_rename_column_width(table, dialog)

        def reset_format():
            self._reset_rename_format(table)

        def merge_center():
            QMessageBox.information(dialog, "Merge & Center", "Cell merging is not enabled in this temporary register.")

        def add_font_size(delta):
            edit_font(lambda font: font.setPointSize(max(7, min(36, font.pointSize() + delta))))

        def set_font_family(family):
            edit_font(lambda font: font.setFamily(family))

        # Excel-like top-level tabs.
        file_tab = add_ribbon_tab("File")
        file_group = add_group(file_tab, "Workbook")
        add_cmd(file_group, "Back", lambda: ribbon.setCurrentIndex(1), "←")
        add_cmd(file_group, "Close", dialog.close, "×")

        home = add_ribbon_tab("Home")
        clipboard = add_group(home, "Clipboard")
        add_cmd(clipboard, "Paste", lambda: key_action(Qt.Key_V), "▣")
        add_cmd(clipboard, "Cut", lambda: key_action(Qt.Key_X), "✂")
        add_cmd(clipboard, "Copy", lambda: key_action(Qt.Key_C), "▢")
        # Resolve the table only when the ribbon button is clicked;
        # the table is constructed later in this method.
        add_cmd(clipboard, "Undo", lambda: table.undo_edit(), "↶")
        add_cmd(clipboard, "Redo", lambda: table.redo_edit(), "↷")

        font_group = add_group(home, "Font")
        font_family = QComboBox()
        font_family.addItems(["Arial", "Aptos", "Aptos Narrow", "Calibri", "Cambria", "Consolas", "Segoe UI", "Times New Roman"])
        font_family.setCurrentText("Arial")
        font_family.setMinimumWidth(112)
        font_family.currentTextChanged.connect(set_font_family)
        font_group.addWidget(font_family)
        font_size = QComboBox()
        font_size.addItems(["8", "9", "10", "11", "12", "14", "16", "18", "20", "24", "28", "36"])
        font_size.setCurrentText("13")
        font_size.setFixedWidth(52)
        font_size.currentTextChanged.connect(lambda value: edit_font(lambda font: font.setPointSize(int(value))))
        font_group.addWidget(font_size)
        add_cmd(font_group, "Increase", lambda: add_font_size(1), "A↑")
        add_cmd(font_group, "Decrease", lambda: add_font_size(-1), "A↓")
        add_cmd(font_group, "Bold", lambda: edit_font(lambda font: font.setBold(not font.bold())), "B")
        add_cmd(font_group, "Italic", lambda: edit_font(lambda font: font.setItalic(not font.italic())), "I")
        add_cmd(font_group, "Underline", lambda: edit_font(lambda font: font.setUnderline(not font.underline())), "U")
        add_cmd(font_group, "Borders", lambda: [item.setData(Qt.UserRole, "border") for item in selected_items()], "▦")
        add_cmd(font_group, "Fill Colour", choose_fill_colour, "🪣")
        add_cmd(font_group, "Font Colour", choose_font_colour, "A̲")

        alignment_group = add_group(home, "Alignment")
        add_cmd(alignment_group, "Top", lambda: set_alignment(Qt.AlignTop | Qt.AlignHCenter), "↑")
        add_cmd(alignment_group, "Middle", lambda: set_alignment(Qt.AlignVCenter | Qt.AlignHCenter), "↕")
        add_cmd(alignment_group, "Bottom", lambda: set_alignment(Qt.AlignBottom | Qt.AlignHCenter), "↓")
        add_cmd(alignment_group, "Left", lambda: set_alignment(Qt.AlignLeft | Qt.AlignVCenter), "≡")
        add_cmd(alignment_group, "Center", lambda: set_alignment(Qt.AlignCenter), "☰")
        add_cmd(alignment_group, "Right", lambda: set_alignment(Qt.AlignRight | Qt.AlignVCenter), "≡")
        add_cmd(alignment_group, "Wrap Text", lambda: table.setWordWrap(not table.wordWrap()), "↵")
        add_cmd(alignment_group, "Merge & Center", merge_center, "▣")

        number_group = add_group(home, "Number")
        number_format = QComboBox()
        number_format.addItems(["General", "Number", "Currency", "Percentage", "Comma Style"])
        number_format.setMinimumWidth(105)
        number_format.currentTextChanged.connect(apply_number_format)
        number_group.addWidget(number_format)
        add_cmd(number_group, "Currency", lambda: apply_number_format("Currency"), "$")
        add_cmd(number_group, "Percent", lambda: apply_number_format("Percentage"), "%")
        add_cmd(number_group, "Comma", lambda: apply_number_format("Comma Style"), ",")
        add_cmd(number_group, "Add Decimal", lambda: apply_number_format("Number"), ".0↑")
        add_cmd(number_group, "Remove Decimal", lambda: apply_number_format("General"), ".0↓")

        # Move the remaining command groups to their own ribbon tab so
        # Home never overlaps or truncates controls on smaller screens.
        more = add_ribbon_tab("More")
        styles_group = add_group(more, "Styles")
        add_cmd(styles_group, "Conditional Formatting", conditional_format, "▥")
        add_cmd(styles_group, "Format as Table", format_as_table, "▦")
        add_cmd(styles_group, "Cell Styles", cell_styles, "Aa")

        cells_group = add_group(more, "Cells")
        add_cmd(cells_group, "Insert", insert_row, "＋")
        add_cmd(cells_group, "Delete", delete_rows, "－")
        add_cmd(cells_group, "Format", set_row_height, "↕")

        editing_group = add_group(more, "Editing")
        add_cmd(editing_group, "AutoSum", autosum, "Σ")
        add_cmd(editing_group, "Fill", fill_down, "↓")
        add_cmd(editing_group, "Clear", clear_selected, "×")
        add_cmd(editing_group, "Sort & Filter", lambda: self._filter_rename_rows(table, dialog), "▽")
        add_cmd(editing_group, "Find & Select", find_text, "⌕")

        insert = add_ribbon_tab("Insert")
        insert_group = add_group(insert, "Tables & Cells")
        add_cmd(insert_group, "Insert Rows", insert_row, "＋")
        add_cmd(insert_group, "Insert Columns", insert_column, "▥")
        add_cmd(insert_group, "Add 50 Rows", lambda: self._add_rename_rows(table, 50), "▤")

        draw = add_ribbon_tab("Draw")
        draw_group = add_group(draw, "Markup")
        add_cmd(draw_group, "Pen Colour", choose_font_colour, "✎")
        add_cmd(draw_group, "Highlight", choose_fill_colour, "▰")

        page_layout = add_ribbon_tab("Page Layout")
        page_group = add_group(page_layout, "Cell Layout")
        add_cmd(page_group, "Row Height", set_row_height, "↕")
        add_cmd(page_group, "Column Width", set_column_width, "↔")
        add_cmd(page_group, "Default Format", reset_format, "Aa")

        formulas = add_ribbon_tab("Formulas")
        formula_group = add_group(formulas, "Functions")
        add_cmd(formula_group, "AutoSum", autosum, "Σ")
        add_cmd(formula_group, "Insert Sum", autosum, "ƒx")

        data_tab = add_ribbon_tab("Data")
        sort_group = add_group(data_tab, "Sort & Filter")
        add_cmd(sort_group, "Sort A–Z", lambda: table.sortItems(max(1, table.currentColumn()), Qt.AscendingOrder), "A↓Z")
        add_cmd(sort_group, "Sort Z–A", lambda: table.sortItems(max(1, table.currentColumn()), Qt.DescendingOrder), "Z↓A")
        add_cmd(sort_group, "Filter", lambda: self._filter_rename_rows(table, dialog), "▽")
        add_cmd(sort_group, "Clear Filter", lambda: [table.setRowHidden(row, False) for row in range(table.rowCount())], "×")
        add_cmd(sort_group, "Remove Dups", lambda: self._remove_rename_duplicates(table), "≠")

        review = add_ribbon_tab("Review")
        review_group = add_group(review, "Review")
        add_cmd(review_group, "Clear Entries", lambda: self._clear_rename_entries(table), "×")
        add_cmd(review_group, "Find", find_text, "⌕")

        view = add_ribbon_tab("View")
        view_group = add_group(view, "Workbook Views")
        add_cmd(view_group, "Zoom +", lambda: table.setFont(QFont(table.font().family(), min(24, table.font().pointSize() + 1))), "＋")
        add_cmd(view_group, "Zoom –", lambda: table.setFont(QFont(table.font().family(), max(8, table.font().pointSize() - 1))), "－")
        add_cmd(view_group, "Gridlines", lambda: table.setShowGrid(not table.showGrid()), "▦")
        add_cmd(view_group, "Auto Fit", lambda: table.resizeColumnsToContents(), "↔")
        add_cmd(view_group, "Freeze Header", lambda: table.horizontalHeader().setVisible(True), "▤")

        help_tab = add_ribbon_tab("Help")
        help_group = add_group(help_tab, "Help")
        add_cmd(help_group, "Keyboard Help", lambda: QMessageBox.information(
            dialog, "Keyboard shortcuts",
            "Ctrl+C: Copy    Ctrl+X: Cut    Ctrl+V: Paste\n"
            "Ctrl+A: Select all    Delete: Clear selected cells\n"
            "Arrow keys: Move between cells    Enter: Confirm edit"
        ), "?")

        acrobat = add_ribbon_tab("Acrobat")
        acrobat_group = add_group(acrobat, "PDF")
        add_cmd(acrobat_group, "PDF Export", lambda: QMessageBox.information(
            dialog, "PDF Export", "PDF export is not part of this temporary working sheet."
        ), "PDF")

        table = RenameTableWidget(200, 4, dialog)
        # Avoid thousands of full-table undo snapshots and repaints while the
        # initial 200 x 4 grid is being populated. Undo starts after setup.
        table.setUpdatesEnabled(False)
        table.blockSignals(True)
        table.setHorizontalHeaderLabels(
            ["SL", "BADGE", "PASSPORT NO.", "PHOTO NUMBER"]
        )
        table.setAlternatingRowColors(False)
        table.setShowGrid(True)
        table.setTextElideMode(Qt.ElideNone)
        table.setSelectionBehavior(QTableWidget.SelectItems)
        table.setSelectionMode(QTableWidget.ExtendedSelection)
        visible_text_delegate = VisibleTextDelegate(table)
        for editable_column in (1, 2, 3):
            table.setItemDelegateForColumn(editable_column, visible_text_delegate)
        table.setEditTriggers(
            QTableWidget.DoubleClicked
            | QTableWidget.SelectedClicked
            | QTableWidget.EditKeyPressed
            | QTableWidget.AnyKeyPressed
        )
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        table.verticalHeader().setDefaultSectionSize(30)
        table.setStyleSheet(table.styleSheet() + """
            QTableWidget::item:selected {
                border:1px solid #777777;
            }
            QTableWidget QLineEdit {
                background:transparent; color:#ffffff;
                selection-background-color:#555555; selection-color:#ffffff;
                border:0; outline:0; padding:0 4px;
                font-family:Arial; font-size:14pt; font-weight:400;
            }
        """)
        table.setFont(QFont("Segoe UI", 13, QFont.DemiBold))
        table.setWordWrap(False)
        table.setHorizontalScrollMode(QTableWidget.ScrollPerPixel)
        table.setVerticalScrollMode(QTableWidget.ScrollPerPixel)

        for row in range(200):
            serial = QTableWidgetItem(str(row + 1))
            serial.setTextAlignment(Qt.AlignCenter)
            serial.setFlags(serial.flags() & ~Qt.ItemIsEditable)
            table.setItem(row, 0, serial)
            for col in range(1, 4):
                entry = QTableWidgetItem("")
                entry.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                table.setItem(row, col, entry)
        table.blockSignals(False)
        table.initialize_undo_history()
        table.setUpdatesEnabled(True)

        layout.addWidget(table, 1)

        controls = QHBoxLayout()
        add_rows_button = QPushButton("＋  ADD 50 ROWS")
        clear_button = QPushButton("CLEAR ENTRIES")
        add_rows_button.clicked.connect(
            lambda: self._add_rename_rows(table, 50)
        )
        clear_button.clicked.connect(
            lambda: self._clear_rename_entries(table)
        )
        controls.addWidget(add_rows_button)
        controls.addWidget(clear_button)
        controls.addStretch(1)

        # Placeholder START button only. Its action will be defined later.
        start_button = QPushButton("START")
        start_button.setMinimumSize(190, 48)
        start_button.setObjectName("badgeRenameStartButton")
        start_button.setCursor(Qt.PointingHandCursor)
        start_button.setStyleSheet("""
            QPushButton {
                background:#080808;
                color:#ffffff;
                border:2px solid #555555;
                border-radius:6px;
                padding:8px 24px;
                font-size:13pt;
                font-weight:800;
            }
            QPushButton:hover { background:#202020; border-color:#888888; }
            QPushButton:pressed { background:#303030; }
        """)
        controls.addWidget(start_button, 0, Qt.AlignRight)
        start_button.clicked.connect(lambda checked=False, t=table, d=dialog: self._handle_badge_rename_start(t, d))
        layout.addLayout(controls)

        self.rename_dialog = dialog
        dialog.show()

    def _handle_badge_rename_start(self, table, dialog):
        """Guard the START click so startup errors are always visible to the user."""
        try:
            self.log.append("RENAME START button clicked.")
            self._start_badge_rename(table, dialog)
        except Exception as exc:
            import traceback
            details = traceback.format_exc()
            self.rename_active = False
            self.elapsed_timer.stop()
            self.status.setText("RENAME could not start — see error message")
            self.log.append(f"RENAME startup error: {type(exc).__name__}: {exc}")
            QMessageBox.critical(
                dialog, "RENAME could not start",
                f"{type(exc).__name__}: {exc}\\n\\n"
                "No files were processed. Please check the selected files and Output Folder."
            )
            print(details)

    def _start_badge_rename(self, table, dialog):
        """Start document OCR/rotation/renaming on a worker thread, only on START."""
        if self.rename_thread is not None and self.rename_thread.isRunning():
            QMessageBox.information(dialog, "RENAME in progress", "The current RENAME batch is still running.")
            return
        if not self.files:
            QMessageBox.warning(dialog, "No uploaded files", "Choose the document/photo files on the main dashboard first.")
            return
        output_dir = self.output.text().strip()
        if not output_dir:
            QMessageBox.warning(dialog, "Output Folder required", "Choose an Output Folder on the main dashboard first.")
            return
        rows = []
        for row in range(table.rowCount()):
            values = []
            for col in (1, 2, 3):
                item = table.item(row, col)
                values.append(item.text().strip() if item else "")
            if any(values):
                rows.append(tuple(values))
        if not rows:
            QMessageBox.warning(dialog, "Spreadsheet is empty", "Enter at least one complete row before clicking START.")
            return

        self.log.append("Starting new RENAME batch…")
        self.log.append("RENAME started — identifying documents and matching photo filenames…")
        self.status.setText("RENAME is processing in the background…")
        self.progress.setValue(0)
        self.progress_percent.setText("0%")
        self.processing_started = time.perf_counter()
        self.elapsed_label.setText("00:00:00")
        self.elapsed_timer.start()
        self.rename_active = True

        start_button = dialog.findChild(QPushButton, "badgeRenameStartButton")
        if start_button:
            start_button.setEnabled(False)
            start_button.setText("PROCESSING…")

        self.rename_thread = QThread(self)
        self.rename_worker = BadgeRenameWorker(self.files, output_dir, rows)
        self.rename_worker.moveToThread(self.rename_thread)
        self.rename_thread.started.connect(self.rename_worker.run)
        self.rename_worker.progress.connect(self.on_badge_rename_progress)
        self.rename_worker.output.connect(self.on_badge_rename_output)
        self.rename_worker.done.connect(self.on_badge_rename_done)
        self.rename_worker.failed.connect(self.on_badge_rename_failed)
        self.rename_worker.done.connect(self.rename_thread.quit)
        self.rename_worker.failed.connect(self.rename_thread.quit)
        self.rename_thread.finished.connect(self.rename_worker.deleteLater)
        self.rename_thread.finished.connect(self.rename_thread.deleteLater)
        self.rename_thread.start()

    def on_badge_rename_progress(self, current, total, filename):
        percent = int((current / max(1, total)) * 85)
        self.progress.setValue(percent)
        self.progress_percent.setText(f"{percent}%")
        self.status.setText(f"Checking document {current} of {total}: {filename}")
        self.update_elapsed_time()
        self.log.append(f"Checking: {filename}")

    def on_badge_rename_output(self, filename, full_path):
        # Keep the dashboard uncluttered; list every saved file in the activity
        # feed and let the existing View Result button open the output folder.
        self.log.append(f"Saved RENAME output: {filename}")

    def on_badge_rename_done(self, result):
        dialog = self.rename_dialog
        start_button = dialog.findChild(QPushButton, "badgeRenameStartButton") if dialog else None
        self.rename_active = False
        self.elapsed_timer.stop()
        self.update_elapsed_time()
        if start_button:
            start_button.setEnabled(True)
            start_button.setText("START")
        self.progress.setValue(100)
        self.progress_percent.setText("100%")
        self.status.setText(f"RENAME completed • {len(result.get('saved', []))} outputs saved")
        self.batch_label.setText(f"RENAME: {len(result.get('saved', []))} outputs • {result.get('review_count', 0)} for review")
        summary = [f"People in spreadsheet: {result['people']}",
                   f"Documents saved: {len(result['saved'])}"]
        if result["missing"]:
            summary.append("\nMISSING REQUIRED DOCUMENTS:")
            summary.extend(result["missing"])
        if result["review_count"]:
            summary.append(f"\nManual review required: {result['review_count']} file(s)")
        if result["errors"]:
            summary.append("\nPROCESSING ERRORS:")
            summary.extend(result["errors"])
        if result["review_folder"]:
            summary.append(f"\nReview files: {result['review_folder']}")
        QMessageBox.information(dialog, "RENAME completed", "\n".join(summary))

    def on_badge_rename_failed(self, message):
        dialog = self.rename_dialog
        start_button = dialog.findChild(QPushButton, "badgeRenameStartButton") if dialog else None
        self.rename_active = False
        self.elapsed_timer.stop()
        self.update_elapsed_time()
        if start_button:
            start_button.setEnabled(True)
            start_button.setText("START")
        self.status.setText("RENAME failed — see error message")
        self.log.append("RENAME failed: " + message)
        QMessageBox.critical(dialog, "RENAME failed", message)

    def _filter_rename_rows(self, table, parent):
        value, ok = QInputDialog.getText(parent, "Filter rows", "Show rows containing:")
        if not ok:
            return
        needle = value.casefold().strip()
        for row in range(table.rowCount()):
            row_text = " ".join(
                table.item(row, col).text() if table.item(row, col) else ""
                for col in range(1, table.columnCount())
            ).casefold()
            table.setRowHidden(row, bool(needle) and needle not in row_text)

    def _remove_rename_duplicates(self, table):
        seen = set()
        for row in range(table.rowCount()):
            values = tuple(
                table.item(row, col).text().strip().casefold()
                if table.item(row, col) else ""
                for col in range(1, min(table.columnCount(), 4))
            )
            if not any(values):
                continue
            if values in seen:
                table.setRowHidden(row, True)
            else:
                seen.add(values)

    def _set_rename_row_height(self, table, parent):
        value, ok = QInputDialog.getInt(parent, "Row height", "Height in pixels:", table.verticalHeader().defaultSectionSize(), 18, 120)
        if ok:
            table.verticalHeader().setDefaultSectionSize(value)

    def _set_rename_column_width(self, table, parent):
        col = max(1, table.currentColumn())
        value, ok = QInputDialog.getInt(parent, "Column width", "Width in pixels:", table.columnWidth(col), 40, 1200)
        if ok:
            table.horizontalHeader().setSectionResizeMode(col, QHeaderView.Interactive)
            table.setColumnWidth(col, value)

    def _reset_rename_format(self, table):
        table.setFont(QFont("Segoe UI", 13, QFont.DemiBold))
        table.verticalHeader().setDefaultSectionSize(30)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for col in range(1, table.columnCount()):
            table.horizontalHeader().setSectionResizeMode(col, QHeaderView.Stretch)
        for row in range(table.rowCount()):
            table.setRowHidden(row, False)
            for col in range(1, table.columnCount()):
                item = table.item(row, col)
                if item:
                    item.setForeground(Qt.white)
                    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)

    def _add_rename_rows(self, table, count=50):
        """Append blank rows to the temporary in-memory rename grid."""
        first = table.rowCount()
        table.setRowCount(first + count)
        for row in range(first, first + count):
            serial = QTableWidgetItem(str(row + 1))
            serial.setTextAlignment(Qt.AlignCenter)
            serial.setFlags(serial.flags() & ~Qt.ItemIsEditable)
            table.setItem(row, 0, serial)
            for col in range(1, 4):
                entry = QTableWidgetItem("")
                entry.setTextAlignment(Qt.AlignCenter)
                table.setItem(row, col, entry)

    def _clear_rename_entries(self, table):
        """Clear manually entered cells without changing serial numbers."""
        for row in range(table.rowCount()):
            for col in range(1, 4):
                item = table.item(row, col)
                if item is not None:
                    item.setText("")

    def choose_single(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "Choose photo", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"
        )
        if f:
            self.set_files([f])

    def choose_multiple(self):
        fs, _ = QFileDialog.getOpenFileNames(
            self, "Choose multiple photos", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"
        )
        if fs:
            self.set_files(fs)

    def choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Choose photo folder")
        if d:
            self.set_files([p for p in Path(d).iterdir() if p.is_file()])

    def choose_output(self):
        d = QFileDialog.getExistingDirectory(self, "Choose output folder", self.output.text())
        if d:
            self.output.setText(d)
            if self.default_output_checkbox.isChecked():
                self.settings.setValue("default_output", d)
                self.settings.setValue("default_output_enabled", True)

    def set_default_output_enabled(self, enabled):
        """Persist the chosen destination when the default checkbox is enabled."""
        self.settings.setValue("default_output_enabled", bool(enabled))
        if enabled:
            self.settings.setValue("default_output", self.output.text().strip())
        self.settings.sync()

    def open_output_folder(self):
        folder = Path(self.output.text()).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def show_about(self):
        QMessageBox.about(
            self, "About E-PIX PRO",
            "E-PIX PRO\nPassport and ID photo studio.\n35 × 45 mm output."
        )

    def toggle_pause(self):
        if self.thread is None or not self.thread.isRunning() or self.cancel_event is None:
            return
        if self.is_paused:
            self.pause_event.set()
            self.is_paused = False
            self.pause_button.setText("Ⅱ  PAUSE")
            self.status.setText("Resuming photo processing…")
            self.elapsed_timer.start()
        else:
            self.pause_event.clear()
            self.is_paused = True
            self.pause_button.setText("▶  RESUME")
            self.status.setText("Paused — press Resume to continue")
            self.elapsed_timer.stop()

    def stop_processing(self):
        """Request a safe batch stop without interrupting the photo in flight."""
        if (self.thread is None or not self.thread.isRunning()
                or self.cancel_event is None):
            return
        self.cancel_event.set()
        # Release a paused worker so it can observe the cancellation request.
        if self.pause_event is not None:
            self.pause_event.set()
        self.is_paused = False
        self.stop_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.pause_button.setText("Ⅱ  PAUSE")
        self.status.setText("Stopping after the current photo finishes safely…")

    def start_processing(self):
        self._start_processing("passport")

    def start_white_bg_processing(self):
        self._start_processing("white_bg")

    def _start_processing(self, mode="passport"):
        if not self.files:
            QMessageBox.warning(self, "No photos", "Choose one or more photos first.")
            return
        self.start.setEnabled(False)
        self.white_bg_button.setEnabled(False)
        self.processing_active = True
        self.pause_event = threading.Event()
        self.pause_event.set()
        self.cancel_event = threading.Event()
        self.is_paused = False
        self.clear_when_stopped = False
        self.pause_button.setEnabled(True)
        self.pause_button.setText("Ⅱ  PAUSE")
        self.stop_button.setEnabled(True)
        self.progress.setMaximum(100)
        self.progress.setValue(0)
        self.progress_percent.setText("0%")
        self.log.clear()
        self.processing_started = time.perf_counter()
        self.elapsed_label.setText("00:00:00")
        self.elapsed_timer.start()
        self.status.setText(
            "Starting white-background processing…" if mode == "white_bg"
            else "Starting portrait processing…"
        )
        self.thread = QThread()
        self.worker = Worker(
            self.files, Path(self.output.text()).expanduser(),
            self.adjustments_dialog.values(), self.pause_event, self.cancel_event,
            mode=mode
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.done.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()


    def show_secret_seal(self):
        try:
            popup = SecretSealDialog(self)
            self._secret_seal_popup = popup
            popup.show_centered()
        except Exception as seal_error:
            print(f"Warning: E-PIX PRO secret seal could not be opened: {seal_error}")

    def update_elapsed_time(self):
        if self.processing_started is None:
            return
        seconds = int(time.perf_counter() - self.processing_started)
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.elapsed_label.setText(f"{hours:02d}:{minutes:02d}:{seconds:02d}")

    def on_progress(self, current, total, message):
        percent = int((current / max(1, total)) * 100)
        self.progress.setMaximum(100)
        self.progress.setValue(max(0, min(100, percent)))
        self.progress_percent.setText(f"{percent}%")
        self.status.setText(message)
        # Keep the activity panel readable: log milestones, not every AI tile.
        if message.startswith(("Saved ", "FAILED:", "Loading offline")):
            self.log.append(message)

    def on_done(self, ok, errors):
        self.processing_active = False
        self.elapsed_timer.stop()
        if self.clear_when_stopped:
            self.start.setEnabled(True)
            self.white_bg_button.setEnabled(True)
            self.pause_button.setEnabled(False)
            self.pause_button.setText("Ⅱ  PAUSE")
            self.stop_button.setEnabled(False)
            self.status.setText("Ready to process")
            self.progress.setValue(0)
            self.progress_percent.setText("0%")
            self.elapsed_label.setText("00:00:00")
            self.batch_label.setText("Total: 0 photos")
            self.selection_summary.setText("0 PHOTOS SELECTED")
            self.log.clear()
            self.clear_when_stopped = False
            self.processing_started = None
            return
        self.update_elapsed_time()
        self.start.setEnabled(True)
        self.white_bg_button.setEnabled(True)
        self.pause_button.setEnabled(False)
        self.pause_button.setText("Ⅱ  PAUSE")
        self.stop_button.setEnabled(False)
        self.is_paused = False
        if self.cancel_event is not None and self.cancel_event.is_set():
            self.status.setText(f"Stopped • {ok} successful • {errors} failed")
            self.log.append(f"Stopped by user: {ok} photos saved, {errors} failed.")
            self.batch_label.setText(f"Stopped: {ok} photos • Failed: {errors}")
            return
        self.status.setText(f"Finished • {ok} successful • {errors} failed")
        self.log.append(f"Finished: {ok} successful, {errors} failed.")
        self.batch_label.setText(f"Completed: {ok} photos • Failed: {errors}")

    def on_failed(self, message):
        self.processing_active = False
        self.elapsed_timer.stop()
        if self.clear_when_stopped:
            self.start.setEnabled(True)
            self.white_bg_button.setEnabled(True)
            self.pause_button.setEnabled(False)
            self.pause_button.setText("Ⅱ  PAUSE")
            self.stop_button.setEnabled(False)
            self.clear_when_stopped = False
            self.processing_started = None
            self.status.setText("Ready to process")
            self.log.clear()
            return
        self.update_elapsed_time()
        self.start.setEnabled(True)
        self.white_bg_button.setEnabled(True)
        self.pause_button.setEnabled(False)
        self.pause_button.setText("Ⅱ  PAUSE")
        self.stop_button.setEnabled(False)
        self.status.setText("Processing could not start.")
        self.log.append(message)
        QMessageBox.critical(
            self, "Processing error",
            "Photo processing could not start. Check the activity log for details."
        )

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec())
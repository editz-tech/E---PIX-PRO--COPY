from pathlib import Path
from PyInstaller.utils.hooks import collect_all

datas = [
    ("models/u2net.onnx", "models"),
    ("assets/epix_logo.png.b64", "assets"),
    ("assets/epix_icon.png.b64", "assets"),
    ("assets/secret_seal.png.b64", "assets"),
]
# Bundle the native offline OCR engine, DLLs and English traineddata.
ocr_root = Path("vendor/tesseract")
if not (ocr_root / "tesseract.exe").is_file():
    raise FileNotFoundError("Bundled Tesseract executable is missing; run the build workflow OCR setup step.")
for item in ocr_root.rglob("*"):
    if item.is_file():
        destination = Path("tesseract") / item.relative_to(ocr_root).parent
        datas.append((str(item), str(destination)))

binaries = []
hiddenimports = []
for package in ("onnxruntime", "PIL", "numpy", "cv2", "mediapipe", "pytesseract"):
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    ["app.py"], pathex=[], binaries=binaries, datas=datas,
    hiddenimports=hiddenimports, hookspath=[], hooksconfig=[],
    runtime_hooks=[], excludes=["rembg", "pymatting", "numba"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="E-PIX PRO",
    debug=False, bootloader_ignore_signals=False, strip=False,
    upx=False, console=False, icon="assets/epix_icon.ico",
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="E-PIX PRO")

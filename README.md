# E-PIX PRO

Windows passport and ID photo studio with local portrait processing.

## Processing mode

E-PIX PRO's portrait alignment and background-segmentation workflow runs locally using the bundled ONNX segmentation model and MediaPipe face/pose landmarks. Photo processing does not require an internet connection or a cloud API key.

- Original input files are not overwritten.
- The local workflow performs geometric alignment, confidence-thresholded background removal, white-background compositing and 35 × 45 mm output framing.
- The foreground mask suppresses low-confidence grey cast-shadow pixels around the subject boundary (including common ear/neck halo areas) while retaining a soft edge for hair. Natural facial and under-chin lighting is not erased.

### Face preservation limitation

The local alignment stage uses the eye line to correct head roll first, then independently measures the two shoulder landmarks and applies smooth lower-body corrections below the jaw. The face is not locally warped by the shoulder correction. The whole-image roll rotation and final print resize do resample facial pixels, so byte-for-byte pixel identity is not guaranteed. Review every output before official use.

The offline background-removal model segments the existing subject. It does not generate missing shoulders or invent new clothing. Shoulder leveling is selective: portraits with a detected shoulder-line deviation below 2 degrees are left unchanged, while clearly uneven shoulders are corrected using a smooth lower-body warp that does not locally reshape the face. The supplied shoulder reference is treated as a geometric guide for balanced, front-facing shoulder placement; it is not pasted into the output, so the original input shirt colour, fabric and texture remain the source. When shoulder landmarks are missing or unreliable, the app flags the photo for manual review instead of changing an already-good shoulder. Framing includes the upper shoulders and chest, and uncertain or residual shoulder alignment is flagged for manual review. This version does not contain a generative body/clothing inpainting model: it cannot reliably invent genuinely missing shoulders, chest, or shirt fabric. If a source photo is genuinely side-facing (yaw), has an occluded shoulder, or lacks enough body pixels, the workflow cannot create a reliable frontal face or realistic missing clothing. Such cases must be reviewed or retaken rather than silently fabricated.

## Build

Install dependencies from `requirements.txt`. Package `app.py` and the `models/u2net.onnx` asset with the Windows application.

## Portable Windows distribution and download safety

The GitHub Actions portable workflow performs these checks before publishing an artifact:

- Confirms that the application executable and bundled background-segmentation ONNX model exist.
- Creates the portable ZIP and extracts it again to verify that the expected files are present.
- Runs Microsoft Defender signature updates and custom scans against the build folder and ZIP. Publication stops if Defender reports a new detection or the scan tools are unavailable.
- Publishes a SHA-256 checksum file and a build manifest containing the source commit, executable hash, ZIP hash, Authenticode status and scan result.
- Generates a GitHub artifact provenance attestation for the portable ZIP, linking the package to the repository source and Actions build.

### Important: this build is unsigned

This project currently has no trusted Windows code-signing certificate. The executable is therefore expected to report as unsigned. Microsoft Defender reporting no detections is useful build hygiene, but it is not a malware-free guarantee and does not establish a publisher reputation. Chrome Safe Browsing and Windows SmartScreen make their own reputation and threat decisions; a checksum does not override those decisions. The workflow cannot guarantee that a browser will allow the download.

Do not disable Chrome Safe Browsing, Microsoft Defender, SmartScreen or other security controls to install this application. If a download is blocked, stop and review the warning rather than trying to bypass it. A trusted code-signing certificate and a consistent release history are the appropriate longer-term route to publisher reputation, but signing alone does not guarantee that every security product will immediately trust a new release.

### Verify a downloaded portable ZIP

Keep `E-PIX-PRO-Portable.zip` and `SHA256SUMS.txt` together. In PowerShell, run:

```powershell
(Get-FileHash .\E-PIX-PRO-Portable.zip -Algorithm SHA256).Hash
Get-Content .\SHA256SUMS.txt
```

The hash printed by the first command must exactly match the 64-character hash in `SHA256SUMS.txt`. This confirms that the ZIP matches the checksum published in the same GitHub Actions artifact; it does not prove that the application is safe or signed. For stronger provenance, compare the build manifest's source commit with the repository commit used for the workflow run.

If GitHub CLI is installed, verify the build provenance from the repository root or from any folder containing the downloaded ZIP:

```powershell
gh attestation verify .\E-PIX-PRO-Portable.zip --repo editz-tech/E---PIX-PRO
```

A successful attestation confirms the recorded GitHub Actions build provenance for that ZIP. It is not a malware scan and does not override Chrome Safe Browsing or Windows SmartScreen decisions.

## Windows installer distribution

The `.github/workflows/build-windows.yml` workflow creates an x64 Inno Setup installer. It installs E-PIX PRO under Program Files, creates a Start Menu shortcut, offers an optional desktop shortcut, and registers a normal uninstaller. The installer bundles the local background-segmentation ONNX model.

Before publishing, the workflow validates the executable and model, compiles the installer, checks that the installer output exists and is a plausible size, scans the application folder and installer with Microsoft Defender, and publishes a SHA-256 checksum plus a build manifest. The GitHub Actions artifact is named `E-PIX-PRO-Windows-Installer` and contains `E-PIX-PRO-Setup.exe`, `SHA256SUMS.txt`, and `BUILD-MANIFEST.json`.

The installer is not digitally signed because this project does not have a trusted Windows code-signing certificate. Chrome Safe Browsing and Windows SmartScreen may still warn or block the download. A clean Defender scan and matching checksum do not guarantee safety or publisher reputation. Do not disable security controls to install it. Download only from the repository's GitHub Actions artifact for a successful workflow run, and verify the SHA-256 value before use.

The portable ZIP remains available separately from the `Build E-PIX PRO portable version` workflow.

# Live Text-Object Scanner

Detects text-bearing objects (ID cards, Aadhaar/PAN cards, passports,
driving licenses, books, notebooks, documents, phone screens) live from
your webcam, ignoring everything else in the background — then crops,
cleans up, and OCRs only the detected region using Groq's vision model.

## How it works

```
Webcam
  │
  ▼
YOLOE-26 (open-vocabulary detector)     <- detects ONLY your target classes
  │                                         (config.TARGET_CLASSES) — no
  │                                         training data needed
  ▼
Track + pick sharpest frame              <- handles motion blur while the
  │                                         object is moving past camera
  ▼
Crop + optional deskew                   <- straightens rectangular cards
  │
  ▼
Denoise + contrast + sharpen
  │
  ▼
Groq vision model (OCR)                  <- runs once per capture, not
  │                                         per frame
  ▼
Structured JSON result + saved capture
```

## Project structure

```
├── main.py             # entry point - run this
├── config.py            # all tunable settings
├── camera_stream.py      # threaded webcam capture
├── object_detector.py    # YOLOE-26 open-vocabulary detection
├── image_enhancer.py     # crop, deskew, denoise, sharpen
├── groq_ocr.py            # sends final crop to Groq for OCR
├── capture_manager.py     # tracking + capture-timing state machine
├── draw.py                # on-screen overlay drawing
└── requirements.txt
```

## Setup

### 1. Get a Groq API key
Sign up at https://console.groq.com and create an API key.

Set it as an environment variable (PowerShell):
```powershell
$env:GROQ_API_KEY = "your-key-here"
```
To make this permanent across terminal sessions, set it as a Windows
environment variable instead (System Properties → Environment Variables).

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Check torch has GPU support
```powershell
python -c "import torch; print(torch.cuda.is_available())"
```
If this prints `False`, install the CUDA-enabled build explicitly:
```powershell
pip uninstall torch
pip install torch --index-url https://download.pytorch.org/whl/cu124
```
(check https://pytorch.org/get-started/locally/ for the command matching
your exact CUDA version if `cu124` doesn't match)

### 4. Run it
```powershell
python main.py
```
Press **q** in the video window to quit.

## Notes

- First run downloads the YOLOE-26 weights automatically (one-time).
- Adjust `TARGET_CLASSES` in `config.py` to add/remove object types.
- Every capture saves both a cleaned `.jpg` and a `.json` with the
  extracted fields to the `captures/` folder.
- `MAX_TRACK_SECONDS` / `COOLDOWN_SECONDS` in `config.py` control how
  long it tracks a held-still object before force-capturing, and how
  long it waits before allowing another scan.

## A note on privacy

This sends cropped images (which may include Aadhaar/PAN numbers) to
Groq's API for OCR. That's a reasonable tradeoff for a college project,
but worth knowing — this isn't a fully offline pipeline. If you need a
100% local alternative, PaddleOCR can be swapped in for `groq_ocr.py`
without changing anything else in the pipeline.

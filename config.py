"""
All tunable settings for the live text-object scanner.
"""

# --- Camera ---
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# --- Object detection (YOLOE-26, open-vocabulary — no training needed) ---
YOLO_MODEL = "yoloe-26l-seg.pt"     # auto-downloads on first run
DETECTION_CONFIDENCE = 0.35
TARGET_CLASSES = [
    "ID card",
    "passport booklet",
    "book page",
    "notebook",
    "printed document",
    "smartphone screen",
]

# --- Tracking / capture timing ---
MAX_TRACK_SECONDS = 4          # force-capture if the object just sits still this long
COOLDOWN_SECONDS = 6           # pause after a capture before scanning again
CROP_MARGIN_RATIO = 0.08       # extra padding added around the detected box
MISSING_FRAMES_TOLERANCE = 8   # consecutive no-detection frames before we treat the
                                # object as actually gone (avoids single-frame flicker
                                # from firing a new capture cycle every few frames)

# --- Groq rate-limit protection ---
# Free tier is 30,000 tokens/minute. Each OCR call costs ~2,600 tokens, so this
# enforces a floor between calls no matter how often captures are triggered.
MIN_SECONDS_BETWEEN_OCR_CALLS = 8
OCR_MAX_IMAGE_WIDTH = 700       # image sent to Groq is capped at this width to
                                # reduce tokens-per-call (separate from the local
                                # ENHANCE_TARGET_WIDTH used for on-screen/save quality)

# --- Perspective refinement (optional — bonus for rectangular cards) ---
CARD_ASPECT_MIN = 1.2
CARD_ASPECT_MAX = 2.0
MIN_QUAD_AREA_RATIO = 0.5      # a candidate quad must cover most of the crop to be trusted

# --- Image enhancement ---
ENHANCE_TARGET_WIDTH = 900     # crops smaller than this get upscaled before OCR

# --- Groq OCR ---
GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"  # production vision model
GROQ_MAX_TOKENS = 1024

# --- Output ---
CAPTURES_DIR = "captures"
RESULT_DISPLAY_SECONDS = 6

# --- Display ---
WINDOW_NAME = "Live Text-Object Scanner"

"""
Live text-object scanner — entry point.

Flow:
  1. YOLOE-26 (open-vocabulary) detects only the target classes defined
     in config.TARGET_CLASSES — people, chairs, walls, and everything
     else are never proposed as detections, no training data needed.
  2. capture_manager tracks the best detection while it's visible,
     keeping the sharpest frame (handles motion blur as it passes by).
  3. Once it leaves frame, the region is cropped, optionally deskewed
     (if it's a clean rectangular card), and cleaned up.
  4. The final image is sent once to Groq's vision model for OCR +
     structured field extraction — not run per-frame, only per capture.
  5. Result is saved to captures/ and shown on screen for a few seconds.

Run with: python main.py
Quit with: 'q' in the video window.

Requires a GROQ_API_KEY environment variable to be set.
"""

import os
import json
import threading
import time
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

import cv2

import config
from camera_stream import CameraStream
from object_detector import ObjectDetector
from image_enhancer import crop_with_margin, try_deskew, enhance, sharpness_score
from groq_ocr import GroqOCR
from capture_manager import CaptureManager
from draw import draw_detections, draw_status, draw_result_panel


class CaptureProcessor:
    """Runs crop -> deskew -> enhance -> Groq OCR on a background thread."""

    def __init__(self, ocr: GroqOCR):
        self.ocr = ocr
        self.lock = threading.Lock()
        self.latest_result = None
        self.result_expires_at = 0
        self.last_call_at = 0

    def process_async(self, frame, box, label):
        # Enforce a floor between OCR calls regardless of how often captures
        # are triggered, so we never burst past Groq's rate limit.
        now = time.time()
        if now - self.last_call_at < config.MIN_SECONDS_BETWEEN_OCR_CALLS:
            print("Skipping capture — too soon after the last OCR call.")
            return
        self.last_call_at = now
        threading.Thread(target=self._process, args=(frame, box, label), daemon=True).start()

    def _process(self, frame, box, label):
        crop = crop_with_margin(frame, box)
        if crop.size == 0:
            return

        straightened = try_deskew(crop)
        cleaned = enhance(straightened)

        try:
            fields = self.ocr.read(cleaned)
        except Exception as e:
            print(f"OCR request failed: {e}")
            return

        fields["detected_as"] = label
        self._save(cleaned, fields)

        with self.lock:
            self.latest_result = fields
            self.result_expires_at = time.time() + config.RESULT_DISPLAY_SECONDS

    def _save(self, image, fields):
        os.makedirs(config.CAPTURES_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(os.path.join(config.CAPTURES_DIR, f"capture_{timestamp}.jpg"), image)
        with open(os.path.join(config.CAPTURES_DIR, f"capture_{timestamp}.json"), "w") as f:
            json.dump(fields, f, indent=2)

    def get_active_result(self):
        with self.lock:
            if self.latest_result and time.time() < self.result_expires_at:
                return self.latest_result
            return None


def main():
    if not os.environ.get("GROQ_API_KEY"):
        print("WARNING: GROQ_API_KEY environment variable is not set. OCR calls will fail.")

    print("Starting camera...")
    camera = CameraStream().start()

    print("Loading YOLOE-26 (first run downloads weights, may take a moment)...")
    detector = ObjectDetector()
    ocr = GroqOCR()

    capture_manager = CaptureManager()
    processor = CaptureProcessor(ocr)

    print("Ready. Show an ID card, document, book, or phone screen.")

    try:
        while True:
            frame = camera.read()
            if frame is None:
                continue

            detections = detector.detect(frame)
            display = frame.copy()
            draw_detections(display, detections)

            ready = capture_manager.update(frame, detections, sharpness_score)
            if ready is not None:
                best_frame, best_box, label = ready
                processor.process_async(best_frame, best_box, label)

            result = processor.get_active_result()
            if result:
                draw_result_panel(display, result)
            else:
                draw_status(display, capture_manager.state)

            cv2.imshow(config.WINDOW_NAME, display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

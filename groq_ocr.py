"""
Sends the final, cleaned crop to Groq's vision model for OCR. This runs
once per capture (not per frame) — accuracy of a full vision-language
model, without hammering the API on every frame of video.

Requires the GROQ_API_KEY environment variable to be set.
"""

import base64
import json
import re
import time

import cv2
from groq import Groq

import config

PROMPT = """You are reading a photo of a document, card, book page, or phone screen.
Extract all readable text.

Return ONLY a JSON object (no markdown, no code fences) with this exact shape:
{
  "document_type": "<your best guess, e.g. 'ID Card', 'Passport', 'Book page', 'Phone screen'>",
  "name": "<person's name if present, else null>",
  "id_number": "<any ID/registration/roll number if present, else null>",
  "other_fields": {"<label>": "<value>"},
  "raw_text": "<all text found, in reading order, newline-separated>"
}"""


class GroqOCR:
    def __init__(self):
        import os
        api_key = os.environ.get("GROQ_API_KEY")
        if api_key:
            self.client = Groq(api_key=api_key)
        else:
            self.client = None

    def read(self, image, max_retries=1):
        """image: a BGR numpy array (e.g. from OpenCV). Returns a parsed dict."""
        if self.client is None:
            return {
                "document_type": "Mock/Demo OCR",
                "name": "John Doe",
                "id_number": "MOCK-ID-9876",
                "other_fields": {
                    "API Status": "GROQ_API_KEY not set",
                    "Captured At": time.strftime("%Y-%m-%d %H:%M:%S")
                },
                "raw_text": "Demo mode: Set GROQ_API_KEY in your environment to see real Groq OCR extraction here!"
            }

        image = self._downscale_for_api(image)

        success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not success:
            raise RuntimeError("Could not encode image for OCR.")
        b64_image = base64.b64encode(buffer).decode("utf-8")

        attempt = 0
        while True:
            try:
                completion = self.client.chat.completions.create(
                    model=config.GROQ_MODEL,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": PROMPT},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}},
                            ],
                        }
                    ],
                    temperature=0.2,
                    max_completion_tokens=config.GROQ_MAX_TOKENS,
                )
                raw_text = completion.choices[0].message.content.strip()
                return self._parse_json(raw_text)

            except Exception as e:
                if "rate_limit" in str(e).lower() and attempt < max_retries:
                    wait_seconds = self._extract_retry_wait(str(e)) or 5
                    time.sleep(wait_seconds)
                    attempt += 1
                    continue
                raise

    @staticmethod
    def _downscale_for_api(image):
        """Shrinks the image before sending, purely to reduce tokens-per-call
        (a full-quality copy is still saved locally by main.py separately)."""
        h, w = image.shape[:2]
        if w > config.OCR_MAX_IMAGE_WIDTH:
            scale = config.OCR_MAX_IMAGE_WIDTH / w
            image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return image

    @staticmethod
    def _extract_retry_wait(error_text):
        """Pulls the 'try again in X.Xs' hint out of Groq's error message, if present."""
        match = re.search(r"try again in ([\d.]+)s", error_text)
        return float(match.group(1)) + 0.5 if match else None

    @staticmethod
    def _parse_json(raw_text):
        cleaned = raw_text.replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Model didn't return clean JSON — still surface the raw text
            return {
                "document_type": "Unknown",
                "name": None,
                "id_number": None,
                "other_fields": {},
                "raw_text": raw_text,
            }

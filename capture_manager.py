"""
Decides WHEN to capture a detected object.

States:
  WAITING   -> nothing detected
  TRACKING  -> an object is visible; keep the sharpest frame seen so far
               (handles motion blur while it's moving past the camera)
  COOLDOWN  -> just captured; ignore new detections briefly so the same
               object isn't captured repeatedly while still in frame

update() returns (best_frame, best_box, label) exactly once, when a
capture is ready to be processed — otherwise it returns None.
"""

import time
import config


class CaptureManager:
    def __init__(self):
        self.state = "WAITING"
        self.best_frame = None
        self.best_box = None
        self.best_label = None
        self.best_score = -1
        self.track_start = None
        self.cooldown_until = 0
        self.missing_streak = 0

    def update(self, frame, detections, sharpness_fn):
        now = time.time()

        if self.state == "COOLDOWN":
            if now >= self.cooldown_until and not detections:
                self.state = "WAITING"
            return None

        if not detections:
            self.missing_streak += 1
            # Require several consecutive missed frames before treating the
            # object as gone — a single dropped frame (flicker) shouldn't
            # end tracking and trigger a capture.
            if self.state == "TRACKING" and self.best_frame is not None \
                    and self.missing_streak >= config.MISSING_FRAMES_TOLERANCE:
                result = (self.best_frame, self.best_box, self.best_label)
                self._enter_cooldown()
                return result
            return None

        self.missing_streak = 0

        # focus on the single highest-confidence detection this frame
        top = max(detections, key=lambda d: d["confidence"])

        if self.state == "WAITING":
            self.state = "TRACKING"
            self.track_start = now
            self.best_score = -1

        x1, y1, x2, y2 = top["box"]
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        score = sharpness_fn(crop)
        if score > self.best_score:
            self.best_score = score
            self.best_frame = frame.copy()
            self.best_box = top["box"]
            self.best_label = top["label"]

        # safety cutoff: don't track forever if the object is just held still
        if now - self.track_start > config.MAX_TRACK_SECONDS:
            result = (self.best_frame, self.best_box, self.best_label)
            self._enter_cooldown()
            return result

        return None

    def _enter_cooldown(self):
        self.state = "COOLDOWN"
        self.cooldown_until = time.time() + config.COOLDOWN_SECONDS
        self.best_frame = None
        self.best_box = None
        self.best_label = None
        self.best_score = -1
        self.missing_streak = 0

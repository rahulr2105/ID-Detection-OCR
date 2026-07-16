"""
Open-vocabulary object detector (YOLOE-26).

Instead of training a custom model, we give it a plain-text list of the
classes we care about (config.TARGET_CLASSES). It then detects only
those — people, chairs, walls, monitors, and everything else never
becomes a candidate detection in the first place, with no labeled
dataset or training step required.
"""

from ultralytics import YOLO
import config


class ObjectDetector:
    def __init__(self):
        self.model = YOLO(config.YOLO_MODEL)
        self.model.set_classes(
            config.TARGET_CLASSES,
            self.model.get_text_pe(config.TARGET_CLASSES),
        )

    def detect(self, frame):
        """
        Returns a list of dicts:
            {"box": (x1, y1, x2, y2), "label": str, "confidence": float}
        """
        results = self.model.predict(frame, conf=config.DETECTION_CONFIDENCE, verbose=False)[0]

        detections = []
        if results.boxes is None:
            return detections

        for box in results.boxes:
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            label = config.TARGET_CLASSES[class_id]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "box": (int(x1), int(y1), int(x2), int(y2)),
                "label": label,
                "confidence": confidence,
            })
        return detections

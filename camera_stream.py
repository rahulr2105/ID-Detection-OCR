"""
Reads frames from the webcam on its own thread and always keeps the
latest one ready, so the main loop never has to wait on the camera.
"""

import threading
import cv2
import config


class CameraStream:
    def __init__(self):
        if isinstance(config.CAMERA_INDEX, int):
            self.cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

        if not self.cap.isOpened():
            raise RuntimeError("Could not open camera. Check config.CAMERA_INDEX.")

        self.lock = threading.Lock()
        self.frame = None
        self.running = False

    def start(self):
        self.running = True
        threading.Thread(target=self._update, daemon=True).start()
        return self

    def _update(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        self.cap.release()

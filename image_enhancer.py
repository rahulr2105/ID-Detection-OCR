"""
Crops the detected region, optionally straightens it if it looks like a
clean rectangular card, and cleans it up so OCR has the best chance of
reading it correctly.
"""

import cv2
import numpy as np
import config


def crop_with_margin(frame, box):
    """Crops the detected bounding box with a small margin, clipped to frame bounds."""
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    margin_w = int((x2 - x1) * config.CROP_MARGIN_RATIO)
    margin_h = int((y2 - y1) * config.CROP_MARGIN_RATIO)
    x1, y1 = max(0, x1 - margin_w), max(0, y1 - margin_h)
    x2, y2 = min(w, x2 + margin_w), min(h, y2 + margin_h)
    return frame[y1:y2, x1:x2]


def _order_corners(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def try_deskew(crop):
    """
    If the crop contains a clean rectangular card, straightens it via
    perspective correction. Falls back to the plain crop otherwise —
    this is a bonus for ID cards, not required for books/phones/documents.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, None, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crop_area = crop.shape[0] * crop.shape[1]

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area < crop_area * config.MIN_QUAD_AREA_RATIO:
            break  # sorted descending — nothing bigger left worth trying

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) != 4:
            continue

        pts = approx.reshape(4, 2).astype("float32")
        ordered = _order_corners(pts)

        width = np.linalg.norm(ordered[0] - ordered[1])
        height = np.linalg.norm(ordered[1] - ordered[2])
        if height == 0:
            continue

        aspect_ratio = max(width, height) / min(width, height)
        if not (config.CARD_ASPECT_MIN <= aspect_ratio <= config.CARD_ASPECT_MAX):
            continue

        max_w, max_h = int(max(width, height)), int(min(width, height))
        destination = np.array([
            [0, 0], [max_w - 1, 0],
            [max_w - 1, max_h - 1], [0, max_h - 1],
        ], dtype="float32")
        matrix = cv2.getPerspectiveTransform(ordered, destination)
        return cv2.warpPerspective(crop, matrix, (max_w, max_h))

    return crop  # no clean quad found — use the plain crop as-is


def enhance(image):
    """Cleans up the cropped image so text is as readable as possible."""
    h, w = image.shape[:2]
    if w < config.ENHANCE_TARGET_WIDTH:
        scale = config.ENHANCE_TARGET_WIDTH / w
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    image = cv2.fastNlMeansDenoisingColored(image, None, 7, 7, 7, 21)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    image = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    image = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)
    return image


def sharpness_score(image):
    """Higher = sharper. Used to pick the best frame while an object is moving."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

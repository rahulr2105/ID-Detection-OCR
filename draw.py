"""
Drawing helpers for the live overlay — keeps main.py focused on flow logic.
"""

import cv2

BOX_COLOR = (0, 255, 0)


def draw_detections(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
        label = f"{det['label']} ({det['confidence']:.2f})"
        cv2.putText(frame, label, (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, BOX_COLOR, 2, cv2.LINE_AA)


def draw_status(frame, state):
    messages = {
        "WAITING": "Show an ID card, document, book, or phone screen",
        "TRACKING": "Tracking object...",
        "COOLDOWN": "Captured - move it away to scan another",
    }
    text = messages.get(state, state)
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)


def draw_result_panel(frame, fields):
    """Draws a semi-transparent panel with the extracted fields."""
    h, w = frame.shape[:2]
    panel_height = 170
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - panel_height), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    lines = [
        f"Type: {fields.get('document_type') or '-'}",
        f"Name: {fields.get('name') or '-'}",
        f"ID Number: {fields.get('id_number') or '-'}",
    ]
    y = h - panel_height + 30
    for line in lines:
        cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
        y += 35

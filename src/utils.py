"""Shared helpers for the real-time app: prediction smoothing and drawing."""

import cv2
import numpy as np

BAR_COLOR = (80, 200, 255)
BOX_COLOR = (60, 220, 60)
TEXT_COLOR = (255, 255, 255)


class PredictionSmoother:
    """Exponential moving average over per-class probabilities.

    Raw per-frame predictions flicker between adjacent emotions (e.g.
    Neutral/Sad) because a single frame is noisy. Averaging probabilities
    across frames — rather than averaging discrete labels — keeps the
    displayed label stable without lagging behind genuine expression
    changes.
    """

    def __init__(self, num_classes, alpha=0.3):
        self.alpha = alpha
        self._ema = np.full(num_classes, 1.0 / num_classes, dtype=np.float32)

    def update(self, probs):
        self._ema = self.alpha * probs + (1 - self.alpha) * self._ema
        return self._ema

    def reset(self):
        self._ema[:] = 1.0 / len(self._ema)


def draw_face_box(frame, box, label, confidence):
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), BOX_COLOR, 2)
    text = f"{label} {confidence * 100:.0f}%"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), BOX_COLOR, -1)
    cv2.putText(frame, text, (x + 3, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


def draw_confidence_bars(frame, labels, probs, origin=(10, 10), bar_width=150, bar_height=14):
    x0, y0 = origin
    for i, (label, prob) in enumerate(zip(labels, probs)):
        y = y0 + i * (bar_height + 6)
        cv2.rectangle(frame, (x0, y), (x0 + bar_width, y + bar_height), (50, 50, 50), -1)
        filled = int(bar_width * prob)
        cv2.rectangle(frame, (x0, y), (x0 + filled, y + bar_height), BAR_COLOR, -1)
        cv2.putText(
            frame, f"{label} {prob * 100:.0f}%", (x0 + bar_width + 8, y + bar_height - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_COLOR, 1,
        )


def draw_fps(frame, fps):
    cv2.putText(
        frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2,
    )

"""YuNet face detector wrapper.

YuNet (Feng et al., 2021) is a sub-millisecond CNN face detector bundled
with OpenCV's DNN module since 4.5.4 — it replaces the classic Haar cascade
approach with a real neural net, giving far better recall on off-angle or
partially-occluded faces while still running comfortably in real time on
CPU. Weights are a small ONNX file (~230KB) hosted in OpenCV's model zoo.
"""

import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def ensure_weights():
    if MODEL_PATH.exists():
        return MODEL_PATH
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading YuNet weights to {MODEL_PATH}...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


class FaceDetector:
    """Thin wrapper around cv2.FaceDetectorYN.

    `input_size` must be updated (via `.setInputSize`) whenever the frame
    size changes — the detector is re-sized per call in `detect()` so the
    caller doesn't have to think about it.
    """

    def __init__(self, score_threshold=0.7, nms_threshold=0.3, top_k=10):
        weights_path = ensure_weights()
        self._detector = cv2.FaceDetectorYN.create(
            str(weights_path),
            "",
            (320, 320),
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            top_k=top_k,
        )

    def detect(self, frame_bgr):
        """Return a list of (x, y, w, h, confidence) boxes for a BGR frame."""
        h, w = frame_bgr.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(frame_bgr)
        if faces is None:
            return []

        results = []
        for face in faces:
            x, y, w_box, h_box = face[:4].astype(int)
            confidence = float(face[-1])
            x, y = max(0, x), max(0, y)
            results.append((x, y, w_box, h_box, confidence))
        return results


if __name__ == "__main__":
    detector = FaceDetector()
    cap = cv2.VideoCapture(0)
    ok, frame = cap.read()
    cap.release()
    if ok:
        faces = detector.detect(frame)
        print(f"Detected {len(faces)} face(s): {faces}")
    else:
        print("Could not read from webcam.")

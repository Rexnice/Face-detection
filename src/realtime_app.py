"""Live webcam emotion detection: YuNet face detection + CNN classification.

Loop per frame: detect faces -> crop each face ROI -> preprocess to match
training (48x48 grayscale) -> classify -> smooth probabilities across
frames -> draw bounding box, label, confidence bars, FPS. Press 'q' to
quit.

Uses the TFLite model by default (float16, faster CPU inference than the
raw Keras model) with a fallback to the Keras model if no .tflite export
exists yet.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from face_detector import FaceDetector
from model import EMOTION_LABELS
from utils import PredictionSmoother, draw_confidence_bars, draw_face_box, draw_fps

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class EmotionClassifier:
    """Wraps either a TFLite interpreter or a Keras model behind one API."""

    def __init__(self, tflite_path=None, keras_path=None):
        if tflite_path and Path(tflite_path).exists():
            import tensorflow as tf

            self._interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
            self._interpreter.allocate_tensors()
            self._input_details = self._interpreter.get_input_details()
            self._output_details = self._interpreter.get_output_details()
            self._backend = "tflite"
        else:
            import tensorflow as tf

            model = tf.keras.models.load_model(keras_path)
            # model.predict() has heavy per-call retracing overhead (~260ms
            # for a single 48x48 image) — it's built for large batches, not
            # a per-frame webcam loop. Calling the model directly via a
            # tf.function is the right pattern for low-latency single-image
            # inference (~9ms here).
            self._infer = tf.function(lambda x: model(x, training=False))
            self._infer(tf.zeros((1, 48, 48, 1), dtype=tf.float32))  # warm up
            self._backend = "keras"

    def predict(self, face_gray_48x48):
        x = face_gray_48x48.astype(np.float32)[None, :, :, None]
        if self._backend == "tflite":
            self._interpreter.set_tensor(self._input_details[0]["index"], x)
            self._interpreter.invoke()
            return self._interpreter.get_tensor(self._output_details[0]["index"])[0]
        return self._infer(x).numpy()[0]


def preprocess_face(frame_bgr, box):
    x, y, w, h = box
    face = frame_bgr[y : y + h, x : x + w]
    if face.size == 0:
        return None
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (48, 48))


def main(camera_index, tflite_path, keras_path):
    detector = FaceDetector()
    classifier = EmotionClassifier(tflite_path=tflite_path, keras_path=keras_path)
    smoothers = {}  # one PredictionSmoother per tracked face slot (by index)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    prev_time = time.time()
    print("Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        faces = detector.detect(frame)
        for i, (x, y, w, h, det_conf) in enumerate(faces):
            face_gray = preprocess_face(frame, (x, y, w, h))
            if face_gray is None:
                continue

            probs = classifier.predict(face_gray)
            smoother = smoothers.setdefault(i, PredictionSmoother(len(EMOTION_LABELS)))
            smoothed = smoother.update(probs)

            top_idx = int(np.argmax(smoothed))
            draw_face_box(frame, (x, y, w, h), EMOTION_LABELS[top_idx], smoothed[top_idx])
            if i == 0:
                draw_confidence_bars(frame, EMOTION_LABELS, smoothed)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        draw_fps(frame, fps)

        cv2.imshow("Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--tflite", type=str, default=str(MODELS_DIR / "emotion_final.tflite"))
    parser.add_argument("--keras", type=str, default=str(MODELS_DIR / "emotion_final.keras"))
    args = parser.parse_args()
    main(args.camera, args.tflite, args.keras)

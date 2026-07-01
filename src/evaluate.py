"""Evaluate the trained model on the held-out FER-2013 test set.

Overall accuracy hides a very common FER-2013 failure mode: the model
collapsing onto the majority classes (Happy/Neutral) and never predicting
minority classes like Disgust. The confusion matrix and per-class report
below are what actually reveal that, so they're the gate before deploying
to the real-time app.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from data_pipeline import load_datasets
from model import EMOTION_LABELS

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main(model_path=MODELS_DIR / "emotion_best.keras"):
    _, _, test_ds, class_names, _ = load_datasets()
    model = tf.keras.models.load_model(model_path)

    y_true, y_pred = [], []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(probs, axis=1))

    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 7))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False,
    )
    plt.tight_layout()
    out_path = MODELS_DIR / "confusion_matrix.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved confusion matrix to {out_path}")


if __name__ == "__main__":
    main()

"""Train the mini-Xception CNN on FER-2013.

AdamW (Adam + decoupled weight decay) is used instead of plain Adam — it
regularizes more predictably than Adam+L2 and is the current default choice
for training CNNs from scratch. Label smoothing (0.1) softens the one-hot
targets so the model doesn't get overconfident on a noisy, ambiguous
dataset like FER-2013 (a meaningful fraction of its labels are contested
even by human annotators). class_weight corrects the size imbalance across
the 7 emotion folders.
"""

import argparse
from pathlib import Path

import tensorflow as tf

from data_pipeline import load_datasets
from model import build_model

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"


def main(epochs, batch_size, learning_rate, resume_from=None):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds, class_names, class_weights = load_datasets(batch_size=batch_size)
    print("Class names:", class_names)
    print("Class weights:", class_weights)

    model = build_model()
    if resume_from:
        # Load weights only — the AdamW momentum/variance state from the
        # interrupted run isn't preserved, so training briefly re-warms up.
        # A lower default LR (see --lr) keeps that re-warmup from
        # clobbering the already-trained weights.
        model.load_weights(resume_from)
        print(f"Resumed weights from {resume_from}")
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    model.summary()

    checkpoint_path = MODELS_DIR / "emotion_best.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(checkpoint_path), monitor="val_accuracy", save_best_only=True, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=15, restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=str(LOGS_DIR)),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    test_loss, test_acc = model.evaluate(test_ds)
    print(f"\nTest accuracy: {test_acc:.4f}  Test loss: {test_loss:.4f}")

    final_path = MODELS_DIR / "emotion_final.keras"
    model.save(final_path)
    print(f"Saved final model to {final_path}")

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume-from", type=str, default=None)
    args = parser.parse_args()
    main(args.epochs, args.batch_size, args.lr, args.resume_from)

"""FER-2013 acquisition and tf.data pipeline construction.

The Kaggle dataset (msambare/fer2013) ships as image folders, already split
into train/ and test/, each containing one subfolder per emotion class:
angry, disgust, fear, happy, neutral, sad, surprise. We carve a validation
split out of train/ and load everything through
`tf.keras.utils.image_dataset_from_directory`, which is the current
recommended replacement for the deprecated `ImageDataGenerator`.
"""

import subprocess
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
KAGGLE_DATASET = "msambare/fer2013"

IMAGE_SIZE = (48, 48)
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.1
SEED = 42


def download_dataset():
    """Download + unzip FER-2013 via the Kaggle CLI into data/raw.

    Requires ~/.kaggle/kaggle.json with a valid API token. No-ops if the
    train/ and test/ folders already exist.
    """
    if (RAW_DIR / "train").exists() and (RAW_DIR / "test").exists():
        print(f"Dataset already present at {RAW_DIR}")
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {KAGGLE_DATASET} via Kaggle API...")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(RAW_DIR)],
        check=True,
    )

    zip_path = RAW_DIR / "fer2013.zip"
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW_DIR)
    zip_path.unlink()
    print("Done.")


def _count_per_class(directory):
    """Number of image files in each class subfolder, alphabetically."""
    counts = []
    for class_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
        counts.append(sum(1 for _ in class_dir.glob("*")))
    return counts


def compute_class_weights(train_dir):
    """Inverse-frequency class weights to correct FER-2013's imbalance.

    'disgust' has roughly 15x fewer samples than 'happy' in this dataset;
    without reweighting the model would under-predict it heavily.
    """
    counts = np.array(_count_per_class(train_dir), dtype=np.float64)
    total = counts.sum()
    n_classes = len(counts)
    weights = total / (n_classes * counts)
    return {i: float(w) for i, w in enumerate(weights)}


def load_datasets(data_dir=RAW_DIR, batch_size=BATCH_SIZE):
    """Build train/val/test tf.data.Dataset objects plus class weights.

    Returns (train_ds, val_ds, test_ds, class_names, class_weights).
    """
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"

    # label_mode="categorical" (one-hot) rather than "int": Keras's
    # label-smoothing support only exists on CategoricalCrossentropy, not
    # SparseCategoricalCrossentropy.
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
        color_mode="grayscale",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
        color_mode="grayscale",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        color_mode="grayscale",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = train_ds.class_names
    class_weights = compute_class_weights(train_dir)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(2000).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)
    test_ds = test_ds.cache().prefetch(autotune)

    return train_ds, val_ds, test_ds, class_names, class_weights


if __name__ == "__main__":
    download_dataset()
    train_ds, val_ds, test_ds, class_names, class_weights = load_datasets()
    print("Class names (index order):", class_names)
    print("Class weights:", class_weights)
    for images, labels in train_ds.take(1):
        print("Batch shape:", images.shape, "Labels shape:", labels.shape)

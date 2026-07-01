"""Mini-Xception CNN for FER-2013 emotion classification.

Architecture: a stack of residual blocks built from depthwise-separable
convolutions, ending in Global Average Pooling + softmax. This is the
standard compact design for real-time facial emotion CNNs (Arriaga et al.,
2017, still the reference architecture for this problem) — depthwise-
separable convs cut parameter count ~8-9x vs regular convs at the same
receptive field, which keeps CPU inference fast enough for a live webcam
loop while the residual connections keep a ~1M-parameter network trainable
without vanishing gradients.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

NUM_CLASSES = 7
INPUT_SHAPE = (48, 48, 1)

# Alphabetical order — must match the folder names Kaggle's msambare/fer2013
# dataset uses (angry/disgust/fear/happy/neutral/sad/surprise), since
# tf.keras.utils.image_dataset_from_directory assigns class indices
# alphabetically by default.
EMOTION_LABELS = [
    "Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise",
]


def _residual_separable_block(x, filters):
    """Conv -> BN -> ReLU depthwise-separable block with a residual shortcut.

    The 1x1 conv shortcut projects the input to `filters` channels and
    matches the main branch's stride-2 downsampling, so the skip connection
    is shape-compatible for the elementwise add.
    """
    shortcut = layers.Conv2D(filters, 1, strides=2, padding="same", use_bias=False)(x)
    shortcut = layers.BatchNormalization()(shortcut)

    x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
    x = layers.add([x, shortcut])
    return x


def build_augmentation():
    """Preprocessing layers used only during training (no-op at inference)."""
    return models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )


def build_model(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES, augment=True):
    inputs = layers.Input(shape=input_shape)
    x = build_augmentation()(inputs) if augment else inputs
    x = layers.Rescaling(1.0 / 255)(x)

    # Stem: two plain convs to extract low-level edge/texture features
    # before switching to the cheaper separable convs.
    x = layers.Conv2D(8, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(8, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    for filters in (16, 32, 64, 128):
        x = _residual_separable_block(x, filters)

    x = layers.Conv2D(num_classes, 3, padding="same")(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Activation("softmax", dtype="float32")(x)

    return models.Model(inputs, outputs, name="mini_xception_emotion")


if __name__ == "__main__":
    model = build_model()
    model.summary()
    total_params = model.count_params()
    print(f"\nTotal parameters: {total_params:,}")

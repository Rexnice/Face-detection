"""Convert the trained Keras model to a float16 TFLite model.

Float16 quantization roughly halves model size and speeds up CPU inference
versus the raw float32 Keras model, with negligible accuracy loss (unlike
int8 quantization, which needs a representative dataset and can measurably
hurt accuracy on a small-resolution task like this). That tradeoff makes
float16 the right default for a real-time local app.
"""

from pathlib import Path

import tensorflow as tf

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main(keras_path=MODELS_DIR / "emotion_final.keras", out_path=MODELS_DIR / "emotion_final.tflite"):
    model = tf.keras.models.load_model(keras_path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_model = converter.convert()

    out_path.write_bytes(tflite_model)
    size_kb = out_path.stat().st_size / 1024
    print(f"Saved {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()

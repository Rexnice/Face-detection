# Real-Time Facial Emotion Detection

A from-scratch deep learning pipeline: a custom CNN trained on FER-2013,
classifying 7 emotions live from a webcam feed. This README walks through
*why* each stage is built the way it is, not just how to run it — that's
the point of the project.

## Pipeline overview

```
FER-2013 images  ->  tf.data pipeline  ->  mini-Xception CNN  ->  training
      ->  evaluation (confusion matrix)  ->  TFLite export
      ->  YuNet face detector + CNN  ->  live webcam app
```

## 1. Environment

```
conda create -n emotion python=3.11
conda activate emotion
pip install -r requirements.txt
```

Python is pinned to 3.11 because TensorFlow wheels lag behind the newest
Python releases — using whatever Python ships with your OS/Anaconda base
env is a common source of "pip can't find a compatible tensorflow" errors.

## 2. Dataset

FER-2013 (35,887 grayscale 48x48 face crops, 7 emotion labels) comes from
Kaggle as `msambare/fer2013`. It's pre-split into `train/` and `test/`
folders, each containing one subfolder per class (`angry`, `disgust`,
`fear`, `happy`, `neutral`, `sad`, `surprise`).

```
cd src
python data_pipeline.py   # downloads via Kaggle API (needs ~/.kaggle/kaggle.json), then loads a batch as a sanity check
```

**Why this dataset is hard**: FER-2013 is famously noisy — a meaningful
fraction of images are mislabeled or ambiguous even to humans, and the
`disgust` class has roughly 15x fewer examples than `happy`. Every design
choice below (label smoothing, class weighting) is a direct response to
these two properties.

## 3. Data pipeline (`src/data_pipeline.py`)

Uses `tf.keras.utils.image_dataset_from_directory` — the modern
replacement for `ImageDataGenerator` (deprecated). Key details:

- **Class weights** are computed from folder sizes and passed into
  `model.fit(class_weight=...)` so the loss penalizes misclassifying rare
  classes (like `disgust`) more heavily — without this, the model
  converges to a trivial classifier that mostly predicts `happy`/`neutral`.
- **Alphabetical class ordering**: `image_dataset_from_directory` assigns
  class index 0..6 alphabetically by folder name. `model.py`'s
  `EMOTION_LABELS` list is ordered to match — a silent mismatch here would
  train a perfectly good model that displays the *wrong label* at
  inference time.
- **`.cache().prefetch()`**: caches decoded images in memory after the
  first epoch (dataset is small enough) and overlaps data loading with
  training on the CPU/GPU — standard `tf.data` performance pattern.

## 4. Model architecture (`src/model.py`)

A **mini-Xception**: a stem of two plain convs, then four residual blocks
built from **depthwise-separable convolutions**, ending in **Global
Average Pooling** + softmax.

- **Depthwise-separable convs** split a standard convolution into a
  per-channel spatial conv + a 1x1 pointwise conv, cutting parameters
  ~8-9x versus a regular conv at the same receptive field. This keeps the
  whole network under ~1M parameters — critical for running inference at
  webcam framerate on CPU, which is the actual deployment target here.
- **Residual (skip) connections** let gradients flow directly through
  each block via a 1x1-conv shortcut, which is what makes a network this
  deep (4 blocks) trainable from scratch without careful initialization.
- **Global Average Pooling instead of Dense layers** before the output:
  removes the dense-layer parameter explosion (a 6x6x128 feature map fed
  into a Dense layer would dwarf the rest of the network) and acts as a
  built-in regularizer against overfitting on a 35k-image dataset.
- **Augmentation layers** (`RandomFlip`, `RandomRotation`, `RandomZoom`,
  `RandomContrast`) live inside the model graph and are active only
  during training (`model.fit`) — at inference (`model.predict` /
  TFLite) they're no-ops automatically, so there's no separate
  train/inference code path to keep in sync.

Run `python model.py` to print the architecture summary and parameter
count on its own.

## 5. Training (`src/train.py`)

```
python train.py --epochs 80
```

- **AdamW** (Adam + decoupled weight decay) instead of plain Adam —
  regularizes more predictably and is the current default for training
  CNNs from scratch.
- **Label smoothing (0.1)** on the loss softens one-hot targets, which
  matters specifically because FER-2013's labels are noisy — without it
  the model is pushed to be overconfident about examples that are
  genuinely ambiguous.
- **Callbacks**: `ModelCheckpoint` saves only the best `val_accuracy`
  epoch; `EarlyStopping` (patience 15) stops once validation accuracy
  plateaus and restores the best weights; `ReduceLROnPlateau` halves the
  learning rate when `val_loss` stalls, letting training take large steps
  early and fine-tune later without manual LR scheduling;
  `TensorBoard` logs to `logs/` (`tensorboard --logdir logs`).
- **CPU-only training**: this machine has no CUDA/Metal GPU, so training
  runs on CPU. Expect on the order of 1-2+ hours for 80 epochs — it was
  run in the background rather than blocking the session.

Target: FER-2013's well-documented ceiling for a compact CNN trained from
scratch (no external pretraining/ensembling) is roughly 65-70% test
accuracy — human-level agreement on this dataset is estimated around 65%,
so this isn't a random benchmarking artifact, it reflects genuine label
ambiguity in the data.

## 6. Evaluation (`src/evaluate.py`)

```
python evaluate.py
```

Prints a per-class precision/recall/F1 report and saves
`models/confusion_matrix.png`. Overall accuracy alone hides class
collapse (e.g. the model never predicting `disgust`) — the confusion
matrix is the actual gate checked before moving to deployment.

## 7. Export to TFLite (`src/export_tflite.py`) — optional, currently broken on this machine

```
python export_tflite.py
```

Intended to convert the best Keras checkpoint to a **float16-quantized
`.tflite`** model — float16 roughly halves model size and speeds up CPU
inference versus the raw float32 Keras model, with negligible accuracy
loss (unlike int8 quantization, which needs a calibration dataset and
risks accuracy loss on a low-resolution task like this one).

**Known issue**: on this machine, `tf.lite.TFLiteConverter` crashes with an
LLVM `missing attribute 'value'` error on *any* Keras model, including
trivial ones — confirmed to be a bug in the `tensorflow==2.16.2`
macOS-x86_64 wheel's TFLite converter itself (reproduced even after a
clean reinstall), not something fixable from application code. At 58K
parameters the plain Keras model is still fast enough for real-time CPU
inference, so `realtime_app.py` falls back to loading `emotion_final.keras`
directly when no `.tflite` file is present. Revisit this on a machine/TF
version where the converter works if the speed-up becomes worthwhile.

## 8. Face detection (`src/face_detector.py`)

Uses **YuNet** (`cv2.FaceDetectorYN`), a small ONNX CNN bundled with
OpenCV's DNN module (since 4.5.4) — the current standard replacement for
Haar cascades, which have high false-positive rates and no robustness to
head rotation or uneven lighting. Weights auto-download on first run
(~230KB) from OpenCV's model zoo.

## 9. Real-time app (`src/realtime_app.py`)

```
python realtime_app.py
```

Per frame: YuNet detects faces -> each face is cropped, converted to
grayscale, resized to 48x48 (matching training preprocessing exactly) ->
classified by the TFLite model -> probabilities are smoothed with an
**exponential moving average** (`utils.PredictionSmoother`) across frames
-> bounding box, label, confidence bars, and FPS are drawn.

The EMA smoothing matters because a single frame's prediction is noisy —
without it the displayed label flickers between adjacent emotions (e.g.
Neutral/Sad) even when the actual expression is stable. Averaging
probabilities (not discrete labels) keeps the display stable without
introducing a perceptible lag.

Press `q` to quit.

## Project structure

```
src/
  data_pipeline.py   # download + tf.data pipeline + class weights
  model.py            # mini-Xception architecture
  train.py             # training loop, callbacks
  evaluate.py           # confusion matrix, classification report
  export_tflite.py      # float16 TFLite export
  face_detector.py      # YuNet wrapper
  utils.py               # prediction smoothing, drawing helpers
  realtime_app.py         # webcam loop
models/                   # checkpoints, exported .tflite, confusion matrix plot
data/                      # raw (gitignored) and processed FER-2013
logs/                       # TensorBoard logs
```

# Project Documentation

## 1. Title
Driver Drowsiness Detection using Eye Closure and Yawning Analysis with Deep Learning

## 2. Objective
Detect driver fatigue from eye and mouth images using deep learning, and
convert image-level predictions into an actionable 3-level fatigue decision
(Alert / Mild Fatigue / Severe Fatigue) with a fatigue progression curve over
a simulated driving session.

## 3. Problem statement
Drowsy driving is a major cause of road accidents. Early signs — yawning and
prolonged eye closure — appear before a driver falls asleep. An automated
vision system that recognizes these signs can warn the driver in time.

## 4. Dataset
- Source: exact Google Drive dataset linked in the project document:
  https://drive.google.com/file/d/1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__/view?usp=sharing
- Archive: `archive (2).zip`, 161 MB (168,803,305 bytes), downloaded and
  extracted to `data/raw/extracted/train/`.
- Contents: 2,900 JPG images in 4 balanced classes:
  Closed 726, Open 726, no_yawn 725, yawn 723.
- Image sizes vary widely (most common 640×480, 1,448 images; 1,040 unique
  sizes overall; 2 RGBA images, rest RGB; no corrupt files).
- EDA outputs: `outputs/plots/class_distribution.png`,
  `outputs/plots/sample_images.png`, `outputs/reports/eda_summary.json`.

## 5. Preprocessing
- Resize every image to 224×224 (MobileNetV2 standard input).
- Normalize pixel values 0–255 → 0–1 (divide by 255).
- Augmentation on the training split only (Keras preprocessing layers):
  horizontal flip, rotation ±~14°, zoom ±10%, brightness ±20%.
- Stratified split: 70% train / 15% validation / 15% test (seed 42).
  Training split additionally balanced by down-sampling each class to the
  smallest class count.
- Exact split counts for the reported run are in
  `outputs/reports/results_summary.json`.

## 6. Models

### 6.1 Custom CNN (from scratch)
Input 224×224×3 → Conv2D(32) → BatchNorm → MaxPool → Conv2D(64) → BatchNorm
→ MaxPool → Conv2D(128) → BatchNorm → MaxPool → Conv2D(128) → BatchNorm →
GlobalAveragePooling → Dense(128, ReLU) → Dropout(0.5) → Dense(4, softmax).
Optimizer Adam (lr 1e-3), loss Sparse Categorical Crossentropy.

### 6.2 MobileNetV2 (transfer learning)
ImageNet pre-trained MobileNetV2 (`include_top=False`), base frozen.
Input rescaled 0–1 → −1..1 inside the model (MobileNetV2's expected range),
then GAP → Dense(128, ReLU) → Dropout(0.3) → Dense(4, softmax).
Optimizer Adam (lr 1e-3), loss Sparse Categorical Crossentropy.
Optional fine-tuning of the last base layers is supported in
`src/models.py` (`fine_tune_layers`) and recommended for the Colab GPU run.

### 6.3 Training controls
Batch size 32. Early stopping on validation loss (patience 3, restore best
weights). ReduceLROnPlateau (factor 0.5, patience 2, min lr 1e-5).
Reported local run: CPU-only VM, epochs capped (see Results) — a deliberate,
documented limit. The Colab notebook uses more epochs on GPU.

## 7. Evaluation
On the held-out test set, per model: accuracy, macro precision/recall/F1,
per-class precision/recall/F1/support, confusion matrix, sample predictions,
training/validation accuracy & loss curves, training time, parameter counts,
and generalization gap (best validation accuracy − test accuracy).
Outputs: `outputs/reports/*_metrics.json`, `*_history.json`,
`model_comparison.csv`; `outputs/plots/*_training_curves.png`,
`*_confusion_matrix.png`, `*_sample_predictions.png`, `model_comparison.png`.

## 8. Results (real measured, local CPU run)
| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Best val accuracy | Generalization gap (val-test) | Training time | Epochs run |
|---|---|---|---|---|---|---|---|---|
| Custom CNN | 62.99% | 64.24% | 63.04% | 62.48% | 64.14% | +1.15 pts | 596 s | 5 of 10 (early stopping) |
| **MobileNetV2** | **91.26%** | **91.56%** | **91.26%** | **91.21%** | 89.89% | -1.38 pts | **394 s** | 8 of 8 |

MobileNetV2 is the best model: +28.3 accuracy points over the Custom CNN and
faster to train, because its ImageNet pre-trained features transfer well.
Test set: 435 images (Closed 109, Open 109, no_yawn 108, yawn 109).
Full dataset used (no subset): train 2,024 / validation 435 / test 435.

Per-class test results (precision / recall / F1):

| Class | Custom CNN | MobileNetV2 |
|---|---|---|
| Closed | 58.3% / 64.2% / 61.1% | 99.1% / 100% / 99.5% |
| Open | 61.5% / 51.4% / 56.0% | 100% / 99.1% / 99.5% |
| no_yawn | 61.1% / 84.3% / 70.8% | 78.9% / 89.8% / 84.0% |
| yawn | 76.0% / 52.3% / 62.0% | 88.3% / 76.1% / 81.8% |

Confusion insight: MobileNetV2 almost perfectly separates Closed vs Open eye
crops (217/218 correct). Remaining errors are yawn vs no_yawn full-face images
(26 yawn predicted as no_yawn, 11 no_yawn predicted as yawn). The Custom CNN
confuses Closed/Open heavily (35 Closed->Open, 50 Open->Closed) and yawn->
no_yawn (52), showing that learning features from scratch on ~2k images is
much weaker than transfer learning here.

Fatigue simulation (best model = MobileNetV2, 180 frames): interval mean
fatigue rises from 0.0 (Alert) through 0.5-0.8 in the yawning segment to
1.5-2.0 (Severe) in the eyes-closed segment. Dominant-level transitions:
Alert->Mild at frame 70, back to Alert at 80, Mild at 100, Alert at 110,
then Alert->Severe at frame 120 and Severe for all remaining intervals.
The mild segment mean stays below 1.0 because yawn recall is 76% and the
segment intentionally includes some Open frames - reported as measured.

Run conditions (honest limits): CPU-only VM, full dataset (no subset),
batch 32, Custom CNN max 10 epochs (early-stopped at 5, best weights
restored), MobileNetV2 8 epochs with frozen base (no fine-tuning).
BatchNormalization momentum 0.85 was used in the Custom CNN; with the
default 0.99 the moving statistics lagged and validation collapsed to
single-class predictions in our first run - a useful debugging finding.
Colab GPU training with more epochs and fine-tuning may improve results;
those numbers would be a different run and are not claimed here.

## 9. Decision fusion (3-level fatigue)
| Level | Label | Rule |
|---|---|---|
| 0 | Alert | Open + no_yawn |
| 1 | Mild Fatigue | yawn |
| 2 | Severe Fatigue | Closed |

Single-image mode maps the predicted class directly. Eye+mouth fusion mode
(`src/fatigue.py: fatigue_from_eye_mouth`): closed-eye probability ≥ 0.50 →
Severe; else yawn probability ≥ 0.50 → Mild; else Alert.

## 10. Fatigue progression curve
A simulated sequential session of 180 frames is built from real test images
ordered alert segment (Open/no_yawn) → mild segment (mostly yawn) → severe
segment (mostly Closed), scored with the best model's real predictions.
Frames are grouped into 10-frame intervals; mean and dominant fatigue per
interval are plotted and saved (`outputs/plots/fatigue_progression_curve.png`,
`outputs/reports/fatigue_progression.csv`). Alert→Mild→Severe transition
points are reported in `results_summary.json`. The ordering is simulated;
images and predictions are real. This is stated honestly for the viva.

## 11. Deployment
Streamlit app (`app.py`): upload image → choose model → predicted class,
confidence, per-class probabilities, fatigue level and advice.
Run: `streamlit run app.py`. CLI alternative:
`python -m src.predict <image> [--model models/mobilenetv2.keras]`.

## 12. How to run
- Colab: upload `notebooks/Driver_Drowsiness_Detection.ipynb`, enable GPU,
  run all. It downloads the exact Drive dataset via gdown.
- Local/VS Code: `pip install -r requirements.txt`, place dataset under
  `data/raw/`, then `python -m src.train` (options: `--epochs-cnn`,
  `--epochs-mobilenet`, `--batch-size`, `--max-per-class`).
- If no real dataset is present, `src/data.py` generates a clearly labelled
  synthetic pattern dataset under `data/synthetic/` purely as a code
  smoke-test fallback; metrics from it are not meaningful and the run summary
  flags `synthetic_fallback_used: true`.

## 13. Limitations
- Single-image classification, not video: a normal blink can resemble Closed;
  production use needs temporal logic (e.g. eyes closed > ~1.5 s).
- Closed/Open are eye crops; yawn/no_yawn are full-face in-car images.
  Night driving, sunglasses and masks are not systematically tested.
- Local reported run is CPU-limited (capped epochs, frozen MobileNetV2 base,
  no fine-tuning). GPU training with more epochs and fine-tuning is expected
  to change (likely improve) metrics; the notebook is set up for that.
- Simulated fatigue session ordering; not a recorded real driving session.
- Prototype for academic purposes, not a certified vehicle safety system.

## 14. Future scope
Real-time webcam/video pipeline with face/eye landmark detection, temporal
alarm rules and buzzer integration, MobileNetV2 fine-tuning, larger and more
diverse dataset (night, glasses, multiple ethnicities/ages), TFLite/ONNX
quantization for edge deployment in vehicles.

## 15. Deliverables checklist
- [x] Organized dataset structure (`data/raw/extracted/train/<class>/`)
- [x] EDA (class distribution, samples, size/brightness stats)
- [x] Preprocessing + augmentation + stratified splits + balancing
- [x] Custom CNN and MobileNetV2 models, trained and saved (`models/*.keras`)
- [x] Evaluation: accuracy, precision/recall/F1, confusion matrices,
      curves, sample predictions, comparison (accuracy/time/generalization)
- [x] Decision fusion: 3-level fatigue
- [x] Fatigue progression curve + interval CSV + transitions
- [x] Google Colab notebook (end-to-end)
- [x] Streamlit deployment app
- [x] Documentation, simple Tanglish explanation, viva topics/Q&A

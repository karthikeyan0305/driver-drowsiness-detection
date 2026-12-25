# Driver Drowsiness Detection using Eye Closure and Yawning Analysis with Deep Learning

GUVI capstone project by Karthikeyan. A deep-learning system that classifies
driver eye/mouth images into **Closed / Open / no_yawn / yawn** and converts
the prediction into a **3-level fatigue score**:

| Level | Label | Trigger | Advice |
|---|---|---|---|
| 0 | Alert | Open eyes + no_yawn | Keep driving safely |
| 1 | Mild Fatigue | yawn | Take a short break |
| 2 | Severe Fatigue | Closed eyes | Stop safely and rest |

Two models are trained and compared: a **Custom CNN** (from scratch) and
**MobileNetV2 transfer learning** (ImageNet pre-trained, frozen base).

> Simple Tanglish explanation (non-IT style): `docs/EXPLANATION_SIMPLE_TANGLISH.md`
> Viva preparation: `docs/VIVA_TOPICS.md`
> Full documentation: `docs/DOCUMENTATION.md`

## Dataset

Exact dataset from the project document (Google Drive):
https://drive.google.com/file/d/1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__/view?usp=sharing

Downloaded archive: 161 MB, 2,900 JPG images, balanced classes —
Closed 726, Open 726, no_yawn 725, yawn 723.
Extracted to `data/raw/extracted/train/{Closed,Open,no_yawn,yawn}/`.
The raw dataset is **not** included in the project zip (161 MB); download it
from the Drive link above (the Colab notebook downloads it automatically),
or place it under `data/raw/` in the same layout.

## Results (real measured run on this machine — CPU)

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Best val accuracy | Generalization gap (val-test) | Training time | Epochs run |
|---|---|---|---|---|---|---|---|---|
| Custom CNN | 62.99% | 64.24% | 63.04% | 62.48% | 64.14% | +1.15 pts | 596 s | 5 of 10 (early stopping) |
| **MobileNetV2** | **91.26%** | **91.56%** | **91.26%** | **91.21%** | 89.89% | -1.38 pts | **394 s** | 8 of 8 |

MobileNetV2 is the best model: +28.3 accuracy points over the Custom CNN and
faster to train, because its ImageNet pre-trained features transfer well.
Test set: 435 images (Closed 109, Open 109, no_yawn 108, yawn 109).
Full dataset used (no subset): train 2,024 / validation 435 / test 435.

Full metrics: `outputs/reports/model_comparison.csv`,
`outputs/reports/results_summary.json`. Plots: `outputs/plots/`.
Training settings and limits are documented honestly in
`docs/DOCUMENTATION.md` (CPU run, limited epochs; Colab GPU run with more
epochs may differ).

## Project structure

```
driver-drowsiness-detection/
├── app.py                  # Streamlit deployment app
├── requirements.txt
├── data/
│   └── raw/                # downloaded dataset (archive.zip + extracted/)
├── docs/
│   ├── EXPLANATION_SIMPLE_TANGLISH.md
│   ├── VIVA_TOPICS.md
│   └── DOCUMENTATION.md
├── models/
│   ├── custom_cnn.keras
│   └── mobilenetv2.keras
├── notebooks/
│   └── Driver_Drowsiness_Detection.ipynb   # Google Colab notebook
├── outputs/
│   ├── plots/              # EDA, curves, confusion matrices, fatigue curve
│   └── reports/            # metrics JSON/CSV, histories, fatigue CSV
├── scripts/
│   └── build_notebook.py
└── src/
    ├── config.py           # paths, class order, constants
    ├── data.py             # dataset discovery, splits, tf.data pipeline
    ├── models.py           # Custom CNN + MobileNetV2 builders
    ├── fatigue.py          # decision fusion (3-level fatigue)
    ├── evaluate.py         # metrics, plots, fatigue simulation
    ├── train.py            # end-to-end training pipeline
    └── predict.py          # single-image prediction CLI
```

## How to run

### Google Colab (recommended for training)
1. Upload `notebooks/Driver_Drowsiness_Detection.ipynb` to Colab.
2. Runtime → Change runtime type → T4 GPU.
3. Run all cells. The notebook downloads the exact Drive dataset itself,
   trains both models, evaluates, plots the fatigue curve and saves models.

### VS Code / local
```bash
cd driver-drowsiness-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Put the dataset under data/raw/ (archive extracted so that
# data/raw/extracted/train/{Closed,Open,no_yawn,yawn}/ exists),
# or let the code fall back to a labelled synthetic smoke-test set.
python -m src.train                       # full training + evaluation
python -m src.train --max-per-class 300   # faster subset run
python -m src.predict path/to/image.jpg   # single-image prediction
```

### Streamlit deployment app
```bash
streamlit run app.py
```
Open the local URL, upload an eye-crop or driver-face image, choose a model, and see the
predicted class, confidence, fatigue level and advice.

## Method summary

- Preprocessing: resize 224×224, normalize 0–1, augmentation (horizontal
  flip, rotation, zoom, brightness) on training data only.
- Stratified split 70% train / 15% validation / 15% test; training set
  balanced by down-sampling to the smallest class.
- Custom CNN: 4 conv blocks (32/64/128/128) + BatchNorm + GAP + Dense 128 +
  Dropout 0.5 + softmax. Adam, Sparse Categorical Crossentropy.
- MobileNetV2: ImageNet weights, base frozen, GAP + Dense 128 + Dropout 0.3
  + softmax. Adam, Sparse Categorical Crossentropy.
- Evaluation: accuracy, macro precision/recall/F1, confusion matrices,
  training curves, sample predictions, training time, generalization gap.
- Fatigue progression: simulated session from real test images + best-model
  predictions, grouped into 10-frame intervals.

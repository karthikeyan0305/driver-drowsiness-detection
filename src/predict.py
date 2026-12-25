"""Predict one image from the command line.

    python -m src.predict path/to/image.jpg [--model models/mobilenetv2.keras]
"""
import argparse
import json

import numpy as np
from PIL import Image

from .config import CLASS_NAMES, IMG_SIZE, MODELS_DIR
from .fatigue import fatigue_from_probs


def predict_image(model, image) -> dict:
    """image: PIL Image. Returns class probabilities + fatigue decision."""
    img = image.convert("RGB").resize(IMG_SIZE)
    x = np.asarray(img, dtype=np.float32)[None] / 255.0
    probs = model.predict(x, verbose=0)[0]
    result = fatigue_from_probs(probs)
    result["probabilities"] = {c: float(p) for c, p in zip(CLASS_NAMES, probs)}
    return result


def load_model(path=None):
    import tensorflow as tf
    if path is None:
        # Prefer MobileNetV2 (usually the stronger model); fall back to CNN.
        for candidate in ("mobilenetv2.keras", "custom_cnn.keras"):
            if (MODELS_DIR / candidate).exists():
                path = MODELS_DIR / candidate
                break
    return tf.keras.models.load_model(path), str(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    model, path = load_model(args.model)
    print("Model:", path)
    print(json.dumps(predict_image(model, Image.open(args.image)), indent=2))

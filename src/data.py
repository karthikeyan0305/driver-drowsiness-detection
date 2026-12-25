"""Dataset discovery, EDA helpers, splits and tf.data pipelines.

Expected real-dataset layout (what the shared Drive zip contains):
    data/raw/extracted/train/{Closed,Open,no_yawn,yawn}/*.jpg
Also accepted: data/raw/train/... or data/raw/<anything>/train/...
If no real dataset is found, a clearly-labelled synthetic fallback is
generated under data/synthetic/ so the code can still be smoke-tested.
The synthetic images are simple drawn patterns - NOT real faces - and any
metrics from them are meaningless for the real task.
"""
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split

from .config import CLASS_NAMES, DATA_RAW, IMG_SIZE, SEED

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_dataset_root(raw_dir: Path = DATA_RAW):
    """Return the folder that directly contains the 4 class folders."""
    candidates = [raw_dir, raw_dir / "train", raw_dir / "extracted" / "train"]
    if raw_dir.exists():
        candidates += [p for p in raw_dir.rglob("*") if p.is_dir()]
    for cand in candidates:
        if all((cand / c).is_dir() for c in CLASS_NAMES):
            return cand
    return None


def collect_files(root: Path):
    files, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        for p in sorted((root / cls).iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                files.append(str(p))
                labels.append(idx)
    return files, labels


def make_synthetic_dataset(out_dir: Path, per_class: int = 60, seed: int = SEED):
    """Draw simple patterns per class. ONLY a code smoke-test fallback."""
    rng = random.Random(seed)
    for cls in CLASS_NAMES:
        d = out_dir / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img = Image.new("RGB", (224, 224), (rng.randint(180, 230),) * 3)
            dr = ImageDraw.Draw(img)
            cx, cy = 112 + rng.randint(-15, 15), 112 + rng.randint(-15, 15)
            if cls == "Open":
                dr.ellipse([cx - 60, cy - 30, cx + 60, cy + 30], fill=(255, 255, 255), outline=(0, 0, 0), width=4)
                dr.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(30, 30, 30))
            elif cls == "Closed":
                dr.line([cx - 60, cy, cx + 60, cy + 10], fill=(0, 0, 0), width=8)
            elif cls == "yawn":
                dr.ellipse([cx - 35, cy - 55, cx + 35, cy + 55], fill=(90, 20, 20), outline=(0, 0, 0), width=4)
            else:  # no_yawn
                dr.line([cx - 55, cy, cx + 55, cy], fill=(150, 60, 60), width=7)
            img.save(d / f"synthetic_{i:03d}.jpg")
    return out_dir


def load_dataset(max_per_class=None, seed: int = SEED):
    """Return dict with splits. Stratified 70% train / 15% val / 15% test."""
    root = find_dataset_root()
    synthetic = False
    if root is None:
        root = make_synthetic_dataset(DATA_RAW.parent / "synthetic")
        synthetic = True
    files, labels = collect_files(root)
    if max_per_class:
        rng = random.Random(seed)
        keep = []
        for idx in range(len(CLASS_NAMES)):
            idxs = [i for i, y in enumerate(labels) if y == idx]
            rng.shuffle(idxs)
            keep += idxs[:max_per_class]
        files = [files[i] for i in sorted(keep)]
        labels = [labels[i] for i in sorted(keep)]

    f_train, f_tmp, y_train, y_tmp = train_test_split(
        files, labels, test_size=0.30, stratify=labels, random_state=seed)
    f_val, f_test, y_val, y_test = train_test_split(
        f_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)

    # Balance the training set by down-sampling every class to the smallest
    # class count (the real dataset is already almost perfectly balanced).
    rng = random.Random(seed)
    min_count = min(y_train.count(i) for i in range(len(CLASS_NAMES)))
    balanced = []
    for idx in range(len(CLASS_NAMES)):
        idxs = [i for i, y in enumerate(y_train) if y == idx]
        rng.shuffle(idxs)
        balanced += idxs[:min_count]
    f_train = [f_train[i] for i in sorted(balanced)]
    y_train = [y_train[i] for i in sorted(balanced)]

    return {
        "root": str(root), "synthetic": synthetic,
        "all_files": files, "all_labels": labels,
        "train": (f_train, y_train), "val": (f_val, y_val), "test": (f_test, y_test),
    }


def build_tf_dataset(files, labels, batch_size=32, training=False, seed=SEED):
    """Resize to 224x224 and normalize pixels to 0-1.

    Training set additionally gets augmentation: horizontal flip, small
    rotation, zoom and brightness change (Keras preprocessing layers).
    """
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((files, labels))

    def load(path, label):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32) / 255.0  # normalize 0-1
        img.set_shape((*IMG_SIZE, 3))
        return img, label

    if training:
        ds = ds.shuffle(len(files), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    if training:
        augment = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.04, seed=seed),   # ~ +/-14 degrees
            tf.keras.layers.RandomZoom(0.10, seed=seed),
            tf.keras.layers.RandomBrightness(0.20, value_range=(0.0, 1.0), seed=seed),
        ], name="augmentation")
        ds = ds.map(lambda x, y: (augment(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def class_counts(labels):
    return {CLASS_NAMES[i]: int(labels.count(i)) for i in range(len(CLASS_NAMES))}

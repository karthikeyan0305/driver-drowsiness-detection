"""Evaluation: metrics, confusion matrix, plots, sample predictions,
and the simulated fatigue-progression session."""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

from .config import CLASS_NAMES, FATIGUE_LEVELS, IMG_SIZE, SEED
from .fatigue import CLASS_TO_FATIGUE, group_fatigue_curve


def predict_files(model, files, batch_size=32):
    import tensorflow as tf
    probs = []
    for start in range(0, len(files), batch_size):
        batch = []
        for path in files[start:start + batch_size]:
            img = Image.open(path).convert("RGB").resize(IMG_SIZE)
            batch.append(np.asarray(img, dtype=np.float32) / 255.0)
        probs.append(model.predict(np.stack(batch), verbose=0))
    return np.concatenate(probs)


def evaluate_model(model, files, labels):
    probs = predict_files(model, files)
    pred = probs.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, pred, average="macro", zero_division=0)
    report = classification_report(labels, pred, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "per_class": {c: {k: float(report[c][k]) for k in
                          ("precision", "recall", "f1-score", "support")}
                      for c in CLASS_NAMES},
        "confusion_matrix": confusion_matrix(labels, pred).tolist(),
    }
    return metrics, probs, pred


def plot_class_distribution(counts: dict, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.keys(), counts.values(), color=["#c0392b", "#27ae60", "#2980b9", "#f39c12"])
    ax.set_title("Dataset class distribution")
    ax.set_ylabel("Images")
    for i, v in enumerate(counts.values()):
        ax.text(i, v + 8, str(v), ha="center")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_sample_grid(files, labels, out: Path, seed=SEED):
    rng = random.Random(seed)
    fig, axes = plt.subplots(4, 4, figsize=(9, 9))
    for row, cls in enumerate(CLASS_NAMES):
        idxs = [i for i, y in enumerate(labels) if y == row]
        for col, i in enumerate(rng.sample(idxs, min(4, len(idxs)))):
            axes[row][col].imshow(Image.open(files[i]).convert("RGB"))
            axes[row][col].set_title(cls, fontsize=10)
            axes[row][col].axis("off")
    fig.suptitle("Sample images per class")
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def plot_history(history: dict, title: str, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["accuracy"], label="train")
    axes[0].plot(history["val_accuracy"], label="validation")
    axes[0].set_title(f"{title} - accuracy"); axes[0].set_xlabel("Epoch")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(history["loss"], label="train")
    axes[1].plot(history["val_loss"], label="validation")
    axes[1].set_title(f"{title} - loss"); axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_confusion(cm, title: str, out: Path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30, ha="left")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{title} - confusion matrix (test set)")
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_sample_predictions(files, labels, pred, probs, out: Path, seed=SEED, n=12):
    rng = random.Random(seed)
    idxs = rng.sample(range(len(files)), min(n, len(files)))
    cols = 4
    rows = int(np.ceil(len(idxs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3 * rows))
    for ax, i in zip(np.array(axes).flatten(), idxs):
        ax.imshow(Image.open(files[i]).convert("RGB").resize(IMG_SIZE))
        ok = pred[i] == labels[i]
        ax.set_title(f"True: {CLASS_NAMES[labels[i]]}\nPred: {CLASS_NAMES[pred[i]]} "
                     f"({probs[i][pred[i]]:.0%})", fontsize=9,
                     color="green" if ok else "red")
        ax.axis("off")
    for ax in np.array(axes).flatten()[len(idxs):]:
        ax.axis("off")
    fig.suptitle("Sample test predictions")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def plot_model_comparison(rows, out: Path):
    names = [r["model"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(names, [r["test_accuracy"] * 100 for r in rows], color=["#2980b9", "#27ae60"])
    axes[0].set_ylabel("Test accuracy (%)"); axes[0].set_ylim(0, 100)
    axes[0].set_title("Test accuracy comparison")
    axes[1].bar(names, [r["training_seconds"] for r in rows], color=["#2980b9", "#27ae60"])
    axes[1].set_ylabel("Training time (seconds)")
    axes[1].set_title("Training time comparison")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def simulate_fatigue_session(test_files, test_labels, test_pred, out_plot: Path,
                             out_csv: Path, seed=SEED):
    """Simulated sequential driving session built from REAL test images and
    the best model's REAL predictions on them, ordered to tell the story:
    alert segment -> yawning segment -> eyes-closed segment. Frames are
    grouped into 10-frame time intervals to draw the progression curve."""
    rng = random.Random(seed)
    by_true = {cls: [i for i, y in enumerate(test_labels) if CLASS_NAMES[y] == cls]
               for cls in CLASS_NAMES}

    def pick(cls, n):
        pool = by_true[cls][:]
        rng.shuffle(pool)
        return [pool[i % len(pool)] for i in range(n)]

    sequence_idx = (
        pick("Open", 30) + pick("no_yawn", 30) +          # frames 0-59   alert
        pick("yawn", 45) + pick("Open", 15) +             # frames 60-119 mild
        pick("Closed", 50) + pick("yawn", 10)             # frames 120-179 severe
    )
    # Shuffle inside each segment so it does not look artificially blocked.
    segments = [sequence_idx[:60], sequence_idx[60:120], sequence_idx[120:]]
    sequence_idx = [i for seg in segments for i in rng.sample(seg, len(seg))]

    frame_levels = [CLASS_TO_FATIGUE[CLASS_NAMES[test_pred[i]]] for i in sequence_idx]
    intervals, means, dominants = group_fatigue_curve(frame_levels, frames_per_interval=10)

    transitions = []
    for k in range(1, len(dominants)):
        if dominants[k] != dominants[k - 1]:
            transitions.append({
                "interval": k, "frame": k * 10,
                "from": FATIGUE_LEVELS[dominants[k - 1]],
                "to": FATIGUE_LEVELS[dominants[k]],
            })

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(range(len(frame_levels)), frame_levels, color="#bdc3c7", linewidth=1,
            label="Per-frame fatigue level")
    centers = [i * 10 + 5 for i in intervals]
    ax.plot(centers, means, color="#c0392b", linewidth=2.5, marker="o",
            label="Mean fatigue per 10-frame interval")
    ax.axhspan(-0.2, 0.5, color="#27ae60", alpha=0.10)
    ax.axhspan(0.5, 1.5, color="#f39c12", alpha=0.12)
    ax.axhspan(1.5, 2.2, color="#c0392b", alpha=0.10)
    ax.set_yticks([0, 1, 2], ["0 Alert", "1 Mild Fatigue", "2 Severe Fatigue"])
    ax.set_xlabel("Frame number (simulated session)")
    ax.set_ylabel("Fatigue level")
    ax.set_title("Fatigue progression curve (simulated session, real test predictions)")
    ax.legend(loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_plot, dpi=150); plt.close(fig)

    with open(out_csv, "w") as f:
        f.write("interval,start_frame,end_frame,mean_fatigue,dominant_level,dominant_label\n")
        for i, mean, dom in zip(intervals, means, dominants):
            f.write(f"{i},{i*10},{i*10+9},{mean:.3f},{dom},{FATIGUE_LEVELS[dom]}\n")
    return {"transitions": transitions, "interval_means": means,
            "interval_dominant": dominants, "n_frames": len(frame_levels)}

"""End-to-end training + evaluation pipeline.

Examples:
    python -m src.train                          # full run (defaults below)
    python -m src.train --epochs-cnn 15 --epochs-mobilenet 10
    python -m src.train --max-per-class 300      # smaller/faster subset
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .config import (CLASS_NAMES, MODELS_DIR, PLOTS_DIR, REPORTS_DIR, SEED)
from .data import build_tf_dataset, class_counts, load_dataset
from .evaluate import (evaluate_model, plot_class_distribution,
                       plot_confusion, plot_history, plot_model_comparison,
                       plot_sample_grid, plot_sample_predictions,
                       simulate_fatigue_session)
from .models import build_custom_cnn, build_mobilenetv2


def eda(data):
    files, labels = data["all_files"], data["all_labels"]
    counts = class_counts(labels)
    plot_class_distribution(counts, PLOTS_DIR / "class_distribution.png")
    plot_sample_grid(files, labels, PLOTS_DIR / "sample_images.png")
    sizes, brightness = [], []
    for path in files[::10]:  # every 10th image keeps EDA fast
        with Image.open(path) as img:
            sizes.append(img.size)
            brightness.append(float(np.asarray(img.convert("L"), dtype=np.float32).mean()))
    stats = {
        "total_images": len(files),
        "class_counts": counts,
        "sampled_for_size_stats": len(sizes),
        "width_min": min(s[0] for s in sizes), "width_max": max(s[0] for s in sizes),
        "height_min": min(s[1] for s in sizes), "height_max": max(s[1] for s in sizes),
        "mean_brightness_0_255": round(float(np.mean(brightness)), 2),
        "most_common_size": str(Counter(sizes).most_common(1)[0][0]),
    }
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(stats, indent=2))
    return stats


def train_one(name, builder, epochs, train_ds, val_ds, test_files, test_labels):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    model = builder()
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=2, min_lr=1e-5),
    ]
    start = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        callbacks=callbacks, verbose=2)
    training_seconds = time.time() - start

    model_path = MODELS_DIR / f"{name}.keras"
    model.save(model_path)
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (REPORTS_DIR / f"{name}_history.json").write_text(json.dumps(hist, indent=2))
    plot_history(hist, name, PLOTS_DIR / f"{name}_training_curves.png")

    metrics, probs, pred = evaluate_model(model, test_files, test_labels)
    plot_confusion(metrics["confusion_matrix"], name,
                   PLOTS_DIR / f"{name}_confusion_matrix.png")
    plot_sample_predictions(test_files, test_labels, pred, probs,
                            PLOTS_DIR / f"{name}_sample_predictions.png")
    # Generalization gap: best validation accuracy vs test accuracy.
    metrics.update({
        "model": name,
        "model_file": str(model_path),
        "epochs_requested": epochs,
        "epochs_run": len(hist["loss"]),
        "training_seconds": round(training_seconds, 1),
        "best_val_accuracy": float(max(hist["val_accuracy"])),
        "generalization_gap_val_minus_test": float(max(hist["val_accuracy"]) - metrics["accuracy"]),
        "trainable_params": int(sum(int(np.prod(w.shape)) for w in model.trainable_weights)),
        "total_params": int(model.count_params()),
    })
    (REPORTS_DIR / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return model, metrics, probs, pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-cnn", type=int, default=12)
    parser.add_argument("--epochs-mobilenet", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="Cap images per class (subset run). Default: use all.")
    args = parser.parse_args()

    for d in (MODELS_DIR, PLOTS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    data = load_dataset(max_per_class=args.max_per_class)
    print(f"Dataset root: {data['root']}  synthetic={data['synthetic']}")
    for split in ("train", "val", "test"):
        print(split, class_counts(data[split][1]))

    stats = eda(data)
    print("EDA:", json.dumps(stats, indent=2))

    train_ds = build_tf_dataset(*data["train"], batch_size=args.batch_size, training=True)
    val_ds = build_tf_dataset(*data["val"], batch_size=args.batch_size)
    test_files, test_labels = data["test"]

    results = {}
    for name, builder, epochs in [
        ("custom_cnn", build_custom_cnn, args.epochs_cnn),
        ("mobilenetv2", build_mobilenetv2, args.epochs_mobilenet),
    ]:
        print(f"\n===== Training {name} (max {epochs} epochs) =====")
        model, metrics, probs, pred = train_one(
            name, builder, epochs, train_ds, val_ds, test_files, test_labels)
        results[name] = (model, metrics, probs, pred)
        print(f"{name}: test accuracy={metrics['accuracy']:.4f} "
              f"macro-F1={metrics['macro_f1']:.4f} time={metrics['training_seconds']}s")

    comparison = [{
        "model": name,
        "test_accuracy": m["accuracy"],
        "macro_precision": m["macro_precision"],
        "macro_recall": m["macro_recall"],
        "macro_f1": m["macro_f1"],
        "best_val_accuracy": m["best_val_accuracy"],
        "generalization_gap_val_minus_test": m["generalization_gap_val_minus_test"],
        "training_seconds": m["training_seconds"],
        "epochs_run": m["epochs_run"],
        "total_params": m["total_params"],
        "trainable_params": m["trainable_params"],
    } for name, (_, m, _, _) in results.items()]
    with open(REPORTS_DIR / "model_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison[0].keys()))
        writer.writeheader(); writer.writerows(comparison)
    plot_model_comparison(comparison, PLOTS_DIR / "model_comparison.png")

    best_name = max(results, key=lambda n: results[n][1]["accuracy"])
    fatigue = simulate_fatigue_session(
        test_files, test_labels, results[best_name][3],
        PLOTS_DIR / "fatigue_progression_curve.png",
        REPORTS_DIR / "fatigue_progression.csv")

    summary = {
        "dataset_root": data["root"], "synthetic_fallback_used": data["synthetic"],
        "max_per_class": args.max_per_class,
        "split_counts": {s: class_counts(data[s][1]) for s in ("train", "val", "test")},
        "eda": stats, "comparison": comparison,
        "best_model": best_name, "fatigue_simulation": fatigue,
    }
    (REPORTS_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nBest model:", best_name)
    print("Fatigue transitions:", fatigue["transitions"])
    print("Saved reports to", REPORTS_DIR)


if __name__ == "__main__":
    main()

"""Two models compared in this project.

1. Custom CNN      - built from scratch, learns everything from our data.
2. MobileNetV2     - transfer learning: a model pre-trained on ImageNet
                     (millions of images), base frozen, only a small new
                     classification head is trained on our data.
Both take 224x224x3 images normalized to 0-1 and output 4 class scores.
"""
import tensorflow as tf
from tensorflow.keras import layers, models

from .config import CLASS_NAMES, IMG_SIZE


def build_custom_cnn(learning_rate: float = 1e-3):
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization(momentum=0.85)(x)
    x = layers.MaxPooling2D()(x)                       # 224 -> 112
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization(momentum=0.85)(x)
    x = layers.MaxPooling2D()(x)                       # 112 -> 56
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization(momentum=0.85)(x)
    x = layers.MaxPooling2D()(x)                       # 56 -> 28
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization(momentum=0.85)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = models.Model(inputs, outputs, name="custom_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def build_mobilenetv2(learning_rate: float = 1e-3, fine_tune_layers: int = 0):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False  # freeze the pre-trained base
    if fine_tune_layers > 0:
        # Optional phase 2 (used in Colab): unfreeze the last N layers.
        base.trainable = True
        for layer in base.layers[:-fine_tune_layers]:
            layer.trainable = False

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    # Our pipeline normalizes to 0-1; MobileNetV2 expects -1..1.
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="to_mobilenet_range")(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = models.Model(inputs, outputs, name="mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model

"""Modular Keras model builders for Team 8 (Dense, Baseline CNN, Experiments a/b/c, Shift-Robust CNN)."""

from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_dense_model(num_classes: int = 10, hidden_units=(128, 64), name: str = "Dense_Model"):
    model_layers = [layers.Input(shape=(28, 28, 1)), layers.Flatten()]
    for u in hidden_units:
        model_layers.append(layers.Dense(u, activation="relu"))
    model_layers.append(layers.Dense(num_classes, activation="softmax"))
    model = keras.Sequential(model_layers, name=name)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_cnn_model(
    num_classes: int = 10,
    filters_1: int = 16,
    add_second_block: bool = False,
    dense_units: int = 64,
    use_shift_augmentation: bool = False,
    optimizer="adam",
    name: str = "CNN_Model",
):
    model_layers = [layers.Input(shape=(28, 28, 1))]
    if use_shift_augmentation:
        model_layers.append(
            layers.RandomTranslation(height_factor=0.15, width_factor=0.15, fill_mode="constant", fill_value=0.0)
        )
    model_layers.extend([
        layers.Conv2D(filters_1, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
    ])
    if add_second_block:
        model_layers.extend([
            layers.Conv2D(filters_1 * 2, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
        ])
    model_layers.extend([
        layers.Flatten(),
        layers.Dense(dense_units, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model = keras.Sequential(model_layers, name=name)
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_regularized_dense(num_classes: int = 10, name: str = "Regularized_Fixed_Model"):
    model = keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Flatten(),
        layers.Dense(512, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.4),
        layers.Dense(512, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.4),
        layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ], name=name)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

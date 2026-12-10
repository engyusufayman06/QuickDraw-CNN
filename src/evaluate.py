"""Evaluation helpers: zero-padded shift test (0, 2, 4 px), Gradient Saliency Maps, and 64-D embeddings."""

import numpy as np
import tensorflow as tf


def shift_images(X: np.ndarray, shift_px: int) -> np.ndarray:
    """Shift (N, 28, 28, 1) images right and down by shift_px pixels with black zero-padding."""
    if shift_px == 0:
        return X
    shifted = np.zeros_like(X)
    shifted[:, shift_px:, shift_px:, :] = X[:, :-shift_px, :-shift_px, :]
    return shifted


def run_shift_test(model, X_eval: np.ndarray, y_eval: np.ndarray, shifts=(0, 2, 4)) -> dict:
    """Evaluate a Keras model across specified pixel shifts."""
    results = {}
    for s in shifts:
        _, acc = model.evaluate(shift_images(X_eval, s), y_eval, batch_size=256, verbose=0)
        results[s] = float(acc)
    return results


def compute_saliency_map(model, img_single: np.ndarray, class_idx: int) -> np.ndarray:
    """Compute normalized |d(score_class)/d(pixel)| gradient saliency map for a single (1, 28, 28, 1) image."""
    img_tensor = tf.convert_to_tensor(img_single, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        preds = model(img_tensor, training=False)
        target = preds[0, class_idx]
    grads = tape.gradient(target, img_tensor)[0, :, :, 0].numpy()
    sal = np.abs(grads)
    return sal / (sal.max() + 1e-8)


def extract_penultimate_features(model, X_data: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Extract penultimate-layer embeddings safely across Keras 2 and Keras 3."""
    feats = []
    for start in range(0, len(X_data), batch_size):
        x_batch = tf.convert_to_tensor(X_data[start : start + batch_size], dtype=tf.float32)
        for layer in model.layers[:-1]:
            x_batch = layer(x_batch, training=False)
        feats.append(x_batch.numpy())
    return np.concatenate(feats, axis=0)

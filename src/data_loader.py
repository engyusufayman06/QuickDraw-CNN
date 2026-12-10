"""Dataset loading, stratified split-first preprocessing, and external image helper."""

import os
import struct
import urllib.request
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

CATEGORIES = [
    "apple", "car", "cat", "clock", "dog",
    "fish", "house", "star", "tree", "umbrella",
]


def download_quickdraw_subset(category: str, data_dir: str = "data/raw", n_samples: int = 5000) -> str:
    """Download the first n_samples (28x28 uint8) of a Quick, Draw! category."""
    os.makedirs(data_dir, exist_ok=True)
    out_path = os.path.join(data_dir, f"{category}.npy")
    if os.path.exists(out_path):
        return out_path
    url = f"https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{category}.npy"
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n_samples * 784 + 4096}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
    major = raw[6]
    header_len = struct.unpack("<H" if major == 1 else "<I", raw[8 : (10 if major == 1 else 12)])[0]
    header_end = (10 if major == 1 else 12) + header_len
    arr = np.frombuffer(raw[header_end : header_end + n_samples * 784], dtype=np.uint8).reshape(n_samples, 784).copy()
    np.save(out_path, arr)
    return out_path


def load_and_split(data_dir: str = "data/raw", n_samples: int = 5000, test_size: float = 0.2, seed: int = 42):
    """Load raw bitmaps, split FIRST (anti-leakage), then scale to [0, 1] and reshape to (N, 28, 28, 1)."""
    X_list, y_list = [], []
    for idx, cat in enumerate(CATEGORIES):
        path = download_quickdraw_subset(cat, data_dir=data_dir, n_samples=n_samples)
        arr = np.load(path)[:n_samples]
        X_list.append(arr)
        y_list.append(np.full(len(arr), idx, dtype=np.int64))

    X_raw = np.concatenate(X_list, axis=0)
    y_raw = np.concatenate(y_list, axis=0)

    X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
        X_raw, y_raw, test_size=test_size, random_state=seed, stratify=y_raw
    )
    X_train = (X_tr_raw.astype("float32") / 255.0).reshape(-1, 28, 28, 1)
    X_test = (X_te_raw.astype("float32") / 255.0).reshape(-1, 28, 28, 1)
    return X_train, X_test, y_train, y_test


def load_image(path: str, invert: bool = True) -> np.ndarray:
    """Prepare an external internet image identically to the assignment helper."""
    img = Image.open(path).convert("L").resize((28, 28))
    x = np.array(img, dtype="float32") / 255.0
    if invert:
        x = 1.0 - x
    return x.reshape(1, 28, 28, 1)

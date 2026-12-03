"""
Shared dataset management and NumPy MLP training utilities for the ISL recognition system.
Used by both `build_islrtc_dataset.py` and Admin-only in-website training endpoints.
"""

import csv
import math
import re
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
WEIGHTS_PATH = BASE_DIR / "alphabet_weights.npz"
CM_PATH = BASE_DIR / "confusion_matrix.csv"
LABELS_PATH = BASE_DIR / "labels.txt"


def csv_header() -> list[str]:
    header = ["label"]
    for side in ("left", "right"):
        for idx in range(21):
            header.extend([f"{side}_x{idx}", f"{side}_y{idx}", f"{side}_z{idx}"])
    return header


def normalize_label(raw_label: str) -> str:
    cleaned = re.sub(r"\s+", " ", (raw_label or "").strip().upper())
    if not cleaned or not re.match(r"^[A-Z0-9 _-]{1,32}$", cleaned):
        raise ValueError("Label must be 1-32 alphanumeric/space/underscore/hyphen characters.")
    return cleaned


def append_landmark_sample(label: str, feature_vector: list[float]) -> int:
    """Appends a 126-float feature vector to dataset/<LABEL>/<LABEL>.csv and returns new sample count."""
    norm_label = normalize_label(label)
    if len(feature_vector) != 126:
        raise ValueError(f"Expected 126 features, got {len(feature_vector)}")

    letter_dir = DATASET_DIR / norm_label
    letter_dir.mkdir(parents=True, exist_ok=True)
    csv_path = letter_dir / f"{norm_label}.csv"

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    row = [norm_label] + [round(float(v), 5) for v in feature_vector]
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(csv_header())
        writer.writerow(row)

    return count_label_samples(csv_path)


def count_label_samples(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with open(csv_path, "r", encoding="utf-8") as f:
        lines = sum(1 for _ in f)
    return max(0, lines - 1)


def get_dataset_summary() -> list[dict]:
    """Returns sorted per-label sample counts from dataset/<LABEL>/<LABEL>.csv."""
    if not DATASET_DIR.exists():
        return []
    summary = []
    for sub in sorted(DATASET_DIR.iterdir()):
        if not sub.is_dir() or sub.name.lower() == "words":
            continue
        csv_path = sub / f"{sub.name}.csv"
        if csv_path.exists():
            cnt = count_label_samples(csv_path)
            if cnt > 0:
                summary.append({"label": sub.name, "samples": cnt})
    return summary


def load_dataset_arrays() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Loads all non-empty label CSVs from dataset/ into (X, y, labels)."""
    if not DATASET_DIR.exists():
        raise ValueError("Dataset directory does not exist.")

    labels = []
    X_rows = []
    y_rows = []

    for sub in sorted(DATASET_DIR.iterdir()):
        if not sub.is_dir() or sub.name.lower() == "words":
            continue
        csv_path = sub / f"{sub.name}.csv"
        if not csv_path.exists():
            continue
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = list(csv.reader(f))
        if len(reader) <= 1:
            continue

        class_idx = len(labels)
        labels.append(sub.name)
        for row in reader[1:]:
            if len(row) >= 127:
                X_rows.append([float(v) for v in row[1:127]])
                y_rows.append(class_idx)

    if not labels or not X_rows:
        raise ValueError("No training samples found in dataset/.")

    return (
        np.array(X_rows, dtype=np.float32),
        np.array(y_rows, dtype=np.int32),
        labels,
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def train_mlp_from_arrays(
    X: np.ndarray,
    y: np.ndarray,
    labels: list[str],
    epochs: int = 220,
    lr: float = 0.004,
) -> dict:
    """
    Trains a 126 -> 128 -> 64 -> num_classes MLP with Adam, writes alphabet_weights.npz,
    labels.txt, and confusion_matrix.csv, and returns evaluation metrics.
    """
    num_classes = len(labels)
    if num_classes < 2:
        raise ValueError("At least 2 sign classes with samples are required to train.")

    rng = np.random.default_rng(123)
    train_idx, test_idx = [], []
    for c in range(num_classes):
        idxs = np.where(y == c)[0]
        rng.shuffle(idxs)
        split = max(1, int(0.8 * len(idxs))) if len(idxs) > 1 else 1
        train_idx.extend(idxs[:split])
        test_idx.extend(idxs[split:] if split < len(idxs) else idxs[:1])

    X_train, y_train = X[np.array(train_idx)], y[np.array(train_idx)]
    X_test, y_test = X[np.array(test_idx)], y[np.array(test_idx)]

    params = {
        "W1": rng.normal(0, math.sqrt(2.0 / 126), (126, 128)).astype(np.float32),
        "b1": np.zeros(128, dtype=np.float32),
        "W2": rng.normal(0, math.sqrt(2.0 / 128), (128, 64)).astype(np.float32),
        "b2": np.zeros(64, dtype=np.float32),
        "W3": rng.normal(0, math.sqrt(2.0 / 64), (64, num_classes)).astype(np.float32),
        "b3": np.zeros(num_classes, dtype=np.float32),
    }

    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    l2_reg = 1e-4
    batch_size = 64
    step = 0

    for _ in range(epochs):
        perm = rng.permutation(len(X_train))
        for start in range(0, len(X_train), batch_size):
            batch = perm[start : start + batch_size]
            xb, yb = X_train[batch], y_train[batch]
            bs = len(xb)

            z1 = xb @ params["W1"] + params["b1"]
            a1 = np.maximum(0.0, z1)
            z2 = a1 @ params["W2"] + params["b2"]
            a2 = np.maximum(0.0, z2)
            probs = _softmax(a2 @ params["W3"] + params["b3"])

            dlogits = probs.copy()
            dlogits[np.arange(bs), yb] -= 1.0
            dlogits /= bs

            grads = {
                "W3": a2.T @ dlogits + l2_reg * params["W3"],
                "b3": np.sum(dlogits, axis=0),
            }
            da2 = dlogits @ params["W3"].T
            dz2 = da2 * (z2 > 0)
            grads["W2"] = a1.T @ dz2 + l2_reg * params["W2"]
            grads["b2"] = np.sum(dz2, axis=0)
            da1 = dz2 @ params["W2"].T
            dz1 = da1 * (z1 > 0)
            grads["W1"] = xb.T @ dz1 + l2_reg * params["W1"]
            grads["b1"] = np.sum(dz1, axis=0)

            step += 1
            for k in params:
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * (grads[k] ** 2)
                m_hat = m[k] / (1 - beta1 ** step)
                v_hat = v[k] / (1 - beta2 ** step)
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(x_in):
        a1 = np.maximum(0.0, x_in @ params["W1"] + params["b1"])
        a2 = np.maximum(0.0, a1 @ params["W2"] + params["b2"])
        return _softmax(a2 @ params["W3"] + params["b3"])

    test_preds = np.argmax(predict(X_test), axis=1)
    test_acc = round(float(np.mean(test_preds == y_test)) * 100.0, 2)

    full_preds = np.argmax(predict(X), axis=1)
    full_acc = round(float(np.mean(full_preds == y)) * 100.0, 2)

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(labels) + "\n")

    np.savez(WEIGHTS_PATH, **params)

    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for yt, yp in zip(y, full_preds):
        cm[yt, yp] += 1

    with open(CM_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Actual\\Predicted"] + labels)
        for idx, label in enumerate(labels):
            writer.writerow([label] + cm[idx].tolist())

    return {
        "classes_count": num_classes,
        "labels": labels,
        "total_samples": int(len(X)),
        "test_samples": int(len(X_test)),
        "test_accuracy": test_acc,
        "full_accuracy": full_acc,
    }


def train_from_dataset_dir(epochs: int = 220) -> dict:
    X, y, labels = load_dataset_arrays()
    return train_mlp_from_arrays(X, y, labels, epochs=epochs)


"""
Shared dataset management and NumPy MLP training utilities
for static A-Z ISL recognition.

Used by build_islrtc_dataset.py and admin training endpoints.
"""

import csv
import math
import os
import re
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
WEIGHTS_PATH = BASE_DIR / "alphabet_weights.npz"
CM_PATH = BASE_DIR / "confusion_matrix.csv"
LABELS_PATH = BASE_DIR / "labels.txt"

INPUT_FEATURES = 126
HIDDEN_1 = 128
HIDDEN_2 = 64
DEFAULT_EPOCHS = 100
BATCH_SIZE = 32


def csv_header() -> list[str]:
    header = ["label"]
    for side in ("left", "right"):
        for idx in range(21):
            header.extend([
                f"{side}_x{idx}",
                f"{side}_y{idx}",
                f"{side}_z{idx}",
            ])
    return header


def normalize_label(raw_label: str) -> str:
    cleaned = re.sub(
        r"\s+",
        " ",
        (raw_label or "").strip().upper(),
    )

    if not cleaned or not re.match(
        r"^[A-Z0-9 _-]{1,32}$",
        cleaned,
    ):
        raise ValueError(
            "Label must be 1-32 alphanumeric/space/underscore/hyphen characters."
        )

    return cleaned


def append_landmark_sample(
    label: str,
    feature_vector: list[float],
) -> int:
    norm_label = normalize_label(label)

    if len(feature_vector) != INPUT_FEATURES:
        raise ValueError(
            f"Expected 126 features, got {len(feature_vector)}"
        )

    values = [float(v) for v in feature_vector]

    if not np.all(np.isfinite(values)):
        raise ValueError("Feature vector contains invalid values.")

    letter_dir = DATASET_DIR / norm_label
    letter_dir.mkdir(parents=True, exist_ok=True)

    csv_path = letter_dir / f"{norm_label}.csv"

    write_header = (
        not csv_path.exists()
        or csv_path.stat().st_size == 0
    )

    row = [norm_label] + [
        round(v, 5) for v in values
    ]

    with open(
        csv_path,
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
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
    if not DATASET_DIR.exists():
        return []

    summary = []

    for sub in sorted(DATASET_DIR.iterdir()):
        if not sub.is_dir() or sub.name.lower() == "words":
            continue

        csv_path = sub / f"{sub.name}.csv"

        if csv_path.exists():
            count = count_label_samples(csv_path)

            if count > 0:
                summary.append({
                    "label": sub.name,
                    "samples": count,
                })

    return summary


def load_dataset_arrays():
    """
    Reads existing CSV files without loading each complete CSV
    into an additional list of rows.
    """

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

        class_features = []

        with open(
            csv_path,
            "r",
            encoding="utf-8",
        ) as f:
            reader = csv.reader(f)
            next(reader, None)

            for row in reader:
                if len(row) < INPUT_FEATURES + 1:
                    continue

                try:
                    values = [
                        float(v)
                        for v in row[1:INPUT_FEATURES + 1]
                    ]
                except (TypeError, ValueError):
                    continue

                if len(values) != INPUT_FEATURES:
                    continue

                if not np.all(np.isfinite(values)):
                    continue

                class_features.append(values)

        if not class_features:
            continue

        class_idx = len(labels)
        labels.append(sub.name)

        X_rows.extend(class_features)
        y_rows.extend(
            [class_idx] * len(class_features)
        )

    if len(labels) < 2 or not X_rows:
        raise ValueError(
            "At least two sign classes with valid training samples are required."
        )

    X = np.asarray(X_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.int32)

    return X, y, labels


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(
        logits,
        axis=1,
        keepdims=True,
    )

    exp_vals = np.exp(shifted)

    return exp_vals / np.maximum(
        np.sum(exp_vals, axis=1, keepdims=True),
        1e-12,
    )


def _save_text_atomic(path: Path, content: str):
    temp_path = path.with_name(path.name + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        f.write(content)

    os.replace(temp_path, path)


def _save_weights_atomic(params: dict):
    temp_path = WEIGHTS_PATH.with_name(
        WEIGHTS_PATH.name + ".tmp"
    )

    with open(temp_path, "wb") as f:
        np.savez(f, **params)

    os.replace(temp_path, WEIGHTS_PATH)


def _save_confusion_matrix_atomic(
    matrix: np.ndarray,
    labels: list[str],
):
    temp_path = CM_PATH.with_name(
        CM_PATH.name + ".tmp"
    )

    with open(
        temp_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)

        writer.writerow(["Actual\\Predicted"] + labels)

        for idx, label in enumerate(labels):
            writer.writerow([
                label,
                *matrix[idx].tolist(),
            ])

    os.replace(temp_path, CM_PATH)


def train_mlp_from_arrays(
    X: np.ndarray,
    y: np.ndarray,
    labels: list[str],
    epochs: int = DEFAULT_EPOCHS,
    lr: float = 0.004,
) -> dict:
    """
    Trains a 126 -> 128 -> 64 -> classes NumPy MLP.

    The original A-Z dataset CSV files are read-only during training.
    """

    if X.ndim != 2 or X.shape[1] != INPUT_FEATURES:
        raise ValueError("Training data must contain 126 features.")

    if len(X) != len(y):
        raise ValueError("Feature and label counts do not match.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Training data contains invalid feature values.")

    num_classes = len(labels)

    if num_classes < 2:
        raise ValueError("At least two sign classes are required.")

    if len(X) < 2:
        raise ValueError("Not enough samples to train the model.")

    epochs = max(1, min(int(epochs), 220))

    rng = np.random.default_rng(123)

    train_idx = []
    test_idx = []

    for class_idx in range(num_classes):
        indices = np.where(y == class_idx)[0]
        rng.shuffle(indices)

        if len(indices) == 0:
            raise ValueError(
                f"No training samples found for {labels[class_idx]}."
            )

        if len(indices) >= 2:
            split = max(
                1,
                min(
                    len(indices) - 1,
                    int(0.8 * len(indices)),
                ),
            )

            train_idx.extend(indices[:split])
            test_idx.extend(indices[split:])
        else:
            train_idx.extend(indices)

    if not test_idx:
        raise ValueError(
            "Not enough samples for evaluation. Add more samples per class."
        )

    X_train = X[np.asarray(train_idx)]
    y_train = y[np.asarray(train_idx)]

    X_test = X[np.asarray(test_idx)]
    y_test = y[np.asarray(test_idx)]

    params = {
        "W1": rng.normal(
            0,
            math.sqrt(2.0 / INPUT_FEATURES),
            (INPUT_FEATURES, HIDDEN_1),
        ).astype(np.float32),

        "b1": np.zeros(HIDDEN_1, dtype=np.float32),

        "W2": rng.normal(
            0,
            math.sqrt(2.0 / HIDDEN_1),
            (HIDDEN_1, HIDDEN_2),
        ).astype(np.float32),

        "b2": np.zeros(HIDDEN_2, dtype=np.float32),

        "W3": rng.normal(
            0,
            math.sqrt(2.0 / HIDDEN_2),
            (HIDDEN_2, num_classes),
        ).astype(np.float32),

        "b3": np.zeros(num_classes, dtype=np.float32),
    }

    m = {
        key: np.zeros_like(value)
        for key, value in params.items()
    }

    v = {
        key: np.zeros_like(value)
        for key, value in params.items()
    }

    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    l2_reg = 1e-4
    step = 0

    for _ in range(epochs):
        permutation = rng.permutation(len(X_train))

        for start in range(
            0,
            len(X_train),
            BATCH_SIZE,
        ):
            batch = permutation[
                start:start + BATCH_SIZE
            ]

            xb = X_train[batch]
            yb = y_train[batch]
            bs = len(xb)

            z1 = xb @ params["W1"] + params["b1"]
            a1 = np.maximum(0.0, z1)

            z2 = a1 @ params["W2"] + params["b2"]
            a2 = np.maximum(0.0, z2)

            logits = a2 @ params["W3"] + params["b3"]
            probs = _softmax(logits)

            dlogits = probs.copy()
            dlogits[np.arange(bs), yb] -= 1.0
            dlogits /= bs

            grads = {
                "W3": (
                    a2.T @ dlogits
                    + l2_reg * params["W3"]
                ),
                "b3": np.sum(dlogits, axis=0),
            }

            da2 = dlogits @ params["W3"].T
            dz2 = da2 * (z2 > 0)

            grads["W2"] = (
                a1.T @ dz2
                + l2_reg * params["W2"]
            )

            grads["b2"] = np.sum(dz2, axis=0)

            da1 = dz2 @ params["W2"].T
            dz1 = da1 * (z1 > 0)

            grads["W1"] = (
                xb.T @ dz1
                + l2_reg * params["W1"]
            )

            grads["b1"] = np.sum(dz1, axis=0)

            step += 1

            for key in params:
                m[key] = (
                    beta1 * m[key]
                    + (1 - beta1) * grads[key]
                )

                v[key] = (
                    beta2 * v[key]
                    + (1 - beta2) * (grads[key] ** 2)
                )

                m_hat = m[key] / (1 - beta1 ** step)
                v_hat = v[key] / (1 - beta2 ** step)

                params[key] -= (
                    lr * m_hat / (np.sqrt(v_hat) + eps)
                )

    def predict(x_in):
        a1 = np.maximum(
            0.0,
            x_in @ params["W1"] + params["b1"],
        )

        a2 = np.maximum(
            0.0,
            a1 @ params["W2"] + params["b2"],
        )

        return _softmax(
            a2 @ params["W3"] + params["b3"]
        )

    test_predictions = np.argmax(
        predict(X_test),
        axis=1,
    )

    test_accuracy = round(
        float(np.mean(test_predictions == y_test)) * 100,
        2,
    )

    full_predictions = np.argmax(
        predict(X),
        axis=1,
    )

    full_accuracy = round(
        float(np.mean(full_predictions == y)) * 100,
        2,
    )

    confusion_matrix = np.zeros(
        (num_classes, num_classes),
        dtype=np.int32,
    )

    for actual, predicted in zip(y, full_predictions):
        confusion_matrix[actual, predicted] += 1

    # Save new model files only after training and evaluation succeed.
    _save_weights_atomic(params)

    _save_text_atomic(
        LABELS_PATH,
        "\n".join(labels) + "\n",
    )

    _save_confusion_matrix_atomic(
        confusion_matrix,
        labels,
    )

    return {
        "classes_count": num_classes,
        "labels": labels,
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "epochs": epochs,
        "test_accuracy": test_accuracy,
        "full_accuracy": full_accuracy,
    }


def train_from_dataset_dir(
    epochs: int = DEFAULT_EPOCHS,
) -> dict:
    X, y, labels = load_dataset_arrays()

    return train_mlp_from_arrays(
        X,
        y,
        labels,
        epochs=epochs,
    )

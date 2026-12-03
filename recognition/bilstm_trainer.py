import json
import re
import uuid
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

SEQUENCE_DATASET_DIR = BASE_DIR / "sequence_dataset"
BILSTM_MODEL_PATH = BASE_DIR / "bilstm_model.keras"
BILSTM_LABELS_PATH = BASE_DIR / "bilstm_labels.json"

SEQUENCE_LENGTH = 30
FEATURE_COUNT = 126
MIN_SEQUENCES_PER_LABEL = 5


def normalize_bilstm_label(raw_label):
    label = str(raw_label or "").strip().upper()

    if not re.fullmatch(r"[A-Z0-9 _-]{1,32}", label):
        raise ValueError(
            "Label must contain only letters, numbers, spaces, "
            "underscores or hyphens (maximum 32 characters)."
        )

    return label


def validate_sequence(sequence):
    try:
        array = np.asarray(sequence, dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError("Sequence must contain numeric landmark values.")

    expected_shape = (SEQUENCE_LENGTH, FEATURE_COUNT)

    if array.shape != expected_shape:
        raise ValueError(
            f"Expected sequence shape {expected_shape}, "
            f"but received {array.shape}."
        )

    if not np.isfinite(array).all():
        raise ValueError("Sequence contains invalid or non-finite values.")

    return array


def save_sequence(label, sequence):
    label = normalize_bilstm_label(label)
    array = validate_sequence(sequence)

    label_dir = SEQUENCE_DATASET_DIR / label
    label_dir.mkdir(parents=True, exist_ok=True)

    sequence_id = uuid.uuid4().hex
    file_path = label_dir / f"{sequence_id}.npy"

    np.save(file_path, array, allow_pickle=False)

    return {
        "label": label,
        "sequence_id": sequence_id,
        "shape": list(array.shape),
        "total_sequences": len(
            list(label_dir.glob("*.npy"))
        ),
    }


def get_bilstm_dataset_summary():
    summary = []

    if not SEQUENCE_DATASET_DIR.exists():
        return summary

    for label_dir in sorted(SEQUENCE_DATASET_DIR.iterdir()):
        if not label_dir.is_dir():
            continue

        files = sorted(label_dir.glob("*.npy"))
        valid_count = 0
        invalid_count = 0

        for file_path in files:
            try:
                sequence = np.load(
                    file_path,
                    allow_pickle=False
                )
                validate_sequence(sequence)
                valid_count += 1
            except Exception:
                invalid_count += 1

        summary.append({
            "label": label_dir.name,
            "sequences": valid_count,
            "invalid_sequences": invalid_count,
        })

    return summary


def delete_bilstm_label_dataset(raw_label):
    label = normalize_bilstm_label(raw_label)
    label_dir = SEQUENCE_DATASET_DIR / label

    if not label_dir.exists():
        return False

    import shutil
    shutil.rmtree(label_dir)

    return True


def load_bilstm_dataset():
    X = []
    y = []
    labels = []

    if not SEQUENCE_DATASET_DIR.exists():
        raise ValueError("BiLSTM sequence dataset does not exist yet.")

    for label_dir in sorted(SEQUENCE_DATASET_DIR.iterdir()):
        if not label_dir.is_dir():
            continue

        label = normalize_bilstm_label(label_dir.name)
        valid_sequences = []

        for file_path in sorted(label_dir.glob("*.npy")):
            try:
                sequence = np.load(
                    file_path,
                    allow_pickle=False
                )
                sequence = validate_sequence(sequence)
                valid_sequences.append(sequence)
            except Exception:
                continue

        if valid_sequences:
            labels.append(label)

            for sequence in valid_sequences:
                X.append(sequence)
                y.append(label)

    if len(labels) < 2:
        raise ValueError(
            "At least two different sign labels are required for training."
        )

    for label in labels:
        count = y.count(label)

        if count < MIN_SEQUENCES_PER_LABEL:
            raise ValueError(
                f"Label '{label}' has only {count} valid sequences. "
                f"Collect at least {MIN_SEQUENCES_PER_LABEL} "
                "recordings for every label before training."
            )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y),
        labels,
    )


def train_bilstm_model(epochs=40, batch_size=16):
    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential
        from tensorflow.keras.layers import (
            Input,
            Bidirectional,
            LSTM,
            Dense,
            Dropout,
        )
        from tensorflow.keras.callbacks import EarlyStopping
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed in the active Python environment."
        ) from exc

    X, y, labels = load_bilstm_dataset()

    label_to_index = {
        label: index
        for index, label in enumerate(labels)
    }

    # Split whole recordings, not individual frames.
    # Each label gets its own training and testing recordings.
    rng = np.random.default_rng(42)

    train_indices = []
    test_indices = []

    for label in labels:
        indices = np.where(y == label)[0]
        rng.shuffle(indices)

        test_count = max(1, int(round(len(indices) * 0.20)))
        test_indices.extend(indices[:test_count].tolist())
        train_indices.extend(indices[test_count:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = np.asarray(
        [label_to_index[y[i]] for i in train_indices],
        dtype=np.int32
    )

    y_test = np.asarray(
        [label_to_index[y[i]] for i in test_indices],
        dtype=np.int32
    )

    number_of_classes = len(labels)

    model = Sequential([
        Input(shape=(SEQUENCE_LENGTH, FEATURE_COUNT)),
        Bidirectional(LSTM(64)),
        Dropout(0.30),
        Dense(64, activation="relu"),
        Dropout(0.20),
        Dense(number_of_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=max(1, min(int(epochs), 200)),
        batch_size=max(1, min(int(batch_size), 128)),
        callbacks=[early_stopping],
        verbose=1,
    )

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    model.save(BILSTM_MODEL_PATH)

    with open(BILSTM_LABELS_PATH, "w", encoding="utf-8") as file:
        json.dump(labels, file, indent=4)

    return {
        "success": True,
        "model": str(BILSTM_MODEL_PATH),
        "labels": labels,
        "classes": number_of_classes,
        "training_sequences": len(train_indices),
        "testing_sequences": len(test_indices),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "epochs_completed": len(history.history["loss"]),
        "dataset_summary": get_bilstm_dataset_summary(),
    }


def predict_bilstm_sequence(sequence):
    import tensorflow as tf

    array = validate_sequence(sequence)

    if not BILSTM_MODEL_PATH.exists():
        raise RuntimeError(
            "BiLSTM model has not been trained yet."
        )

    if not BILSTM_LABELS_PATH.exists():
        raise RuntimeError(
            "BiLSTM label file is missing."
        )

    with open(BILSTM_LABELS_PATH, "r", encoding="utf-8") as file:
        labels = json.load(file)

    model = tf.keras.models.load_model(BILSTM_MODEL_PATH)

    probabilities = model.predict(
        np.expand_dims(array, axis=0),
        verbose=0
    )[0]

    best_index = int(np.argmax(probabilities))

    top_indices = np.argsort(probabilities)[::-1][:5]

    return {
        "label": labels[best_index],
        "confidence": float(probabilities[best_index]),
        "top_predictions": [
            {
                "label": labels[int(index)],
                "confidence": float(probabilities[index]),
            }
            for index in top_indices
        ],
    }

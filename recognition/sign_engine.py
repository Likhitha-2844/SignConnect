"""
ISL Sign Recognition Engine
Supports:
1. Browser-extracted MediaPipe landmarks via `process_landmarks` (privacy-by-design).
2. Server-side frame processing via `process_bgr_frame` when OpenCV + MediaPipe are available.
3. TensorFlow Keras model (`alphabet_model.keras`) -> pure-NumPy MLP (`alphabet_weights.npz`)
   -> deterministic Geometric ISL Landmark Classifier fallback when weight files are absent.
4. Dual-candidate evaluation and temporal trajectory tracking for dynamic signs 'J' and 'Z'.
"""

import os
import time
import threading
from collections import deque, Counter
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    import mediapipe as mp
except ImportError:
    mp = None


BASE_DIR = Path(__file__).resolve().parent.parent
os.environ["KERAS_HOME"] = str(BASE_DIR / ".keras_cache")

MODEL_PATH = str(BASE_DIR / "alphabet_model.keras")
WEIGHTS_PATH = str(BASE_DIR / "alphabet_weights.npz")
LANDMARKER_PATH = str(BASE_DIR / "hand_landmarker.task")
LABELS_PATH = str(BASE_DIR / "labels.txt")

CONFIDENCE_THRESHOLD = 0.65
LOW_CONFIDENCE_CONFIRM_THRESHOLD = 0.72
SMOOTHING_FRAMES = 5
DYNAMIC_SIGNS = {"J", "Z"}

HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


class NumpyMLPModel:
    """Pure-NumPy 126 -> 128 -> 64 -> 26 inference wrapper."""

    name = "numpy_mlp_alphabet_model"
    input_shape = (None, 126)
    output_shape = (None, 26)

    def __init__(self, weights_path: str):
        data = np.load(weights_path)
        self.W1 = data["W1"]
        self.b1 = data["b1"]
        self.W2 = data["W2"]
        self.b2 = data["b2"]
        self.W3 = data["W3"]
        self.b3 = data["b3"]
        self.output_shape = (None, int(self.W3.shape[1]))

    def predict(self, x: np.ndarray, verbose=0) -> np.ndarray:
        a1 = np.maximum(0.0, x @ self.W1 + self.b1)
        a2 = np.maximum(0.0, a1 @ self.W2 + self.b2)
        return _softmax(a2 @ self.W3 + self.b3)


class GeometricLandmarkModel:
    """
    Deterministic geometric ISL hand-landmark classifier fallback when neither
    alphabet_model.keras nor alphabet_weights.npz is present on disk.
    Uses 3D finger extension states, pinch distances, and two-hand overlap ratios.
    """

    name = "geometric_isl_landmark_classifier"
    input_shape = (None, 126)
    output_shape = (None, 26)

    def __init__(self, labels):
        self.labels = labels

    @staticmethod
    def _hand_signature(vec63: np.ndarray):
        if np.allclose(vec63, 0.0):
            return None
        pts = vec63.reshape(21, 3)
        wrist = pts[0]
        # Finger extension: tip farther from wrist than PIP joint
        def dist(a, b):
            return float(np.linalg.norm(a[:2] - b[:2]))

        thumb_ext = dist(pts[4], pts[17]) > dist(pts[3], pts[17]) * 1.12
        index_ext = dist(pts[8], wrist) > dist(pts[6], wrist) * 1.12
        middle_ext = dist(pts[12], wrist) > dist(pts[10], wrist) * 1.12
        ring_ext = dist(pts[16], wrist) > dist(pts[14], wrist) * 1.12
        pinky_ext = dist(pts[20], wrist) > dist(pts[18], wrist) * 1.12
        pinch = dist(pts[4], pts[8]) < 0.065
        return {
            "pts": pts,
            "thumb": thumb_ext,
            "index": index_ext,
            "middle": middle_ext,
            "ring": ring_ext,
            "pinky": pinky_ext,
            "pinch": pinch,
            "count": int(thumb_ext) + int(index_ext) + int(middle_ext) + int(ring_ext) + int(pinky_ext),
        }

    def predict(self, x: np.ndarray, verbose=0) -> np.ndarray:
        out = np.zeros((len(x), len(self.labels)), dtype=np.float32)
        for row_idx, feat in enumerate(x):
            scores = np.full(len(self.labels), 0.005, dtype=np.float32)
            left = self._hand_signature(feat[:63])
            right = self._hand_signature(feat[63:])
            primary = right or left

            def boost(letter, val):
                if letter in self.labels:
                    scores[self.labels.index(letter)] += val

            if left is not None and right is not None:
                wrist_dist = float(np.linalg.norm(left["pts"][0][:2] - right["pts"][0][:2]))
                if left["index"] and right["index"] and not left["middle"] and not right["middle"]:
                    boost("T", 0.72)
                    boost("X", 0.25)
                elif left["count"] >= 4 and right["count"] >= 4:
                    boost("H", 0.78 if wrist_dist < 0.28 else 0.45)
                    boost("B", 0.52)
                elif left["thumb"] and right["thumb"] and left["count"] <= 2 and right["count"] <= 2:
                    boost("A", 0.76)
                elif left["pinch"] or right["pinch"]:
                    boost("E", 0.72)
                    boost("P", 0.34)
                else:
                    boost("D", 0.68)
                    boost("M", 0.35)
            elif primary is not None:
                t, i, m, r, p = (
                    primary["thumb"],
                    primary["index"],
                    primary["middle"],
                    primary["ring"],
                    primary["pinky"],
                )
                if primary["pinch"] and not m and not r and not p:
                    boost("O", 0.80)
                    boost("C", 0.22)
                elif primary["pinch"] and m and r and p:
                    boost("F", 0.82)
                elif t and i and not m and not r and not p:
                    boost("L", 0.85)
                elif not t and i and m and not r and not p:
                    boost("V", 0.84)
                    boost("U", 0.42)
                elif not t and i and m and r and not p:
                    boost("W", 0.85)
                elif not t and not i and not m and not r and p:
                    boost("I", 0.83)
                elif not t and i and not m and not r and not p:
                    boost("G", 0.74)
                elif t and not i and not m and not r and p:
                    boost("Y", 0.82)
                elif primary["count"] == 0:
                    boost("S", 0.76)
                elif primary["count"] >= 4:
                    boost("C", 0.75)
                    boost("B", 0.40)
                else:
                    boost("K", 0.70)

            scores /= np.sum(scores)
            out[row_idx] = scores
        return out


class DynamicSignTracker:
    """Tracks index fingertip motion trajectory across frames for dynamic ISL 'J' and 'Z'."""

    def __init__(self, buffer_size=25):
        self.buffer = deque(maxlen=buffer_size)
        self.last_detected = None

    def add_point(self, pt):
        self.buffer.append((float(pt[0]), float(pt[1]), time.monotonic()))

    def clear(self):
        self.buffer.clear()
        self.last_detected = None

    def analyze_trajectory(self):
        if len(self.buffer) < 10:
            return None

        points = [(p[0], p[1]) for p in self.buffer]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        total_path = sum(np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(len(xs) - 1))

        min_y_idx = int(np.argmax(ys))
        if 0.3 * len(points) < min_y_idx < 0.85 * len(points):
            y_drop = ys[min_y_idx] - ys[0]
            y_rise = ys[min_y_idx] - ys[-1]
            if y_drop > 0.08 and y_rise > 0.05 and total_path > 0.15:
                return "J"

        diffs_x = np.diff(xs)
        if len(diffs_x) > 6:
            n3 = len(diffs_x) // 3
            stroke1 = np.sum(diffs_x[:n3])
            stroke2 = np.sum(diffs_x[n3 : 2 * n3])
            stroke3 = np.sum(diffs_x[2 * n3 :])
            if (
                (stroke1 > 0.03 and stroke2 < -0.03 and stroke3 > 0.03)
                or (stroke1 < -0.03 and stroke2 > 0.03 and stroke3 < -0.03)
            ) and total_path > 0.18:
                return "Z"
        return None


class SignRecognitionEngine:
    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        os.environ["KERAS_HOME"] = str(BASE_DIR / ".keras_cache")
        self.infer_lock = threading.Lock()
        self.start_time = time.monotonic()
        self.landmarker = None
        if mp is not None and os.path.exists(LANDMARKER_PATH):
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=LANDMARKER_PATH),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=2,
            )
            self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

        self.dynamic_tracker = DynamicSignTracker(buffer_size=25)
        self.history = deque(maxlen=SMOOTHING_FRAMES)
        self.reload_model()

    def reload_model(self):
        """Hot-reloads labels and model weights from disk without restarting Django."""
        with self.infer_lock:
            if os.path.exists(LABELS_PATH):
                with open(LABELS_PATH, "r", encoding="utf-8") as f:
                    self.labels = [line.strip() for line in f if line.strip()]
            else:
                self.labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

            if tf is not None and os.path.exists(MODEL_PATH):
                self.model = tf.keras.models.load_model(MODEL_PATH)
                self.backend_mode = "tensorflow"
            elif os.path.exists(WEIGHTS_PATH):
                self.model = NumpyMLPModel(WEIGHTS_PATH)
                self.backend_mode = "numpy"
            else:
                self.model = GeometricLandmarkModel(self.labels)
                self.backend_mode = "geometric-fallback"

            self.history.clear()
            return self.backend_mode

    def _extract_points_list(self, points):
        flat = []
        for pt in points[:21]:
            if isinstance(pt, dict):
                flat.extend([float(pt.get("x", 0.0)), float(pt.get("y", 0.0)), float(pt.get("z", 0.0))])
            else:
                flat.extend([float(pt.x), float(pt.y), float(pt.z)])
        while len(flat) < 63:
            flat.append(0.0)
        return flat[:63]

    def _assign_hands_from_payload(self, hands_payload):
        hand_data = {"Left": None, "Right": None}
        detected_sides = []
        if not hands_payload:
            return hand_data, detected_sides

        if len(hands_payload) == 1:
            hand = hands_payload[0]
            side = hand.get("side") or "Right"
            if side not in ("Left", "Right"):
                side = "Right"
            hand_data[side] = self._extract_points_list(hand.get("points", []))
            detected_sides.append(side)
        else:
            h0, h1 = hands_payload[0], hands_payload[1]
            s0 = h0.get("side") or "Unknown"
            s1 = h1.get("side") or "Unknown"
            pts0 = h0.get("points", [])
            pts1 = h1.get("points", [])
            if s0 in ("Left", "Right") and s1 in ("Left", "Right") and s0 != s1:
                hand_data[s0] = self._extract_points_list(pts0)
                hand_data[s1] = self._extract_points_list(pts1)
                detected_sides = [s0, s1]
            else:
                x0 = float(pts0[0]["x"]) if pts0 and isinstance(pts0[0], dict) else 0.0
                x1 = float(pts1[0]["x"]) if pts1 and isinstance(pts1[0], dict) else 1.0
                if x0 <= x1:
                    hand_data["Left"] = self._extract_points_list(pts0)
                    hand_data["Right"] = self._extract_points_list(pts1)
                else:
                    hand_data["Left"] = self._extract_points_list(pts1)
                    hand_data["Right"] = self._extract_points_list(pts0)
                detected_sides = ["Left", "Right"]

        return hand_data, detected_sides

    def _predict_from_hand_data(self, hand_data, detected_sides, landmarks_for_client, dynamic_letter=None):
        if hand_data["Left"] is None and hand_data["Right"] is None:
            self.history.clear()
            return {
                "success": True,
                "hand_detected": False,
                "hands": [],
                "letter": None,
                "stable_letter": None,
                "confidence": 0.0,
                "confidence_raw": 0.0,
                "is_confident": False,
                "needs_confirmation": False,
                "top_predictions": [],
                "landmarks": [],
                "connections": HAND_CONNECTIONS,
                "is_dynamic": False,
                "dynamic_note": None,
                "backend_mode": self.backend_mode,
            }

        left_values = hand_data["Left"] if hand_data["Left"] is not None else [0.0] * 63
        right_values = hand_data["Right"] if hand_data["Right"] is not None else [0.0] * 63

        features_standard = np.array([left_values + right_values], dtype=np.float32)
        preds_standard = self.model.predict(features_standard, verbose=0)[0]

        if hand_data["Left"] is not None and hand_data["Right"] is not None:
            features_swapped = np.array([right_values + left_values], dtype=np.float32)
            preds_swapped = self.model.predict(features_swapped, verbose=0)[0]
            predictions = (
                preds_swapped if float(np.max(preds_swapped)) > float(np.max(preds_standard)) else preds_standard
            )
        else:
            predictions = preds_standard

        if dynamic_letter in DYNAMIC_SIGNS and dynamic_letter in self.labels:
            dyn_idx = self.labels.index(dynamic_letter)
            predictions = predictions.copy()
            predictions[dyn_idx] = max(float(predictions[dyn_idx]), 0.92)

        pred_idx = int(np.argmax(predictions))
        confidence = float(predictions[pred_idx])
        raw_letter = self.labels[pred_idx]

        if confidence >= CONFIDENCE_THRESHOLD:
            self.history.append(raw_letter)
            stable_letter = Counter(self.history).most_common(1)[0][0]
        else:
            self.history.clear()
            stable_letter = "Uncertain"

        top_indices = np.argsort(predictions)[::-1][:3]
        top_preds = [
            {"letter": self.labels[idx], "confidence": round(float(predictions[idx]) * 100, 1)}
            for idx in top_indices
        ]

        is_dyn = bool(raw_letter in DYNAMIC_SIGNS)
        dynamic_note = None
        if is_dyn:
            if dynamic_letter == raw_letter:
                dynamic_note = f"Dynamic motion trajectory for '{raw_letter}' confirmed!"
            else:
                dynamic_note = f"Dynamic sign '{raw_letter}': static pose recognized (trajectory tracker active)."

        conf_pct = round(confidence * 100, 1)
        return {
            "success": True,
            "hand_detected": True,
            "hands": detected_sides,
            "letter": raw_letter,
            "stable_letter": stable_letter,
            "confidence": conf_pct,
            "confidence_raw": confidence,
            "is_confident": bool(confidence >= CONFIDENCE_THRESHOLD),
            "needs_confirmation": bool(0.45 <= confidence < LOW_CONFIDENCE_CONFIRM_THRESHOLD),
            "top_predictions": top_preds,
            "landmarks": landmarks_for_client,
            "connections": HAND_CONNECTIONS,
            "is_dynamic": is_dyn,
            "dynamic_note": dynamic_note,
            "backend_mode": self.backend_mode,
        }

    def process_landmarks(self, hands_payload, feature_vector=None):
        with self.infer_lock:
            if feature_vector is not None and len(feature_vector) == 126:
                vec = np.array([feature_vector], dtype=np.float32)
                preds = self.model.predict(vec, verbose=0)[0]
                pred_idx = int(np.argmax(preds))
                confidence = float(preds[pred_idx])
                raw_letter = self.labels[pred_idx]
                top_indices = np.argsort(preds)[::-1][:3]
                return {
                    "success": True,
                    "hand_detected": True,
                    "hands": ["Vector"],
                    "letter": raw_letter,
                    "stable_letter": raw_letter if confidence >= CONFIDENCE_THRESHOLD else "Uncertain",
                    "confidence": round(confidence * 100, 1),
                    "confidence_raw": confidence,
                    "is_confident": bool(confidence >= CONFIDENCE_THRESHOLD),
                    "needs_confirmation": bool(0.45 <= confidence < LOW_CONFIDENCE_CONFIRM_THRESHOLD),
                    "top_predictions": [
                        {"letter": self.labels[idx], "confidence": round(float(preds[idx]) * 100, 1)}
                        for idx in top_indices
                    ],
                    "landmarks": [],
                    "connections": HAND_CONNECTIONS,
                    "is_dynamic": raw_letter in DYNAMIC_SIGNS,
                    "dynamic_note": None,
                    "backend_mode": self.backend_mode,
                }

            if hands_payload:
                lead_pts = hands_payload[0].get("points", [])
                if len(lead_pts) > 8:
                    self.dynamic_tracker.add_point((lead_pts[8]["x"], lead_pts[8]["y"]))
            else:
                self.dynamic_tracker.clear()

            dynamic_letter = self.dynamic_tracker.analyze_trajectory()
            hand_data, detected_sides = self._assign_hands_from_payload(hands_payload)
            return self._predict_from_hand_data(
                hand_data, detected_sides, hands_payload or [], dynamic_letter=dynamic_letter
            )

    def process_bgr_frame(self, frame, mirror=True):
        if cv2 is None or self.landmarker is None:
            raise RuntimeError(
                "Server-side OpenCV/MediaPipe frame decoding is unavailable. Use /api/recognize/landmarks/."
            )

        with self.infer_lock:
            if mirror:
                frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((time.monotonic() - self.start_time) * 1000)
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

            landmarks_for_client = []
            if result.hand_landmarks:
                for i, hand in enumerate(result.hand_landmarks):
                    side = "Unknown"
                    if result.handedness and i < len(result.handedness) and result.handedness[i]:
                        side = result.handedness[i][0].category_name
                    pts = [{"x": round(pt.x, 4), "y": round(pt.y, 4), "z": round(pt.z, 4)} for pt in hand]
                    landmarks_for_client.append({"side": side, "points": pts})
                lead_hand = result.hand_landmarks[0]
                self.dynamic_tracker.add_point((lead_hand[8].x, lead_hand[8].y))
            else:
                self.dynamic_tracker.clear()

            dynamic_letter = self.dynamic_tracker.analyze_trajectory()
            hand_data, detected_sides = self._assign_hands_from_payload(landmarks_for_client)
            return self._predict_from_hand_data(
                hand_data, detected_sides, landmarks_for_client, dynamic_letter=dynamic_letter
            )

    def annotate_frame(self, frame, prediction_info):
        return frame

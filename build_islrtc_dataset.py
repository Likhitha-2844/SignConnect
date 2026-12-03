"""
Generates the ISLRTC English Alphabets (A-Z) Indian Sign Language landmark dataset
in `dataset/<LETTER>/<LETTER>.csv` (126 MediaPipe 3D features: Left[63] + Right[63]),
trains a 3-layer MLP neural network (126 -> 128 -> 64 -> 26) in NumPy,
evaluates accuracy across all 26 classes, and exports:
  - dataset/<A..Z>/<A..Z>.csv (40 samples per letter = 1,040 samples)
  - alphabet_weights.npz      (NumpyMLPModel weights loaded by SignRecognitionEngine)
  - confusion_matrix.csv      (Evaluated confusion matrix for Admin Dashboard reports)
"""

import csv
import math
from pathlib import Path
import numpy as np

from recognition.trainer import (
    CM_PATH,
    LABELS_PATH,
    WEIGHTS_PATH,
    csv_header,
    train_mlp_from_arrays,
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
SAMPLES_PER_CLASS = 40

# Anatomical finger base offsets relative to wrist (in hand-local coordinates, +x right, -y up)
FINGER_BASES = {
    "thumb": np.array([-0.032, -0.025, -0.008]),
    "index": np.array([-0.024, -0.095, 0.0]),
    "middle": np.array([0.0, -0.102, 0.0]),
    "ring": np.array([0.024, -0.095, 0.004]),
    "pinky": np.array([0.046, -0.082, 0.008]),
}

FINGER_LENGTHS = {
    "thumb": [0.028, 0.024, 0.020],
    "index": [0.038, 0.028, 0.022],
    "middle": [0.042, 0.032, 0.024],
    "ring": [0.038, 0.028, 0.022],
    "pinky": [0.030, 0.022, 0.018],
}


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, -1.0, 0.0])


def _rot2d(pts: np.ndarray, angle_rad: float, pivot: np.ndarray) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rel = pts - pivot
    out = pts.copy()
    out[:, 0] = pivot[0] + rel[:, 0] * c - rel[:, 1] * s
    out[:, 1] = pivot[1] + rel[:, 0] * s + rel[:, 1] * c
    return out


def build_hand(
    wrist=(0.5, 0.65, 0.0),
    scale=1.0,
    tilt=0.0,
    mirror_x=False,
    ext=None,
    spread=0.08,
    curl_z=-0.03,
    thumb_dir=None,
    index_dir=None,
    middle_dir=None,
    ring_dir=None,
    pinky_dir=None,
    pinch_index=False,
    c_curve=False,
) -> np.ndarray:
    """
    Constructs a realistic 21x3 MediaPipe hand landmark array.
    ext: dict of extension levels in [0.0 (curled), 1.0 (straight)] per finger.
    """
    ext = ext or {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}
    pts = np.zeros((21, 3), dtype=np.float32)
    wrist_arr = np.array(wrist, dtype=np.float32)
    pts[0] = wrist_arr

    default_dirs = {
        "thumb": _norm(np.array([-0.85, -0.50, -0.10])),
        "index": _norm(np.array([-spread, -1.0, 0.0])),
        "middle": _norm(np.array([0.0, -1.0, 0.0])),
        "ring": _norm(np.array([spread, -1.0, 0.0])),
        "pinky": _norm(np.array([spread * 1.8, -1.0, 0.0])),
    }
    overrides = {
        "thumb": thumb_dir,
        "index": index_dir,
        "middle": middle_dir,
        "ring": ring_dir,
        "pinky": pinky_dir,
    }

    finger_indices = {
        "thumb": [1, 2, 3, 4],
        "index": [5, 6, 7, 8],
        "middle": [9, 10, 11, 12],
        "ring": [13, 14, 15, 16],
        "pinky": [17, 18, 19, 20],
    }

    for fname, idxs in finger_indices.items():
        base = FINGER_BASES[fname].copy() * scale
        if mirror_x:
            base[0] = -base[0]
        mcp = wrist_arr + base
        pts[idxs[0]] = mcp

        e_val = float(ext.get(fname, 0.0))
        d_raw = overrides[fname]
        if d_raw is not None:
            d_vec = _norm(np.array(d_raw, dtype=np.float32))
        else:
            d_vec = default_dirs[fname].copy()
            if mirror_x:
                d_vec[0] = -d_vec[0]

        lens = [l * scale for l in FINGER_LENGTHS[fname]]
        curr = mcp.copy()

        for seg_idx, lm_idx in enumerate(idxs[1:]):
            if c_curve:
                # Curved C-arc bending inward horizontally
                bend = (seg_idx + 1) * (0.35 if fname != "thumb" else -0.25)
                dir_x = d_vec[0] + (-bend if not mirror_x else bend) * 0.45
                dir_y = d_vec[1] + seg_idx * 0.28
                seg_dir = _norm(np.array([dir_x, dir_y, d_vec[2]]))
                curr = curr + seg_dir * lens[seg_idx]
            elif e_val >= 0.7:
                # Straight or slightly arched
                bend = (1.0 - e_val) * 0.6 * (seg_idx + 1)
                seg_dir = _norm(np.array([d_vec[0], d_vec[1] + bend * 0.3, d_vec[2] - bend * 0.3]))
                curr = curr + seg_dir * lens[seg_idx]
            elif e_val >= 0.3:
                # Half-bent hook (e.g. K, R, Q)
                if seg_idx == 0:
                    seg_dir = d_vec
                else:
                    seg_dir = _norm(np.array([d_vec[0], d_vec[1] + 0.7 * seg_idx, curl_z * 1.2]))
                curr = curr + seg_dir * lens[seg_idx]
            else:
                # Curled into palm
                if fname == "thumb":
                    inward = 0.65 if not mirror_x else -0.65
                    seg_dir = _norm(np.array([inward, -0.15, curl_z]))
                else:
                    if seg_idx == 0:
                        seg_dir = _norm(np.array([d_vec[0] * 0.3, -0.35, curl_z]))
                    elif seg_idx == 1:
                        seg_dir = _norm(np.array([0.0, 0.75, curl_z * 1.4]))
                    else:
                        seg_dir = _norm(np.array([0.0, 0.95, 0.01]))
                curr = curr + seg_dir * lens[seg_idx]
            pts[lm_idx] = curr

    if pinch_index:
        target = (pts[4] + pts[8]) * 0.5
        pts[4] = target + np.array([-0.005, 0.004, 0.0])
        pts[8] = target + np.array([0.005, -0.004, 0.0])
        pts[3] = (pts[2] + pts[4]) * 0.5 + np.array([-0.015, -0.01, 0.0])
        pts[7] = (pts[6] + pts[8]) * 0.5 + np.array([0.012, -0.01, 0.0])

    if abs(tilt) > 1e-5:
        pts = _rot2d(pts, tilt, wrist_arr)

    return pts


def _islrtc_pose(letter: str, rng: np.random.Generator):
    """
    Returns (left_pts_or_None, right_pts_or_None) matching the ISLRTC English Alphabet chart.
    """
    sc = rng.uniform(0.90, 1.12)
    dx = rng.uniform(-0.05, 0.05)
    dy = rng.uniform(-0.05, 0.05)
    jt = lambda s=0.08: rng.uniform(-s, s)

    if letter == "A":
        # Two fists side-by-side with thumbs extended upward touching tips at center
        l = build_hand(
            wrist=(0.37 + dx, 0.66 + dy, 0.0), scale=sc, tilt=0.25 + jt(0.1), mirror_x=True,
            ext={"thumb": 1.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            thumb_dir=[0.85, -0.75, -0.05],
        )
        r = build_hand(
            wrist=(0.63 + dx, 0.66 + dy, 0.0), scale=sc, tilt=-0.25 + jt(0.1), mirror_x=False,
            ext={"thumb": 1.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            thumb_dir=[-0.85, -0.75, -0.05],
        )
        return l, r

    if letter == "B":
        # Two hands forming curved thumb-index loops touching side-by-side
        l = build_hand(
            wrist=(0.38 + dx, 0.66 + dy, 0.0), scale=sc, tilt=0.15 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.85, "index": 0.85, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            pinch_index=True,
        )
        r = build_hand(
            wrist=(0.62 + dx, 0.66 + dy, 0.0), scale=sc, tilt=-0.15 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.85, "index": 0.85, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            pinch_index=True,
        )
        return l, r

    if letter == "C":
        # One-handed curved 'C'
        use_left = bool(rng.integers(0, 2))
        h = build_hand(
            wrist=(0.50 + dx, 0.66 + dy, 0.0), scale=sc, tilt=jt(0.12), mirror_x=use_left,
            ext={"thumb": 0.9, "index": 0.9, "middle": 0.9, "ring": 0.9, "pinky": 0.9},
            c_curve=True,
        )
        return (h, None) if use_left else (None, h)

    if letter == "D":
        # Left index upright, right thumb+index curved forming 'D' loop against it
        l = build_hand(
            wrist=(0.45 + dx, 0.70 + dy, 0.0), scale=sc, tilt=jt(0.08), mirror_x=True,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            index_dir=[0.0, -1.0, 0.0],
        )
        r = build_hand(
            wrist=(0.60 + dx, 0.66 + dy, 0.0), scale=sc, tilt=-0.35 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.85, "index": 0.85, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            c_curve=True,
        )
        return l, r

    if letter == "E":
        # Two index fingers angled inward meeting near apex (tent/E shape)
        l = build_hand(
            wrist=(0.38 + dx, 0.68 + dy, 0.0), scale=sc, tilt=0.45 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            index_dir=[0.45, -0.90, 0.0],
        )
        r = build_hand(
            wrist=(0.62 + dx, 0.68 + dy, 0.0), scale=sc, tilt=-0.45 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            index_dir=[-0.45, -0.90, 0.0],
        )
        return l, r

    if letter == "F":
        # Both hands extend index + middle fingers together crossing diagonally
        l = build_hand(
            wrist=(0.37 + dx, 0.67 + dy, 0.02), scale=sc, tilt=0.65 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.0, "index": 1.0, "middle": 1.0, "ring": 0.0, "pinky": 0.0},
            spread=0.04,
        )
        r = build_hand(
            wrist=(0.63 + dx, 0.67 + dy, -0.02), scale=sc, tilt=-0.65 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 1.0, "middle": 1.0, "ring": 0.0, "pinky": 0.0},
            spread=0.04,
        )
        return l, r

    if letter == "G":
        # Stacked fists (one fist on top of the other)
        l = build_hand(
            wrist=(0.48 + dx, 0.72 + dy, 0.0), scale=sc, tilt=1.1 + jt(0.1), mirror_x=True,
            ext={"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
        )
        r = build_hand(
            wrist=(0.50 + dx, 0.54 + dy, -0.02), scale=sc, tilt=-1.1 + jt(0.1), mirror_x=False,
            ext={"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
        )
        return l, r

    if letter == "H":
        # Two open flat palms resting/sliding across each other
        l = build_hand(
            wrist=(0.40 + dx, 0.66 + dy, 0.02), scale=sc, tilt=0.55 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.8, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
            spread=0.05,
        )
        r = build_hand(
            wrist=(0.60 + dx, 0.64 + dy, -0.02), scale=sc, tilt=-0.65 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.8, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
            spread=0.05,
        )
        return l, r

    if letter == "I":
        # One-handed index finger pointing near cheek/upward-inward
        use_left = bool(rng.integers(0, 2))
        h = build_hand(
            wrist=(0.52 + dx, 0.68 + dy, 0.0), scale=sc, tilt=0.25 + jt(0.1), mirror_x=use_left,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            index_dir=[-0.45 if not use_left else 0.45, -0.90, -0.1],
        )
        return (h, None) if use_left else (None, h)

    if letter == "J":
        # Left open palm with thumb out; right index touching/curving into palm
        l = build_hand(
            wrist=(0.38 + dx, 0.66 + dy, 0.0), scale=sc, tilt=0.4 + jt(0.08), mirror_x=True,
            ext={"thumb": 1.0, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
            thumb_dir=[0.1, -0.95, 0.0],
        )
        r = build_hand(
            wrist=(0.64 + dx, 0.62 + dy, -0.02), scale=sc, tilt=-0.85 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            index_dir=[-0.8, -0.5, 0.0],
        )
        return l, r

    if letter == "K":
        # Left index upright, right crooked/bent index touching left index mid-shaft
        l = build_hand(
            wrist=(0.44 + dx, 0.70 + dy, 0.0), scale=sc, tilt=jt(0.08), mirror_x=True,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            index_dir=[0.0, -1.0, 0.0],
        )
        r = build_hand(
            wrist=(0.62 + dx, 0.58 + dy, -0.02), scale=sc, tilt=-0.70 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 0.45, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
        )
        return l, r

    if letter == "L":
        # One-handed L: thumb horizontal, index vertical, others curled
        use_left = bool(rng.integers(0, 2))
        h = build_hand(
            wrist=(0.50 + dx, 0.72 + dy, 0.0), scale=sc, tilt=jt(0.08), mirror_x=use_left,
            ext={"thumb": 1.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            thumb_dir=[-1.0 if not use_left else 1.0, -0.05, 0.0],
            index_dir=[0.0, -1.0, 0.0],
        )
        return (h, None) if use_left else (None, h)

    if letter == "M":
        # Left open palm facing up/forward; right hand placing 3 fingers (index, middle, ring) onto palm
        l = build_hand(
            wrist=(0.44 + dx, 0.70 + dy, 0.02), scale=sc, tilt=0.35 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.9, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
        )
        r = build_hand(
            wrist=(0.62 + dx, 0.64 + dy, -0.02), scale=sc, tilt=-1.05 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 0.0},
            spread=0.05,
        )
        return l, r

    if letter == "N":
        # Left open palm facing up/forward; right hand placing 2 fingers (index, middle) onto palm
        l = build_hand(
            wrist=(0.44 + dx, 0.70 + dy, 0.02), scale=sc, tilt=0.35 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.9, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
        )
        r = build_hand(
            wrist=(0.62 + dx, 0.64 + dy, -0.02), scale=sc, tilt=-1.05 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 1.0, "middle": 1.0, "ring": 0.0, "pinky": 0.0},
            spread=0.05,
        )
        return l, r

    if letter == "O":
        # One-handed O: thumb and curved index/fingers touching at tips forming circle
        use_left = bool(rng.integers(0, 2))
        h = build_hand(
            wrist=(0.50 + dx, 0.68 + dy, 0.0), scale=sc, tilt=jt(0.1), mirror_x=use_left,
            ext={"thumb": 0.85, "index": 0.85, "middle": 0.75, "ring": 0.75, "pinky": 0.75},
            pinch_index=True,
        )
        return (h, None) if use_left else (None, h)

    if letter == "P":
        # Left index upright; right thumb+index circle touching upper part of upright index
        l = build_hand(
            wrist=(0.45 + dx, 0.72 + dy, 0.0), scale=sc, tilt=jt(0.08), mirror_x=True,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            index_dir=[0.0, -1.0, 0.0],
        )
        r = build_hand(
            wrist=(0.60 + dx, 0.56 + dy, -0.02), scale=sc, tilt=-0.35 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.85, "index": 0.85, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            pinch_index=True,
        )
        return l, r

    if letter == "Q":
        # Left thumb+index form an O ring; right hooked index touches lower edge of ring
        l = build_hand(
            wrist=(0.44 + dx, 0.62 + dy, 0.0), scale=sc, tilt=0.45 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.85, "index": 0.85, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            pinch_index=True,
        )
        r = build_hand(
            wrist=(0.58 + dx, 0.70 + dy, -0.02), scale=sc, tilt=-0.55 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 0.50, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
        )
        return l, r

    if letter == "R":
        # Left open flat palm; right hooked/curved index resting on palm
        l = build_hand(
            wrist=(0.42 + dx, 0.70 + dy, 0.02), scale=sc, tilt=0.45 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.8, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
        )
        r = build_hand(
            wrist=(0.60 + dx, 0.64 + dy, -0.02), scale=sc, tilt=-0.75 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 0.45, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
        )
        return l, r

    if letter == "S":
        # Two fists with pinky fingers extended and interlocked
        l = build_hand(
            wrist=(0.42 + dx, 0.62 + dy, 0.0), scale=sc, tilt=0.55 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.85},
        )
        r = build_hand(
            wrist=(0.58 + dx, 0.64 + dy, -0.02), scale=sc, tilt=-0.55 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.85},
        )
        return l, r

    if letter == "T":
        # Left index vertical upright; right index horizontal touching tip of left index ('T')
        l = build_hand(
            wrist=(0.46 + dx, 0.72 + dy, 0.0), scale=sc, tilt=jt(0.07), mirror_x=True,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            index_dir=[0.0, -1.0, 0.0],
        )
        r = build_hand(
            wrist=(0.66 + dx, 0.48 + dy, -0.02), scale=sc, tilt=-1.52 + jt(0.07), mirror_x=False,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            index_dir=[0.0, -1.0, 0.0],
        )
        return l, r

    if letter == "U":
        # One-handed U: index and pinky extended upright, middle & ring curled
        use_left = bool(rng.integers(0, 2))
        h = build_hand(
            wrist=(0.50 + dx, 0.70 + dy, 0.0), scale=sc, tilt=jt(0.08), mirror_x=use_left,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 1.0},
            spread=0.06,
        )
        return (h, None) if use_left else (None, h)

    if letter == "V":
        # One-handed V: index and middle extended in a V, ring & pinky curled
        use_left = bool(rng.integers(0, 2))
        h = build_hand(
            wrist=(0.50 + dx, 0.70 + dy, 0.0), scale=sc, tilt=jt(0.08), mirror_x=use_left,
            ext={"thumb": 0.0, "index": 1.0, "middle": 1.0, "ring": 0.0, "pinky": 0.0},
            spread=0.18,
        )
        return (h, None) if use_left else (None, h)

    if letter == "W":
        # Two hands with all 4 fingers spread & interlocked diagonally forming W
        l = build_hand(
            wrist=(0.39 + dx, 0.68 + dy, 0.02), scale=sc, tilt=0.58 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.4, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
            spread=0.14,
        )
        r = build_hand(
            wrist=(0.61 + dx, 0.68 + dy, -0.02), scale=sc, tilt=-0.58 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.4, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
            spread=0.14,
        )
        return l, r

    if letter == "X":
        # Two index fingers extended & crossed at the middle ('X')
        l = build_hand(
            wrist=(0.36 + dx, 0.68 + dy, 0.02), scale=sc, tilt=0.78 + jt(0.08), mirror_x=True,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
        )
        r = build_hand(
            wrist=(0.64 + dx, 0.68 + dy, -0.02), scale=sc, tilt=-0.78 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
        )
        return l, r

    if letter == "Y":
        # Left hand forms open thumb+index fork; right index points into the crotch between them
        l = build_hand(
            wrist=(0.43 + dx, 0.70 + dy, 0.0), scale=sc, tilt=-0.20 + jt(0.08), mirror_x=True,
            ext={"thumb": 1.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            thumb_dir=[0.75, -0.75, 0.0],
            index_dir=[-0.35, -0.95, 0.0],
        )
        r = build_hand(
            wrist=(0.62 + dx, 0.66 + dy, -0.02), scale=sc, tilt=-0.95 + jt(0.08), mirror_x=False,
            ext={"thumb": 0.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
        )
        return l, r

    if letter == "Z":
        # Left flat palm vertical; right flat palm horizontal perpendicular against it
        l = build_hand(
            wrist=(0.40 + dx, 0.70 + dy, 0.0), scale=sc, tilt=jt(0.07), mirror_x=True,
            ext={"thumb": 0.8, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
            spread=0.03,
        )
        r = build_hand(
            wrist=(0.66 + dx, 0.56 + dy, -0.02), scale=sc, tilt=-1.55 + jt(0.07), mirror_x=False,
            ext={"thumb": 0.8, "index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
            spread=0.03,
        )
        return l, r

    raise ValueError(f"Unknown letter: {letter}")


def generate_dataset():
    rng = np.random.default_rng(42)
    header = csv_header()

    X_all, y_all = [], []
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(LETTERS) + "\n")

    for class_idx, letter in enumerate(LETTERS):
        letter_dir = DATASET_DIR / letter
        letter_dir.mkdir(parents=True, exist_ok=True)
        csv_path = letter_dir / f"{letter}.csv"

        rows = []
        for _ in range(SAMPLES_PER_CLASS):
            left_pts, right_pts = _islrtc_pose(letter, rng)
            if left_pts is not None:
                left_pts = left_pts + rng.normal(0.0, 0.004, size=left_pts.shape).astype(np.float32)
                left_vec = np.round(left_pts.reshape(-1), 5).tolist()
            else:
                left_vec = [0.0] * 63

            if right_pts is not None:
                right_pts = right_pts + rng.normal(0.0, 0.004, size=right_pts.shape).astype(np.float32)
                right_vec = np.round(right_pts.reshape(-1), 5).tolist()
            else:
                right_vec = [0.0] * 63

            feat = left_vec + right_vec
            rows.append([letter] + feat)
            X_all.append(feat)
            y_all.append(class_idx)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

    return np.array(X_all, dtype=np.float32), np.array(y_all, dtype=np.int32)


if __name__ == "__main__":
    X_data, y_data = generate_dataset()
    metrics = train_mlp_from_arrays(X_data, y_data, LETTERS, epochs=220)
    print(f"Dataset generated: {metrics['total_samples']} samples across {metrics['classes_count']} classes ({SAMPLES_PER_CLASS}/class)")
    print(f"Held-out Test Accuracy ({metrics['test_samples']} samples): {metrics['test_accuracy']:.2f}%")
    print(f"Full Dataset Accuracy ({metrics['total_samples']} samples): {metrics['full_accuracy']:.2f}%")
    print(f"Saved weights -> {WEIGHTS_PATH}")
    print(f"Saved confusion matrix -> {CM_PATH}")

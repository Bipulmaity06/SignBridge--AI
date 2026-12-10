"""Shared utilities: dataset discovery, MediaPipe landmark extraction, and normalization."""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np

from src import config


@dataclass
class ClassDatasetInfo:
    """Metadata for one discovered class folder."""

    label: str
    source: str
    folder_path: Path
    image_paths: List[Path]
    image_count: int
    sample_size: Optional[Tuple[int, int]]


@dataclass
class IgnoredFolderInfo:
    """Metadata for a folder skipped during dataset discovery."""

    folder_path: Path
    image_count: int
    reason: str


def ensure_dirs() -> None:
    """Create standard project directories if they do not exist."""
    for d in (config.DATA_DIR, config.MODELS_DIR, config.OUTPUTS_DIR, config.TESTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_feature_columns() -> List[str]:
    """Return the 126 feature column names for landmarks.csv."""
    cols: List[str] = []
    for hand_idx in range(config.NUM_HANDS):
        for lm_idx in range(config.NUM_LANDMARKS_PER_HAND):
            for axis in ("x", "y", "z"):
                cols.append(f"h{hand_idx}_lm{lm_idx:02d}_{axis}")
    return cols


def _coerce_hands_list(hands_landmarks: Any) -> List[np.ndarray]:
    """Convert MediaPipe hand landmarks or raw arrays into a list of (21, 3) float32 arrays."""
    if hands_landmarks is None:
        return []

    # Flat 1D numpy/sequence input of length 63 or 126
    if isinstance(hands_landmarks, np.ndarray):
        arr = hands_landmarks.astype(np.float32)
        if arr.ndim == 1:
            if arr.size == config.SINGLE_HAND_DIM:
                hands = [arr.reshape(config.NUM_LANDMARKS_PER_HAND, 3)]
            elif arr.size == config.FEATURE_DIM:
                hands = [
                    arr[: config.SINGLE_HAND_DIM].reshape(config.NUM_LANDMARKS_PER_HAND, 3),
                    arr[config.SINGLE_HAND_DIM :].reshape(config.NUM_LANDMARKS_PER_HAND, 3),
                ]
            else:
                raise ValueError(f"Expected 63 or 126 features, got {arr.size}")
            return [h for h in hands if np.any(np.abs(h) > 1e-8)]
        if arr.ndim == 2 and arr.shape == (config.NUM_LANDMARKS_PER_HAND, 3):
            return [arr] if np.any(np.abs(arr) > 1e-8) else []
        if arr.ndim == 3 and arr.shape[1:] == (config.NUM_LANDMARKS_PER_HAND, 3):
            return [arr[i] for i in range(arr.shape[0]) if np.any(np.abs(arr[i]) > 1e-8)]
        raise ValueError(f"Unsupported ndarray shape for normalize(): {arr.shape}")

    if isinstance(hands_landmarks, Sequence) and len(hands_landmarks) == 0:
        return []

    # Check if sequence of numbers (63 or 126)
    if isinstance(hands_landmarks, Sequence) and isinstance(hands_landmarks[0], (int, float, np.floating, np.integer)):
        return _coerce_hands_list(np.asarray(hands_landmarks, dtype=np.float32))

    hands: List[np.ndarray] = []
    for hand in hands_landmarks:
        if hasattr(hand, "landmark"):
            pts = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand.landmark],
                dtype=np.float32,
            )
        else:
            pts = np.asarray(hand, dtype=np.float32).reshape(config.NUM_LANDMARKS_PER_HAND, 3)

        if np.any(np.abs(pts) > 1e-8):
            hands.append(pts)
    return hands


def normalize(hands_landmarks: Any) -> np.ndarray:
    """Normalize up to 2 hands of 21 (x, y, z) landmarks into a 126-element feature vector.

    Steps per specification:
    1. Sort hands consistently by wrist (landmark 0) x-position (tie-break by y).
    2. Subtract wrist (landmark 0) from all 21 landmarks of each hand.
    3. Divide each hand by its maximum absolute coordinate value (if > 0).
    4. Zero-pad to 126 values when fewer than 2 hands are detected.
    """
    hands = _coerce_hands_list(hands_landmarks)[: config.NUM_HANDS]
    output = np.zeros(config.FEATURE_DIM, dtype=np.float32)
    if not hands:
        return output

    # Sort consistently by wrist x (then wrist y) before centering the wrist at origin.
    hands_sorted = sorted(hands, key=lambda h: (float(h[0, 0]), float(h[0, 1])))

    for idx, pts in enumerate(hands_sorted):
        centered = pts - pts[0]
        max_abs = float(np.max(np.abs(centered)))
        if max_abs > 1e-8:
            centered = centered / max_abs
        start = idx * config.SINGLE_HAND_DIM
        output[start : start + config.SINGLE_HAND_DIM] = centered.reshape(-1)

    return output


def landmarks_from_mediapipe_results(results: Any) -> np.ndarray:
    """Convert MediaPipe Hands `process()` output to a normalized 126-D vector."""
    if results is None or not getattr(results, "multi_hand_landmarks", None):
        return np.zeros(config.FEATURE_DIM, dtype=np.float32)
    return normalize(results.multi_hand_landmarks)


def get_image_size(path: Path) -> Optional[Tuple[int, int]]:
    """Read (width, height) from JPEG/PNG/BMP headers quickly without decoding pixels."""
    try:
        with open(path, "rb") as f:
            header = f.read(32)
            if header[:8] == b"\x89PNG\r\n\x1a\n":
                w, h = struct.unpack(">II", header[16:24])
                return (w, h)
            if header[:2] == b"BM" and len(header) >= 26:
                w, h = struct.unpack("<ii", header[18:26])
                return (abs(w), abs(h))
            if header[:2] == b"\xff\xd8":
                f.seek(2)
                while True:
                    b = f.read(1)
                    if not b:
                        break
                    while b == b"\xff":
                        b = f.read(1)
                        if not b:
                            return None
                    marker = ord(b)
                    if 0xC0 <= marker <= 0xC3:
                        f.read(3)
                        h, w = struct.unpack(">HH", f.read(4))
                        return (w, h)
                    seg_len_bytes = f.read(2)
                    if len(seg_len_bytes) < 2:
                        break
                    seg_len = struct.unpack(">H", seg_len_bytes)[0]
                    f.seek(seg_len - 2, os.SEEK_CUR)
    except OSError:
        return None
    return None


def normalize_class_label(raw_name: str) -> Optional[str]:
    """Normalize folder name into '0'..'9' or 'A'..'Z', returning None if not a valid target."""
    cleaned = raw_name.strip()
    if cleaned.lower() in config.IGNORED_CLASSES:
        return None
    upper = cleaned.upper()
    if upper in config.CLASSES:
        return upper
    return None


def _collect_images(folder: Path) -> List[Path]:
    """Return sorted image file paths inside `folder` (non-recursive)."""
    if not folder.is_dir():
        return []
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda p: _natural_sort_key(p.name))


def _natural_sort_key(text: str) -> List[Any]:
    """Sort key that orders embedded numbers numerically (e.g. A2 before A10)."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def extract_sequence_group(label: str, filename: str, block_size: int = config.SEQUENCE_BLOCK_SIZE) -> str:
    """Derive a group ID from sequential filenames so adjacent frames stay in the same split."""
    nums = re.findall(r"\d+", Path(filename).stem)
    if nums:
        frame_id = int(nums[-1])
        block_id = frame_id // max(1, block_size)
        return f"{label}_blk_{block_id}"
    return f"{label}_file_{Path(filename).stem}"


def discover_dataset_classes(
    alphabet_dir: Path = config.ALPHABET_DATASET_DIR,
    digits_dir: Path = config.DIGITS_DATASET_DIR,
) -> Tuple[List[ClassDatasetInfo], List[IgnoredFolderInfo]]:
    """Automatically discover valid class folders and ignored folders across both datasets."""
    discovered: List[ClassDatasetInfo] = []
    ignored: List[IgnoredFolderInfo] = []

    # 1. Digits dataset
    if digits_dir.is_dir():
        for entry in sorted(digits_dir.iterdir(), key=lambda p: _natural_sort_key(p.name)):
            if not entry.is_dir():
                continue
            label = normalize_class_label(entry.name)
            if label is None:
                ignored.append(IgnoredFolderInfo(entry, len(_collect_images(entry)), "non-target class"))
                continue

            # Prefer 'Input Images - Sign <label>' and skip 'Output Images - Sign <label>' (skeleton overlay)
            input_subdirs = [
                sub
                for sub in entry.iterdir()
                if sub.is_dir() and sub.name.lower().startswith("input images")
            ]
            for sub in entry.iterdir():
                if sub.is_dir() and sub.name.lower().startswith("output images"):
                    ignored.append(
                        IgnoredFolderInfo(
                            sub,
                            len(_collect_images(sub)),
                            "annotated skeleton overlay duplicate of Input Images",
                        )
                    )

            target_folder = input_subdirs[0] if input_subdirs else entry
            imgs = _collect_images(target_folder)
            if len(imgs) < config.MIN_CLASS_IMAGES:
                ignored.append(
                    IgnoredFolderInfo(
                        target_folder,
                        len(imgs),
                        f"tiny folder (< {config.MIN_CLASS_IMAGES} images)",
                    )
                )
                continue

            sample_size = get_image_size(imgs[0]) if imgs else None
            discovered.append(
                ClassDatasetInfo(
                    label=label,
                    source="Digits",
                    folder_path=target_folder,
                    image_paths=imgs,
                    image_count=len(imgs),
                    sample_size=sample_size,
                )
            )

    # 2. Alphabet dataset
    if alphabet_dir.is_dir():
        for entry in sorted(alphabet_dir.iterdir(), key=lambda p: _natural_sort_key(p.name)):
            if not entry.is_dir():
                continue
            imgs = _collect_images(entry)
            if entry.name.lower() in config.IGNORED_CLASSES:
                ignored.append(
                    IgnoredFolderInfo(entry, len(imgs), f"ignored auxiliary class '{entry.name}'")
                )
                continue

            label = normalize_class_label(entry.name)
            if label is None:
                ignored.append(IgnoredFolderInfo(entry, len(imgs), "non-target class"))
                continue

            if len(imgs) < config.MIN_CLASS_IMAGES:
                ignored.append(
                    IgnoredFolderInfo(
                        entry,
                        len(imgs),
                        f"tiny folder (< {config.MIN_CLASS_IMAGES} images)",
                    )
                )
                continue

            sample_size = get_image_size(imgs[0]) if imgs else None
            discovered.append(
                ClassDatasetInfo(
                    label=label,
                    source="Alphabet",
                    folder_path=entry,
                    image_paths=imgs,
                    image_count=len(imgs),
                    sample_size=sample_size,
                )
            )

    # Sort classes canonically according to config.CLASSES
    order_map = {cls: i for i, cls in enumerate(config.CLASSES)}
    discovered.sort(key=lambda info: order_map.get(info.label, 999))
    return discovered, ignored


def load_model_bundle() -> Tuple[Any, Optional[Any], List[str], dict]:
    """Load the best trained model, optional scaler, class labels, and metadata."""
    if not config.LABELS_PATH.exists() or not config.MODEL_META_PATH.exists():
        raise FileNotFoundError(
            "Trained model artifacts not found in models/. Run `python src/train.py` first."
        )

    with open(config.LABELS_PATH, "r", encoding="utf-8") as f:
        labels: List[str] = json.load(f)

    with open(config.MODEL_META_PATH, "r", encoding="utf-8") as f:
        meta: dict = json.load(f)

    scaler = joblib.load(config.SCALER_PATH) if config.SCALER_PATH.exists() else None
    model_type = meta.get("best_model_type", "keras")

    if model_type == "keras":
        import tensorflow as tf

        model_path = Path(meta.get("best_model_path", config.BEST_MODEL_PATH))
        if not model_path.exists():
            model_path = config.MLP_MODEL_PATH
        model = tf.keras.models.load_model(model_path)
    else:
        model_path = Path(meta.get("best_model_path", config.RF_MODEL_PATH))
        model = joblib.load(model_path)

    return model, scaler, labels, meta


def predict_proba_single(
    features: np.ndarray,
    model: Any,
    scaler: Optional[Any],
    model_type: str,
) -> np.ndarray:
    """Return class probability vector (36,) for a single 126-D landmark vector."""
    x = features.reshape(1, -1).astype(np.float32)
    if scaler is not None:
        x = scaler.transform(x)

    if model_type == "keras":
        probs = model.predict(x, verbose=0)[0]
    elif hasattr(model, "predict_proba"):
        probs = model.predict_proba(x)[0]
    else:
        # Fallback if a classifier only exposes decision_function
        scores = model.decision_function(x)[0]
        exp_s = np.exp(scores - np.max(scores))
        probs = exp_s / np.sum(exp_s)
    return np.asarray(probs, dtype=np.float32)

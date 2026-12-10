"""STEP 8: Webcam data collection tool for fine-tuning / appending custom samples.

Usage:
    python src/collect.py --label A --samples 100
    python src/collect.py --label 5 --samples 100 --retrain
    python src/collect.py --retrain
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path
from typing import List

import cv2
import mediapipe as mp
import pandas as pd

# Allow running directly as `python src/collect.py` from workspace root
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import (
    ensure_dirs,
    get_feature_columns,
    landmarks_from_mediapipe_results,
    normalize_class_label,
)


def collect_samples(
    label: str,
    target_samples: int = 100,
    camera_index: int = config.CAMERA_INDEX,
    sample_delay: float = 0.05,
) -> int:
    """Capture webcam hand landmarks for `label` and append them to data/landmarks.csv."""
    ensure_dirs()
    norm_label = normalize_class_label(label)
    if norm_label is None:
        raise ValueError(
            f"Invalid label '{label}'. Must be one of 0-9 or A-Z."
        )

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at index {camera_index}. "
            "Check camera connection and permissions."
        )

    feature_cols = get_feature_columns()
    meta_cols = ["label", "source", "filename", "group_id", "image_hash", "num_hands_detected"]
    session_id = int(time.time())
    group_id = f"{norm_label}_webcam_{session_id}"

    rows: List[List[object]] = []
    recording = False
    last_capture_time = 0.0

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    print(f"Ready to collect {target_samples} samples for class '{norm_label}'.")
    print("Controls: [R] or [SPACE] = start/pause recording | [Q] = quit")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=config.MP_MAX_NUM_HANDS,
        min_detection_confidence=config.MP_LIVE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MP_LIVE_MIN_TRACKING_CONFIDENCE,
    ) as hands:
        try:
            while len(rows) < target_samples:
                ok, frame = cap.read()
                if not ok:
                    print("[WARNING] Webcam frame read failed.", file=sys.stderr)
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                hand_detected = bool(results.multi_hand_landmarks)
                if hand_detected:
                    for hand_lms in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

                now = time.time()
                if recording and hand_detected and (now - last_capture_time >= sample_delay):
                    vec = landmarks_from_mediapipe_results(results)
                    num_hands = min(len(results.multi_hand_landmarks), config.NUM_HANDS)
                    sample_name = f"webcam_{norm_label}_{session_id}_{len(rows):04d}.jpg"
                    vec_hash = hashlib.md5(vec.tobytes()).hexdigest()[:12]
                    rows.append(
                        [norm_label, "CustomWebcam", sample_name, group_id, vec_hash, num_hands]
                        + vec.tolist()
                    )
                    last_capture_time = now

                state_str = "RECORDING" if recording else "PAUSED (Press R/SPACE)"
                color = (60, 230, 100) if recording else (0, 185, 255)
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 75), (20, 24, 30), -1)
                cv2.putText(
                    frame,
                    f"Class: {norm_label} | Collected: {len(rows)}/{target_samples}",
                    (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Status: {state_str} | [Q]=Quit",
                    (14, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                )

                cv2.imshow("ASL Data Collection", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("r"), ord("R"), 32):
                    recording = not recording
        finally:
            cap.release()
            cv2.destroyAllWindows()

    if not rows:
        print("No samples recorded.")
        return 0

    new_df = pd.DataFrame(rows, columns=meta_cols + feature_cols)
    if config.LANDMARKS_CSV.exists():
        new_df.to_csv(config.LANDMARKS_CSV, mode="a", header=False, index=False)
    else:
        new_df.to_csv(config.LANDMARKS_CSV, index=False)

    print(f"Appended {len(rows)} samples for '{norm_label}' to {config.LANDMARKS_CSV}.")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect custom webcam ASL samples.")
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Target class label (0-9 or A-Z). Optional if only running --retrain.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Number of hand-detected frames to capture (default: 100).",
    )
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain and re-evaluate models after collecting samples.",
    )
    args = parser.parse_args()

    try:
        if args.label is None and not args.retrain:
            parser.error("Provide --label <CLASS> to collect data, or --retrain to retrain.")

        if args.label is not None:
            collect_samples(
                label=args.label,
                target_samples=args.samples,
                camera_index=args.camera,
                sample_delay=args.delay,
            )

        if args.retrain:
            from src.evaluate import evaluate_models
            from src.train import train_models

            print("\nRetraining models on updated dataset...")
            train_models()
            evaluate_models()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

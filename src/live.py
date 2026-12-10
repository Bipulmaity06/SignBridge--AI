"""STEP 6: Real-time OpenCV + MediaPipe webcam ASL recognition with word builder & TTS.

Usage:
    python src/live.py
    python src/live.py --camera 0 --threshold 0.65 --hold-sec 1.5
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# Allow running directly as `python src/live.py` from workspace root
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import (
    landmarks_from_mediapipe_results,
    load_model_bundle,
    predict_proba_single,
)


def speak_async(text: str) -> None:
    """Speak `text` in a daemon thread using pyttsx3 so the video loop never blocks."""
    cleaned = text.strip()
    if not cleaned:
        return

    def _run() -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.say(cleaned)
            engine.runAndWait()
        except Exception as exc:
            print(f"[TTS WARNING] Could not speak text: {exc}", file=sys.stderr)

    threading.Thread(target=_run, daemon=True).start()


def smooth_prediction(
    history: Deque[Optional[Tuple[str, float]]],
    min_votes: int = 3,
) -> Tuple[Optional[str], float]:
    """Return majority-voted label and its mean confidence across the smoothing window."""
    valid = [item for item in history if item is not None]
    if len(valid) < min_votes:
        return None, 0.0
    counts = Counter(lbl for lbl, _ in valid)
    top_label, top_count = counts.most_common(1)[0]
    if top_count < min_votes:
        return None, 0.0
    confs = [conf for lbl, conf in valid if lbl == top_label]
    return top_label, float(np.mean(confs))


def _draw_overlay(
    frame: np.ndarray,
    pred_label: Optional[str],
    pred_conf: float,
    hold_progress: float,
    fps: float,
    built_text: str,
    hand_detected: bool,
) -> None:
    """Render prediction badge, confidence bar, hold timer, FPS, and word builder."""
    h, w = frame.shape[:2]

    # Top HUD bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), (20, 24, 30), -1)
    cv2.rectangle(overlay, (0, h - 85), (w, h), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Prediction & Confidence
    if not hand_detected:
        status_text = "Sign: No hand detected"
        color = (140, 140, 150)
    elif pred_label is None:
        status_text = "Sign: ..."
        color = (0, 180, 255)
    else:
        status_text = f"Sign: {pred_label} ({pred_conf * 100:.1f}%)"
        color = (80, 230, 120)

    cv2.putText(frame, status_text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.95, color, 2)
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (w - 140, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (220, 220, 220),
        2,
    )

    # Confidence bar
    bar_x, bar_y, bar_w, bar_h = 16, 52, 260, 16
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 70, 80), -1)
    fill_w = int(bar_w * max(0.0, min(1.0, pred_conf)))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)
    cv2.putText(
        frame,
        "Confidence",
        (bar_x + bar_w + 10, bar_y + 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
    )

    # Hold-to-append progress bar
    hold_y = 80
    cv2.rectangle(frame, (bar_x, hold_y), (bar_x + bar_w, hold_y + 12), (70, 70, 80), -1)
    hold_fill = int(bar_w * max(0.0, min(1.0, hold_progress)))
    cv2.rectangle(frame, (bar_x, hold_y), (bar_x + hold_fill, hold_y + 12), (255, 200, 50), -1)
    cv2.putText(
        frame,
        "Hold Progress",
        (bar_x + bar_w + 10, hold_y + 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
    )

    # Bottom Word Builder bar
    display_text = built_text[-48:] if len(built_text) > 48 else built_text
    cv2.putText(
        frame,
        f"Text: {display_text}_",
        (16, h - 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        "Keys: [SPACE]=space  [BACKSPACE]=del  [C]=clear  [S]=speak  [Q]=quit",
        (16, h - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (185, 195, 205),
        1,
    )


def run_live(
    camera_index: int = config.CAMERA_INDEX,
    confidence_threshold: float = config.CONFIDENCE_THRESHOLD,
    hold_duration: float = config.HOLD_DURATION_SEC,
    smoothing_window: int = config.SMOOTHING_WINDOW,
) -> None:
    """Launch real-time webcam ASL recognition window."""
    model, scaler, labels, meta = load_model_bundle()
    model_type = meta.get("best_model_type", "keras")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at index {camera_index}. "
            "Verify a camera is connected and not in use by another app."
        )

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    history: Deque[Optional[Tuple[str, float]]] = deque(maxlen=smoothing_window)
    built_text = ""
    candidate_label: Optional[str] = None
    candidate_start: float = 0.0
    prev_time = time.time()

    print(f"Loaded {meta.get('best_model_name')} | Threshold={confidence_threshold} | Hold={hold_duration}s")
    print("Controls: SPACE=space, BACKSPACE=delete, C=clear, S=speak, Q=quit")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=config.MP_MAX_NUM_HANDS,
        min_detection_confidence=config.MP_LIVE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MP_LIVE_MIN_TRACKING_CONFIDENCE,
    ) as hands:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[WARNING] Failed to read frame from webcam.", file=sys.stderr)
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                hand_detected = bool(results.multi_hand_landmarks)
                if hand_detected:
                    for hand_lms in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(
                            frame,
                            hand_lms,
                            mp_hands.HAND_CONNECTIONS,
                            mp_styles.get_default_hand_landmarks_style(),
                            mp_styles.get_default_hand_connections_style(),
                        )

                    features = landmarks_from_mediapipe_results(results)
                    probs = predict_proba_single(features, model, scaler, model_type)
                    top_idx = int(np.argmax(probs))
                    top_conf = float(probs[top_idx])
                    if top_conf >= confidence_threshold:
                        history.append((labels[top_idx], top_conf))
                    else:
                        history.append(None)
                else:
                    history.append(None)

                pred_label, pred_conf = smooth_prediction(history)

                # Word builder hold timer
                now = time.time()
                hold_progress = 0.0
                if pred_label is not None:
                    if pred_label == candidate_label:
                        elapsed = now - candidate_start
                        hold_progress = min(1.0, elapsed / max(0.1, hold_duration))
                        if elapsed >= hold_duration:
                            built_text += pred_label
                            candidate_start = now  # Reset timer for deliberate double letters
                            hold_progress = 0.0
                    else:
                        candidate_label = pred_label
                        candidate_start = now
                else:
                    candidate_label = None
                    candidate_start = now

                fps = 1.0 / max(1e-5, now - prev_time)
                prev_time = now

                _draw_overlay(
                    frame,
                    pred_label,
                    pred_conf,
                    hold_progress,
                    fps,
                    built_text,
                    hand_detected,
                )
                cv2.imshow("ASL Sign Language Recognition", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key == 32:  # SPACE
                    built_text += " "
                elif key in (8, 127):  # BACKSPACE
                    built_text = built_text[:-1]
                elif key in (ord("c"), ord("C")):
                    built_text = ""
                elif key in (ord("s"), ord("S")):
                    speak_async(built_text)
        finally:
            cap.release()
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time ASL recognition via webcam.")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD)
    parser.add_argument("--hold-sec", type=float, default=config.HOLD_DURATION_SEC)
    parser.add_argument("--window", type=int, default=config.SMOOTHING_WINDOW)
    args = parser.parse_args()

    try:
        run_live(
            camera_index=args.camera,
            confidence_threshold=args.threshold,
            hold_duration=args.hold_sec,
            smoothing_window=args.window,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

"""STEP 0 & STEP 2: Dataset inspection and MediaPipe landmark extraction.

Usage:
    python src/extract.py
    python src/extract.py --inspect-only
    python src/extract.py --max-per-class 1500
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

# Allow running directly as `python src/extract.py` from workspace root
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import (
    ClassDatasetInfo,
    IgnoredFolderInfo,
    discover_dataset_classes,
    ensure_dirs,
    extract_sequence_group,
    get_feature_columns,
    landmarks_from_mediapipe_results,
)


def inspect_datasets(
    save_report: bool = True,
) -> Tuple[List[ClassDatasetInfo], List[IgnoredFolderInfo]]:
    """Inspect discovered datasets, print summary table, and emit imbalance/duplicate warnings."""
    discovered, ignored = discover_dataset_classes()
    if not discovered:
        raise FileNotFoundError(
            "No valid class folders found. Expected datasets at:\n"
            f"  - {config.ALPHABET_DATASET_DIR}\n"
            f"  - {config.DIGITS_DATASET_DIR}"
        )

    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("DATASET INSPECTION REPORT (STEP 0)")
    lines.append("=" * 78)
    lines.append(f"{'Class':<8} {'Source':<10} {'Images':>8} {'Image Size':>14}   {'Folder'}")
    lines.append("-" * 78)

    for info in discovered:
        size_str = f"{info.sample_size[0]}x{info.sample_size[1]}" if info.sample_size else "unknown"
        rel_folder = os.path.relpath(info.folder_path, config.BASE_DIR)
        lines.append(
            f"{info.label:<8} {info.source:<10} {info.image_count:>8} {size_str:>14}   {rel_folder}"
        )

    lines.append("-" * 78)
    total_images = sum(c.image_count for c in discovered)
    lines.append(f"Total valid classes: {len(discovered)} | Total raw images: {total_images}")

    if ignored:
        lines.append("\nIgnored folders:")
        for ig in ignored:
            rel = os.path.relpath(ig.folder_path, config.BASE_DIR)
            lines.append(f"  - {rel} ({ig.image_count} images): {ig.reason}")

    # Warnings: Class imbalance & near-duplicate frames
    counts = [c.image_count for c in discovered]
    min_c, max_c = min(counts), max(counts)
    lines.append("\nWARNINGS:")
    if max_c > min_c * 1.5:
        lines.append(
            f"  [!] CLASS IMBALANCE: Raw counts range from {min_c} (digits) to {max_c} "
            f"(letters) ({max_c / min_c:.1f}x ratio). Even with MAX_IMAGES_PER_CLASS="
            f"{config.MAX_IMAGES_PER_CLASS}, letters will outnumber digits ~3:1. "
            "Training will apply class weights and data augmentation."
        )
    lines.append(
        "  [!] NEAR-DUPLICATE FRAMES: The Kaggle ASL Alphabet dataset contains consecutive "
        "video frames with very small pose/lighting variation, and the Digits dataset contains "
        "some identical/near-identical frames. Training uses group-aware splitting on frame "
        "sequences and image hashes to reduce train/val/test leakage."
    )
    lines.append("=" * 78)

    report_text = "\n".join(lines)
    print(report_text)

    if save_report:
        ensure_dirs()
        with open(config.INSPECTION_REPORT_PATH, "w", encoding="utf-8") as f:
            f.write(report_text + "\n")

    return discovered, ignored


def _select_images(image_paths: List[Path], max_per_class: int) -> List[Path]:
    """Select up to `max_per_class` images evenly spaced across the sorted file list."""
    if max_per_class <= 0 or len(image_paths) <= max_per_class:
        return image_paths
    indices = np.linspace(0, len(image_paths) - 1, num=max_per_class, dtype=int)
    return [image_paths[i] for i in indices]


def _file_md5_short(path: Path) -> str:
    """Return first 12 hex characters of file MD5 hash."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


def extract_landmarks(max_per_class: int = config.MAX_IMAGES_PER_CLASS) -> pd.DataFrame:
    """Extract normalized 126-D MediaPipe hand landmarks from all discovered classes."""
    ensure_dirs()
    discovered, _ = inspect_datasets(save_report=True)

    feature_cols = get_feature_columns()
    meta_cols = ["label", "source", "filename", "group_id", "image_hash", "num_hands_detected"]

    rows: List[List[object]] = []
    report_lines: List[str] = [
        "=" * 78,
        "LANDMARK EXTRACTION REPORT (STEP 2)",
        "=" * 78,
        f"Max images per class : {max_per_class}",
        f"MediaPipe config     : static_image_mode={config.MP_STATIC_IMAGE_MODE}, "
        f"max_num_hands={config.MP_MAX_NUM_HANDS}, "
        f"min_det_conf={config.MP_MIN_DETECTION_CONFIDENCE}",
        "-" * 78,
        f"{'Class':<7} {'Source':<9} {'Sampled':>8} {'Detected':>9} {'Skipped':>8} {'Det. Rate':>10}",
        "-" * 78,
    ]

    mp_hands = mp.solutions.hands
    start_time = time.time()

    with mp_hands.Hands(
        static_image_mode=config.MP_STATIC_IMAGE_MODE,
        max_num_hands=config.MP_MAX_NUM_HANDS,
        min_detection_confidence=config.MP_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MP_MIN_TRACKING_CONFIDENCE,
    ) as hands:
        total_sampled = 0
        total_detected = 0

        for info in discovered:
            selected = _select_images(info.image_paths, max_per_class)
            detected_count = 0
            skipped_count = 0

            for img_path in selected:
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    skipped_count += 1
                    continue

                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                results = hands.process(img_rgb)

                if not results.multi_hand_landmarks:
                    skipped_count += 1
                    continue

                num_hands = min(len(results.multi_hand_landmarks), config.NUM_HANDS)
                vec = landmarks_from_mediapipe_results(results)
                group_id = extract_sequence_group(info.label, img_path.name)
                img_hash = _file_md5_short(img_path)

                rows.append(
                    [info.label, info.source, img_path.name, group_id, img_hash, num_hands]
                    + vec.tolist()
                )
                detected_count += 1

            sampled_count = len(selected)
            total_sampled += sampled_count
            total_detected += detected_count
            det_rate = (detected_count / sampled_count * 100.0) if sampled_count else 0.0

            line = (
                f"{info.label:<7} {info.source:<9} {sampled_count:>8} "
                f"{detected_count:>9} {skipped_count:>8} {det_rate:>9.2f}%"
            )
            print(line)
            report_lines.append(line)

    elapsed = time.time() - start_time
    overall_rate = (total_detected / total_sampled * 100.0) if total_sampled else 0.0
    report_lines.append("-" * 78)
    report_lines.append(
        f"TOTAL   {'All':<9} {total_sampled:>8} {total_detected:>9} "
        f"{total_sampled - total_detected:>8} {overall_rate:>9.2f}%"
    )
    report_lines.append(f"Elapsed time: {elapsed:.1f}s")
    report_lines.append(f"Saved landmarks CSV: {config.LANDMARKS_CSV}")
    report_lines.append("=" * 78)

    if not rows:
        raise RuntimeError(
            "No hands were detected in any image. Check dataset images and detection thresholds."
        )

    df = pd.DataFrame(rows, columns=meta_cols + feature_cols)
    df.to_csv(config.LANDMARKS_CSV, index=False)

    report_text = "\n".join(report_lines)
    with open(config.EXTRACTION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    print("\n" + report_text)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect datasets and extract MediaPipe landmarks.")
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Only run dataset inspection and print summary without extracting landmarks.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=config.MAX_IMAGES_PER_CLASS,
        help=f"Maximum images sampled per class (default: {config.MAX_IMAGES_PER_CLASS}).",
    )
    args = parser.parse_args()

    try:
        if args.inspect_only:
            inspect_datasets(save_report=True)
        else:
            extract_landmarks(max_per_class=args.max_per_class)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

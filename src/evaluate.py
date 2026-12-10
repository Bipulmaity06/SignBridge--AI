"""STEP 5: Model evaluation, confusion matrix, top confused pairs, and markdown report.

Usage:
    python src/evaluate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

# Allow running directly as `python src/evaluate.py` from workspace root
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import ensure_dirs, load_model_bundle

# Domain knowledge notes for common ASL sign confusions
PAIR_SUGGESTIONS: Dict[Tuple[str, str], str] = {
    ("0", "O"): (
        "Digits '0' and letter 'O' share the same closed-circle fingerspelling posture; "
        "include thumb-to-index contact angle/distance features or context-aware letter/digit decoding."
    ),
    ("2", "V"): (
        "Digit '2' and letter 'V' both extend index + middle fingers in a V-shape; "
        "distinguish via finger spread angle, palm orientation, or domain context."
    ),
    ("1", "D"): (
        "Digit '1' and letter 'D' both extend the index finger upward; "
        "add thumb-to-middle-finger tip distance features to separate D's loop from 1's tucked thumb."
    ),
    ("6", "W"): (
        "Digit '6' and letter 'W' both extend index, middle, and ring fingers; "
        "separate using thumb-to-pinky contact (present in '6', absent in 'W')."
    ),
    ("M", "N"): (
        "Letters 'M' and 'N' differ mainly in whether 3 vs 2 fingers drape over the thumb; "
        "ensure good z-depth/front-view lighting or add explicit knuckle-over-thumb pairwise distances."
    ),
    ("M", "S"): (
        "'M' and 'S' are both closed-fist variations; "
        "use thumb tip relative to index/ring PIP joints and capture higher-res hand crops."
    ),
    ("M", "T"): (
        "'M' and 'T' differ by thumb placement between index/middle ('T') vs under ring ('M'); "
        "use finer landmark distance ratios."
    ),
    ("N", "S"): (
        "'N' and 'S' both curl fingers over/around the thumb; "
        "add relative fingertip-to-thumb distances and diverse camera angles."
    ),
    ("N", "T"): (
        "'N' and 'T' differ by one finger draping over the thumb; "
        "collect clearer front-facing samples and add pairwise finger-joint distances."
    ),
    ("S", "T"): (
        "'S' and 'T' are closed fists differing only in thumb tuck position; "
        "add thumb-to-index-MCP/PIP vector features."
    ),
    ("A", "S"): (
        "'A' and 'S' are closed fists differing in thumb resting along side ('A') vs across front ('S'); "
        "add thumb-to-finger-MCP relative features."
    ),
    ("E", "S"): (
        "'E' and 'S' are compact curled fists; "
        "collect additional samples under varied lighting so MediaPipe tracks curled fingertips accurately."
    ),
    ("K", "V"): (
        "'K' and 'V' both raise index and middle fingers; "
        "distinguish by thumb tip position between the two fingers in 'K'."
    ),
    ("U", "V"): (
        "'U' and 'V' differ only by index-middle finger spread; "
        "add normalized distance between landmarks 8 and 12."
    ),
    ("R", "U"): (
        "'R' and 'U' differ by crossed vs parallel index/middle fingers; "
        "include x/z crossing offset features."
    ),
}


def _suggest_fix_for_pair(a: str, b: str) -> str:
    """Return a targeted diagnostic fix for a confused class pair."""
    key = tuple(sorted((a, b)))
    if key in PAIR_SUGGESTIONS:
        return PAIR_SUGGESTIONS[key]
    return (
        f"Collect more varied webcam samples for '{a}' and '{b}' (via src/collect.py) "
        "and consider adding explicit pairwise fingertip-to-thumb distance/angle features."
    )


def _plot_confusion_matrix(cm: np.ndarray, labels: List[str], out_path: Path) -> None:
    """Save a readable normalized/raw 36x36 confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(16, 14))
    cm_norm = cm.astype(np.float32)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm_norm, row_sums, out=np.zeros_like(cm_norm), where=row_sums > 0) * 100.0

    sns.heatmap(
        cm_pct,
        annot=cm,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Row-Normalized Recall (%)"},
        ax=ax,
        annot_kws={"size": 7},
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("ASL Digits (0-9) & Letters (A-Z) Test Confusion Matrix", fontsize=14)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_training_curves(history_path: Path, out_path: Path) -> bool:
    """Plot Keras MLP training/validation accuracy and loss curves."""
    if not history_path.exists():
        return False

    with open(history_path, "r", encoding="utf-8") as f:
        hist = json.load(f)

    epochs = range(1, len(hist.get("loss", [])) + 1)
    if not epochs:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Accuracy
    if "accuracy" in hist:
        axes[0].plot(epochs, hist["accuracy"], label="Train Accuracy", linewidth=2)
    if "val_accuracy" in hist:
        axes[0].plot(epochs, hist["val_accuracy"], label="Val Accuracy", linewidth=2)
    axes[0].set_title("Keras MLP Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    if "loss" in hist:
        axes[1].plot(epochs, hist["loss"], label="Train Loss", linewidth=2)
    if "val_loss" in hist:
        axes[1].plot(epochs, hist["val_loss"], label="Val Loss", linewidth=2)
    axes[1].set_title("Keras MLP Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def _top_confused_pairs(
    cm: np.ndarray, labels: List[str], top_k: int = 10
) -> List[dict]:
    """Return top-k unordered or directional confused pairs sorted by total off-diagonal errors."""
    pairs = []
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            err_ij = int(cm[i, j])
            err_ji = int(cm[j, i])
            total = err_ij + err_ji
            if total > 0:
                pairs.append(
                    {
                        "pair": f"{labels[i]} / {labels[j]}",
                        "class_a": labels[i],
                        "class_b": labels[j],
                        "a_as_b": err_ij,
                        "b_as_a": err_ji,
                        "total_errors": total,
                        "suggestion": _suggest_fix_for_pair(labels[i], labels[j]),
                    }
                )
    pairs.sort(key=lambda d: (-d["total_errors"], d["pair"]))
    return pairs[:top_k]


def evaluate_models() -> dict:
    """Evaluate the best model on the held-out test split and write outputs/report.md."""
    ensure_dirs()
    if not config.TEST_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"{config.TEST_SPLIT_PATH} not found. Run `python src/train.py` first."
        )

    model, scaler, labels, meta = load_model_bundle()
    data = np.load(config.TEST_SPLIT_PATH)
    X_test_scaled = data["X_test_scaled"]
    y_test = data["y_test"]

    model_type = meta.get("best_model_type", "keras")
    if model_type == "keras":
        probs = model.predict(X_test_scaled, verbose=0)
    else:
        probs = model.predict_proba(X_test_scaled)

    y_pred = np.argmax(probs, axis=1)
    test_acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(len(labels))), zero_division=0
    )

    per_class = []
    for i, lbl in enumerate(labels):
        per_class.append(
            {
                "label": lbl,
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(supp[i]),
            }
        )

    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(labels))))
    _plot_confusion_matrix(cm, labels, config.CONFUSION_MATRIX_PATH)
    curves_plotted = _plot_training_curves(config.HISTORY_PATH, config.TRAINING_CURVES_PATH)
    top_pairs = _top_confused_pairs(cm, labels, top_k=10)

    cls_report_text = classification_report(
        y_test, y_pred, target_names=labels, digits=4, zero_division=0
    )

    # Print console summary
    print("=" * 72)
    print(f"EVALUATION SUMMARY ({meta.get('best_model_name', 'Best Model')})")
    print("=" * 72)
    print(f"Test Accuracy   : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"Test Macro-F1   : {macro_f1:.4f}")
    print(f"Test Weighted-F1: {weighted_f1:.4f}")
    print("\nPer-class report:")
    print(cls_report_text)

    print("\nTop 10 Most Confused Pairs:")
    if not top_pairs:
        print("  None (0 errors on test split).")
    else:
        for rank, p in enumerate(top_pairs, 1):
            print(
                f"  {rank:>2}. {p['pair']:<7} -> total={p['total_errors']:>3} "
                f"({p['class_a']}->{p['class_b']}: {p['a_as_b']}, "
                f"{p['class_b']}->{p['class_a']}: {p['b_as_a']})"
            )
            print(f"      Fix: {p['suggestion']}")

    # Save JSON metrics
    metrics_payload = {
        "best_model_name": meta.get("best_model_name"),
        "test_accuracy": test_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "top_confused_pairs": top_pairs,
        "model_comparison": meta.get("models", []),
    }
    with open(config.EVAL_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Build outputs/report.md
    md: List[str] = [
        "# ASL Sign Language Recognition Evaluation Report",
        "",
        "## 1. Summary",
        f"- **Selected Best Model**: {meta.get('best_model_name')}",
        f"- **Test Accuracy**: **{test_acc * 100:.2f}%** ({test_acc:.4f})",
        f"- **Macro F1**: {macro_f1:.4f}",
        f"- **Weighted F1**: {weighted_f1:.4f}",
        f"- **Split Strategy**: {meta.get('split_mode')}",
        (
            f"- **Split Sizes**: Train raw={meta['split_counts']['train_raw']} "
            f"(augmented={meta['split_counts']['train_augmented']}), "
            f"Val={meta['split_counts']['val']}, Test={meta['split_counts']['test']}"
        ),
        "",
        "## 2. Model Comparison",
        "| Model | Val Accuracy | Test Accuracy | Test Macro-F1 | Train Time (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in meta.get("models", []):
        md.append(
            f"| {m['name']} | {m['val_acc']:.4f} | {m['test_acc']:.4f} | "
            f"{m['test_f1']:.4f} | {m['train_time_sec']:.2f} |"
        )

    md.extend(
        [
            "",
            "## 3. Visualizations",
            "- Confusion Matrix: `outputs/confusion_matrix.png`",
        ]
    )
    if curves_plotted:
        md.append("- Training Curves: `outputs/training_curves.png`")

    md.extend(
        [
            "",
            "## 4. Top 10 Most Confused Pairs & Suggested Fixes",
        ]
    )
    if not top_pairs:
        md.append("No off-diagonal confusions observed on the test set.")
    else:
        md.append("| Rank | Pair | Total Errors | Breakdown | Suggested Fix |")
        md.append("|---:|---|---:|---|---|")
        for rank, p in enumerate(top_pairs, 1):
            breakdown = f"{p['class_a']}→{p['class_b']}: {p['a_as_b']}, {p['class_b']}→{p['class_a']}: {p['b_as_a']}"
            md.append(
                f"| {rank} | {p['pair']} | {p['total_errors']} | {breakdown} | {p['suggestion']} |"
            )

    md.extend(
        [
            "",
            "## 5. Per-Class Precision, Recall, and F1",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for c in per_class:
        md.append(
            f"| {c['label']} | {c['precision']:.4f} | {c['recall']:.4f} | "
            f"{c['f1']:.4f} | {c['support']} |"
        )

    md.extend(
        [
            "",
            "## 6. Dataset Notes & Residual Risks",
            "- **Class Imbalance**: The ASL Digits dataset contains 500 raw images per digit (`0`-`9`), "
            f"whereas the ASL Alphabet dataset contains 3,000 raw images per letter (`A`-`Z`, capped at "
            f"{config.MAX_IMAGES_PER_CLASS}). Balanced class weights and landmark augmentation mitigate this.",
            "- **Near-Duplicate / Sequential Frames**: Both datasets come from burst/video captures with "
            "high frame-to-frame similarity (and exact duplicate files in Digits). Grouping by sequence blocks "
            f"(size={config.SEQUENCE_BLOCK_SIZE}) and file MD5 hash prevents adjacent-frame leakage across splits, "
            "though samples recorded in the same studio session/background still share lighting and signer identity.",
            "- **Static vs Dynamic Signs**: ASL letters `J` and `Z` are motion signs in real ASL; static-frame "
            "classifiers recognize their end/hold pose only.",
        ]
    )

    with open(config.REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"\nSaved confusion matrix : {config.CONFUSION_MATRIX_PATH}")
    if curves_plotted:
        print(f"Saved training curves  : {config.TRAINING_CURVES_PATH}")
    print(f"Saved markdown report  : {config.REPORT_MD_PATH}")
    return metrics_payload


def main() -> None:
    try:
        evaluate_models()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

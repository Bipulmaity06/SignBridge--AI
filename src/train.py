"""STEP 3 & STEP 4: Landmark augmentation and model training (Keras MLP + sklearn baselines).

Usage:
    python src/train.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

# Allow running directly as `python src/train.py` from workspace root
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import ensure_dirs, get_feature_columns


def _build_merged_groups(df: pd.DataFrame) -> np.ndarray:
    """Merge group IDs for exact duplicate image hashes within the same class."""
    groups = df["group_id"].astype(str).tolist()
    if "image_hash" not in df.columns:
        return np.array(groups, dtype=object)

    hash_to_group: Dict[Tuple[str, str], str] = {}
    merged: List[str] = []
    for label, grp, h in zip(df["label"], groups, df["image_hash"]):
        key = (str(label), str(h))
        if key not in hash_to_group:
            hash_to_group[key] = str(grp)
        merged.append(hash_to_group[key])
    return np.array(merged, dtype=object)


def group_stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    seed: int = config.RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Split indices into train/val/test (70/15/15) stratified per class and grouped by sequence."""
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    min_groups_per_class = min(
        len(np.unique(groups[y == cls_idx])) for cls_idx in np.unique(y)
    )
    split_mode = (
        f"per-class group-aware stratified split (sequence block size={config.SEQUENCE_BLOCK_SIZE}, "
        f"min_groups_per_class={min_groups_per_class})"
    )

    for cls_idx in np.unique(y):
        cls_indices = np.where(y == cls_idx)[0]
        cls_groups = groups[cls_indices]
        unique_groups = np.unique(cls_groups)

        # Fallback if a class has fewer than 3 groups (rare, e.g. tiny custom dataset)
        if len(unique_groups) < 3:
            perm = rng.permutation(cls_indices)
            n = len(perm)
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            if n_train + n_val >= n:
                n_train = max(1, n - 2)
                n_val = 1
            train_idx.extend(perm[:n_train].tolist())
            val_idx.extend(perm[n_train : n_train + n_val].tolist())
            test_idx.extend(perm[n_train + n_val :].tolist())
            split_mode = "hybrid group/stratified split (fallback for classes with <3 groups)"
            continue

        # Shuffle unique groups and greedily assign to match target sample counts
        perm_groups = rng.permutation(unique_groups)
        group_to_indices = {g: cls_indices[cls_groups == g] for g in perm_groups}

        total_n = len(cls_indices)
        target_val = total_n * val_ratio
        target_test = total_n * (1.0 - train_ratio - val_ratio)

        # Reserve 1 group each for val and test first to guarantee non-empty splits
        g_val: List[str] = [perm_groups[0]]
        g_test: List[str] = [perm_groups[1]]
        g_train: List[str] = []

        val_count = len(group_to_indices[perm_groups[0]])
        test_count = len(group_to_indices[perm_groups[1]])

        for g in perm_groups[2:]:
            g_size = len(group_to_indices[g])
            if val_count < target_val:
                g_val.append(g)
                val_count += g_size
            elif test_count < target_test:
                g_test.append(g)
                test_count += g_size
            else:
                g_train.append(g)

        # Ensure train isn't empty if groups were very large
        if not g_train and len(g_val) > 1:
            g_train.append(g_val.pop())
        if not g_train and len(g_test) > 1:
            g_train.append(g_test.pop())

        for g in g_train:
            train_idx.extend(group_to_indices[g].tolist())
        for g in g_val:
            val_idx.extend(group_to_indices[g].tolist())
        for g in g_test:
            test_idx.extend(group_to_indices[g].tolist())

    return (
        np.array(train_idx, dtype=int),
        np.array(val_idx, dtype=int),
        np.array(test_idx, dtype=int),
        split_mode,
    )


def _augment_single_sample(vec: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply random mirror, rotation, anisotropic scaling, and jitter to a 126-D landmark vector."""
    out = vec.copy().reshape(config.NUM_HANDS, config.NUM_LANDMARKS_PER_HAND, 3)

    do_mirror = rng.random() < config.AUGMENT_MIRROR_PROB
    angle_rad = np.deg2rad(rng.uniform(-config.AUGMENT_ROTATION_DEG, config.AUGMENT_ROTATION_DEG))
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

    sx = rng.uniform(*config.AUGMENT_SCALE_RANGE)
    sy = rng.uniform(*config.AUGMENT_SCALE_RANGE)
    sz = rng.uniform(*config.AUGMENT_SCALE_RANGE)

    for h in range(config.NUM_HANDS):
        hand = out[h]
        if not np.any(np.abs(hand) > 1e-8):
            continue

        if do_mirror:
            hand[:, 0] = -hand[:, 0]

        # 2D rotation around wrist (origin) in x-y plane
        x = hand[:, 0].copy()
        y = hand[:, 1].copy()
        hand[:, 0] = cos_a * x - sin_a * y
        hand[:, 1] = sin_a * x + cos_a * y

        # Scaling
        hand[:, 0] *= sx
        hand[:, 1] *= sy
        hand[:, 2] *= sz

        # Jitter noise (keep wrist anchored at origin)
        noise = rng.normal(0.0, config.AUGMENT_JITTER_STD, size=hand.shape).astype(np.float32)
        noise[0] = 0.0
        hand += noise
        hand[0] = 0.0

        out[h] = hand

    return out.reshape(-1).astype(np.float32)


def augment_training_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    copies: int = config.AUGMENT_COPIES,
    seed: int = config.RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Augment training landmarks only, returning combined original + augmented samples."""
    if copies <= 0:
        return X_train, y_train

    rng = np.random.default_rng(seed)
    aug_X_list = [X_train]
    aug_y_list = [y_train]

    for _ in range(copies):
        aug_batch = np.stack([_augment_single_sample(x, rng) for x in X_train], axis=0)
        aug_X_list.append(aug_batch)
        aug_y_list.append(y_train.copy())

    X_combined = np.concatenate(aug_X_list, axis=0)
    y_combined = np.concatenate(aug_y_list, axis=0)

    perm = rng.permutation(len(X_combined))
    return X_combined[perm], y_combined[perm]


def build_mlp_model(num_classes: int, input_dim: int = config.FEATURE_DIM):
    """Build Model A: Keras MLP (Dense 256 -> BN -> Dropout -> Dense 128 -> Dropout -> Softmax)."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(config.RANDOM_SEED)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,), name="landmarks_input"),
            tf.keras.layers.Dense(config.MLP_HIDDEN_UNITS[0], activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(config.MLP_DROPOUT_RATES[0]),
            tf.keras.layers.Dense(config.MLP_HIDDEN_UNITS[1], activation="relu"),
            tf.keras.layers.Dropout(config.MLP_DROPOUT_RATES[1]),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="asl_landmark_mlp",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.MLP_LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_models() -> dict:
    """Load extracted landmarks, split, augment train, train MLP + baselines, and save best."""
    import tensorflow as tf

    ensure_dirs()
    if not config.LANDMARKS_CSV.exists():
        raise FileNotFoundError(
            f"{config.LANDMARKS_CSV} not found. Run `python src/extract.py` first."
        )

    df = pd.read_csv(config.LANDMARKS_CSV)
    feature_cols = get_feature_columns()

    # Canonical class list present in CSV, ordered by config.CLASSES
    present_labels = [c for c in config.CLASSES if c in set(df["label"].astype(str))]
    if len(present_labels) < 2:
        raise ValueError(f"Need at least 2 classes to train, found: {present_labels}")

    label_to_idx = {lbl: i for i, lbl in enumerate(present_labels)}
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].astype(str).map(label_to_idx).to_numpy(dtype=np.int64)
    groups = _build_merged_groups(df)

    # 1. Group-aware stratified 70/15/15 split
    train_idx, val_idx, test_idx, split_mode = group_stratified_split(X, y, groups)
    X_train_raw, y_train_raw = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    print(f"Split mode : {split_mode}")
    print(f"Raw split  : train={len(X_train_raw)}, val={len(X_val)}, test={len(X_test)}")

    # 2. Augment training set ONLY
    X_train_aug, y_train_aug = augment_training_data(X_train_raw, y_train_raw)
    print(f"Augmented  : train={len(X_train_aug)} (x{1 + config.AUGMENT_COPIES})")

    # 3. Fit StandardScaler on augmented training features only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_aug).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    # Save exact held-out test split for evaluate.py
    np.savez(
        config.TEST_SPLIT_PATH,
        X_test=X_test,
        X_test_scaled=X_test_scaled,
        y_test=y_test,
        X_val=X_val,
        X_val_scaled=X_val_scaled,
        y_val=y_val,
    )

    # Class weights for imbalanced classes (digits vs letters)
    unique_cls = np.unique(y_train_aug)
    cw_values = compute_class_weight("balanced", classes=unique_cls, y=y_train_aug)
    class_weight_dict = {int(c): float(w) for c, w in zip(unique_cls, cw_values)}

    # -----------------------------------------------------------------------
    # Model A: Keras MLP
    # -----------------------------------------------------------------------
    print("\n--- Training Model A: Keras MLP ---")
    t0 = time.time()
    mlp = build_mlp_model(num_classes=len(present_labels))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.MIN_LR,
            verbose=1,
        ),
    ]

    history = mlp.fit(
        X_train_scaled,
        y_train_aug,
        validation_data=(X_val_scaled, y_val),
        epochs=config.MLP_EPOCHS,
        batch_size=config.MLP_BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=2,
    )
    mlp_time = time.time() - t0

    mlp_val_probs = mlp.predict(X_val_scaled, verbose=0)
    mlp_val_pred = np.argmax(mlp_val_probs, axis=1)
    mlp_val_acc = float(accuracy_score(y_val, mlp_val_pred))

    mlp_test_probs = mlp.predict(X_test_scaled, verbose=0)
    mlp_test_pred = np.argmax(mlp_test_probs, axis=1)
    mlp_test_acc = float(accuracy_score(y_test, mlp_test_pred))
    mlp_test_f1 = float(f1_score(y_test, mlp_test_pred, average="macro"))
    print(
        f"Keras MLP -> Val Acc: {mlp_val_acc:.4f} | Test Acc: {mlp_test_acc:.4f} | "
        f"Test Macro-F1: {mlp_test_f1:.4f} ({mlp_time:.1f}s)"
    )

    mlp.save(config.MLP_MODEL_PATH)

    # Save training history
    hist_serializable = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }
    with open(config.HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(hist_serializable, f, indent=2)

    # -----------------------------------------------------------------------
    # Model B1: RandomForest Baseline
    # -----------------------------------------------------------------------
    print("\n--- Training Model B1: RandomForest Baseline ---")
    t1 = time.time()
    rf = RandomForestClassifier(
        n_estimators=config.RF_N_ESTIMATORS,
        class_weight="balanced",
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X_train_scaled, y_train_aug)
    rf_time = time.time() - t1

    rf_val_acc = float(accuracy_score(y_val, rf.predict(X_val_scaled)))
    rf_test_pred = rf.predict(X_test_scaled)
    rf_test_acc = float(accuracy_score(y_test, rf_test_pred))
    rf_test_f1 = float(f1_score(y_test, rf_test_pred, average="macro"))
    print(
        f"RandomForest -> Val Acc: {rf_val_acc:.4f} | Test Acc: {rf_test_acc:.4f} | "
        f"Test Macro-F1: {rf_test_f1:.4f} ({rf_time:.1f}s)"
    )
    joblib.dump(rf, config.RF_MODEL_PATH)

    # -----------------------------------------------------------------------
    # Model B2: SVM (RBF) Baseline
    # -----------------------------------------------------------------------
    print("\n--- Training Model B2: SVM (RBF) Baseline ---")
    t2 = time.time()
    svm = SVC(
        C=config.SVM_C,
        kernel="rbf",
        class_weight="balanced",
        probability=True,
        random_state=config.RANDOM_SEED,
    )
    svm.fit(X_train_scaled, y_train_aug)
    svm_time = time.time() - t2

    svm_val_acc = float(accuracy_score(y_val, svm.predict(X_val_scaled)))
    svm_test_pred = svm.predict(X_test_scaled)
    svm_test_acc = float(accuracy_score(y_test, svm_test_pred))
    svm_test_f1 = float(f1_score(y_test, svm_test_pred, average="macro"))
    print(
        f"SVM (RBF) -> Val Acc: {svm_val_acc:.4f} | Test Acc: {svm_test_acc:.4f} | "
        f"Test Macro-F1: {svm_test_f1:.4f} ({svm_time:.1f}s)"
    )
    joblib.dump(svm, config.SVM_MODEL_PATH)

    # -----------------------------------------------------------------------
    # Select & Save Best Model (by Validation Accuracy)
    # -----------------------------------------------------------------------
    candidates = [
        {
            "name": "Keras MLP",
            "type": "keras",
            "val_acc": mlp_val_acc,
            "test_acc": mlp_test_acc,
            "test_f1": mlp_test_f1,
            "train_time_sec": round(mlp_time, 2),
            "path": str(config.BEST_MODEL_PATH),
        },
        {
            "name": "RandomForest",
            "type": "sklearn",
            "val_acc": rf_val_acc,
            "test_acc": rf_test_acc,
            "test_f1": rf_test_f1,
            "train_time_sec": round(rf_time, 2),
            "path": str(config.RF_MODEL_PATH),
        },
        {
            "name": "SVM (RBF)",
            "type": "sklearn",
            "val_acc": svm_val_acc,
            "test_acc": svm_test_acc,
            "test_f1": svm_test_f1,
            "train_time_sec": round(svm_time, 2),
            "path": str(config.SVM_MODEL_PATH),
        },
    ]

    best = max(candidates, key=lambda c: c["val_acc"])
    if best["type"] == "keras":
        mlp.save(config.BEST_MODEL_PATH)

    joblib.dump(scaler, config.SCALER_PATH)
    with open(config.LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(present_labels, f, indent=2)

    meta = {
        "best_model_name": best["name"],
        "best_model_type": best["type"],
        "best_model_path": best["path"],
        "num_classes": len(present_labels),
        "feature_dim": config.FEATURE_DIM,
        "split_mode": split_mode,
        "split_counts": {
            "train_raw": int(len(X_train_raw)),
            "train_augmented": int(len(X_train_aug)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "models": candidates,
    }
    with open(config.MODEL_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"\nBest model (by val accuracy): {best['name']} "
        f"(Val={best['val_acc']:.4f}, Test={best['test_acc']:.4f})"
    )
    print(f"Saved artifacts to {config.MODELS_DIR}")
    return meta


def main() -> None:
    try:
        train_models()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

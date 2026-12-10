"""Unit tests for shared landmark normalization and utilities."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import normalize, normalize_class_label


def _make_mock_mp_hand(offset_x: float = 0.0, offset_y: float = 0.0, scale: float = 1.0):
    """Create a MediaPipe-like hand landmark object with 21 points."""
    landmarks = []
    for i in range(21):
        landmarks.append(
            SimpleNamespace(
                x=offset_x + scale * (i * 0.01),
                y=offset_y + scale * (i * 0.02),
                z=scale * (-i * 0.005),
            )
        )
    return SimpleNamespace(landmark=landmarks)


def test_normalize_empty_returns_zeros():
    vec = normalize([])
    assert vec.shape == (config.FEATURE_DIM,)
    assert vec.dtype == np.float32
    assert np.all(vec == 0.0)


def test_normalize_single_hand_translation_and_scale_invariance():
    hand_a = _make_mock_mp_hand(offset_x=0.2, offset_y=0.3, scale=1.0)
    hand_b = _make_mock_mp_hand(offset_x=0.7, offset_y=0.8, scale=2.5)

    vec_a = normalize([hand_a])
    vec_b = normalize([hand_b])

    assert vec_a.shape == (126,)
    # Wrist landmark 0 must be centered at (0, 0, 0)
    assert np.allclose(vec_a[:3], 0.0)
    # Second hand slot must be zero-padded
    assert np.all(vec_a[63:] == 0.0)
    # Max abs of first hand must be 1.0
    assert np.isclose(np.max(np.abs(vec_a[:63])), 1.0)
    # Translation + uniform scale invariance
    assert np.allclose(vec_a, vec_b, atol=1e-5)


def test_normalize_two_hands_sorted_consistently_by_wrist_x():
    left_hand = _make_mock_mp_hand(offset_x=0.2, offset_y=0.5, scale=1.0)
    right_hand = _make_mock_mp_hand(offset_x=0.8, offset_y=0.5, scale=2.0)

    # Modify right_hand landmark 1 slightly so the two normalized shapes differ
    right_hand.landmark[1].x += 0.3

    vec_lr = normalize([left_hand, right_hand])
    vec_rl = normalize([right_hand, left_hand])

    assert np.allclose(vec_lr, vec_rl, atol=1e-6)
    assert np.isclose(np.max(np.abs(vec_lr[:63])), 1.0)
    assert np.isclose(np.max(np.abs(vec_lr[63:])), 1.0)


def test_normalize_rejects_invalid_array_length():
    with pytest.raises(ValueError):
        normalize(np.zeros(42, dtype=np.float32))


def test_normalize_class_label():
    assert normalize_class_label("a") == "A"
    assert normalize_class_label("0") == "0"
    assert normalize_class_label("nothing") is None
    assert normalize_class_label("space") is None
    assert normalize_class_label("del") is None

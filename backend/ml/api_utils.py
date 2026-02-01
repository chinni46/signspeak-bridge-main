"""ML utilities for API usage.

Extracted from realtime_predict.py to avoid TTS dependencies.
"""

from pathlib import Path
from typing import Dict, Tuple

import cv2
import json
import numpy as np
import tensorflow as tf


def _parse_language_and_alphabet(full_label: str) -> Tuple[str, str]:
    """Parse language and alphabet from language-prefixed label."""
    parts = full_label.split("_", maxsplit=1)
    if len(parts) != 2:
        return "", ""
    return parts[0].strip().upper(), parts[1].strip().upper()


def _load_metadata(labels_path: Path) -> Dict:
    """Load labels.json metadata."""
    if not labels_path.exists():
        raise FileNotFoundError(
            f"labels.json not found at {labels_path.resolve()}. Train model first."
        )
    with labels_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _preprocess_roi(
    roi_bgr: np.ndarray,
    img_size: Tuple[int, int],
    channels: int,
) -> tf.Tensor:
    """Convert BGR ROI -> RGB float32 batch in [0,1] with expected size."""

    if channels != 3:
        raise ValueError("This pipeline currently expects channels=3.")

    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    roi_rgb = cv2.resize(roi_rgb, (img_size[1], img_size[0]), interpolation=cv2.INTER_LINEAR)
    x = roi_rgb.astype(np.float32) / 255.0
    x = np.expand_dims(x, axis=0)
    # Convert to TensorFlow tensor to match training format
    x = tf.convert_to_tensor(x, dtype=tf.float32)
    return x

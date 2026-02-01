"""evaluate.py

Multi-language sign language recognition evaluation pipeline.

Reads:
- models/{language}/model.h5
- models/{language}/labels.json
- models/{language}/splits.json

Outputs:
- Accuracy on the saved test split
- Confusion matrix (printed + optional plot)
- Classification report

Run:
    python evaluate.py --language asl
    python evaluate.py --language isl
    python evaluate.py --language bsl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def _decode_and_resize(
    file_path: tf.Tensor,
    label_index: tf.Tensor,
    img_size: Tuple[int, int],
    channels: int,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read image file, decode, resize, and normalize to [0,1]."""

    image_bytes = tf.io.read_file(file_path)
    image = tf.io.decode_image(image_bytes, channels=channels, expand_animations=False)
    image.set_shape([None, None, channels])
    image = tf.image.resize(image, img_size, method=tf.image.ResizeMethod.BILINEAR)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label_index


def _make_dataset(
    abs_paths: List[str],
    label_indices: List[int],
    img_size: Tuple[int, int],
    channels: int,
    batch_size: int,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((abs_paths, label_indices))
    ds = ds.map(
        lambda p, y: _decode_and_resize(p, y, img_size, channels),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def create_config(language: str) -> Dict[str, Path]:
    """Create configuration for specified language."""
    language = language.lower()
    
    model_dir = Path("models") / language
    
    return {
        "model_path": model_dir / "model.h5",
        "labels_path": model_dir / "labels.json",
        "splits_path": model_dir / "splits.json",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate sign language recognition model")
    parser.add_argument(
        "--language", 
        type=str, 
        required=True, 
        choices=["asl", "isl", "bsl"],
        help="Sign language to evaluate (asl, isl, or bsl)"
    )
    args = parser.parse_args()
    
    paths = create_config(args.language)
    model_path = paths["model_path"]
    labels_path = paths["labels_path"]
    splits_path = paths["splits_path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path.resolve()}\n"
            f"Train first using: python train.py --language {args.language}"
        )
    if not labels_path.exists() or not splits_path.exists():
        raise FileNotFoundError(
            f"Missing metadata files for {args.language}. Expected models/{args.language}/labels.json and models/{args.language}/splits.json.\n"
            f"Train first using: python train.py --language {args.language}"
        )

    with labels_path.open("r", encoding="utf-8") as f:
        labels_meta: Dict = json.load(f)

    class_names: List[str] = list(labels_meta["class_names"])
    label_to_index: Dict[str, int] = dict(labels_meta["label_to_index"])
    language: str = labels_meta["language"]
    img_size = tuple(labels_meta["img_size"])  # type: ignore[assignment]
    channels = int(labels_meta["channels"])

    with splits_path.open("r", encoding="utf-8") as f:
        splits: Dict = json.load(f)

    def to_abs(path_str: str) -> str:
        p = Path(path_str)
        if p.is_absolute():
            return str(p)
        return str((Path.cwd() / p).resolve())

    test_paths = [to_abs(p) for p in splits["test"]["paths"]]
    test_labels_str = splits["test"]["labels"]
    test_label_indices = [label_to_index[lbl] for lbl in test_labels_str]

    test_ds = _make_dataset(
        abs_paths=test_paths,
        label_indices=test_label_indices,
        img_size=img_size,  # type: ignore[arg-type]
        channels=channels,
        batch_size=32,
    )

    model = tf.keras.models.load_model(str(model_path))

    # Predict probabilities and convert to class indices.
    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = np.array(test_label_indices, dtype=np.int64)

    acc = accuracy_score(y_true, y_pred)
    print(f"{language.upper()} Test accuracy: {acc * 100:.2f}%")

    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(cm)

    # Helpful per-class metrics.
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))


if __name__ == "__main__":
    main()

"""train.py

Multi-language sign language recognition training pipeline.

Supports one-language-per-model architecture for ASL, ISL, BSL, and future languages.

Dataset layout (STRICT requirement):
- datasets/{language}/A/
  - img1.jpg
  - img2.jpg
- datasets/{language}/B/
  - ...
- datasets/{language}/C/
  - ...

Each subfolder name is treated as the alphabet class label (A-Z only, no language prefix).

Outputs:
- models/{language}/model.h5            (trained model)
- models/{language}/labels.json          (class names, index mapping)
- models/{language}/splits.json          (deterministic train/val/test file lists)

Run:
    python train.py --language asl
    python train.py --language isl
    python train.py --language bsl
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from model import build_model


@dataclass(frozen=True)
class Config:
    """Central configuration for reproducibility."""

    language: str
    
    data_dir: Path
    model_dir: Path
    model_path: Path
    labels_path: Path
    splits_path: Path

    img_size: Tuple[int, int] = (96, 96)
    channels: int = 3

    batch_size: int = 32
    seed: int = 42

    test_size: float = 0.10
    val_size: float = 0.10  # fraction of full dataset (not of train)

    epochs: int = 30
    learning_rate: float = 1e-3
    
    def __post_init__(self):
        # Validate language
        if self.language.lower() not in {'asl', 'isl', 'bsl'}:
            raise ValueError(f"Unsupported language: {self.language}. Supported: asl, isl, bsl")


def _list_image_files(data_dir: Path) -> Tuple[List[Path], List[str]]:
    """Collect image file paths and alphabet labels from class subdirectories.
    
    Expected structure: datasets/{language}/A/, datasets/{language}/B/, etc.
    Labels are alphabet-only (A-Z), no language prefix.
    """

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir.resolve()}\n"
            f"Expected: datasets/{{language}}/A, datasets/{{language}}/B, ..."
        )

    class_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(
            f"No class subfolders found under {data_dir.resolve()}. "
            "Create folders like datasets/asl/A, datasets/asl/B, ..."
        )

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    file_paths: List[Path] = []
    labels: List[str] = []

    for class_dir in class_dirs:
        class_name = class_dir.name.upper()
        # Validate sign language gesture labels (A-Z letters + common gestures)
        valid_gestures = {'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
                         'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
                         'DEL', 'NOTHING', 'SPACE'}
        if class_name not in valid_gestures:
            raise ValueError(
                f"Invalid class folder '{class_name}'. Expected letters A-Z or common gestures: DEL, NOTHING, SPACE."
            )
        
        for fp in class_dir.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in exts:
                file_paths.append(fp)
                labels.append(class_name)

    if not file_paths:
        raise ValueError(
            f"No images found under {data_dir.resolve()}. "
            "Supported extensions: .jpg, .jpeg, .png, .bmp, .webp"
        )

    return file_paths, labels




def _create_splits(
    file_paths: Sequence[Path],
    labels: Sequence[str],
    seed: int,
    test_size: float,
    val_size: float,
) -> Dict[str, Dict[str, List[str]]]:
    """Create deterministic train/val/test split and return as serializable dict.

    Returns:
        {
          "train": {"paths": [...], "labels": [...]},
          "val":   {"paths": [...], "labels": [...]},
          "test":  {"paths": [...], "labels": [...]}
        }

    Paths are stored as POSIX-ish strings relative to dataset root for portability.
    """

    # Convert to numpy for sklearn.
    paths_np = np.array([str(p.as_posix()) for p in file_paths])
    labels_np = np.array(list(labels))

    # First split out test.
    x_trainval, x_test, y_trainval, y_test = train_test_split(
        paths_np,
        labels_np,
        test_size=test_size,
        random_state=seed,
        stratify=labels_np,
    )

    # val_size is fraction of full dataset, so compute relative fraction of trainval.
    val_fraction_of_trainval = val_size / (1.0 - test_size)

    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval,
        y_trainval,
        test_size=val_fraction_of_trainval,
        random_state=seed,
        stratify=y_trainval,
    )

    return {
        "train": {"paths": x_train.tolist(), "labels": y_train.tolist()},
        "val": {"paths": x_val.tolist(), "labels": y_val.tolist()},
        "test": {"paths": x_test.tolist(), "labels": y_test.tolist()},
    }


def _build_label_mapping(all_labels: Sequence[str]) -> Tuple[List[str], Dict[str, int]]:
    """Create stable class ordering and mapping."""

    class_names = sorted(set(all_labels))
    label_to_index = {name: i for i, name in enumerate(class_names)}
    return class_names, label_to_index




def _decode_and_resize(
    file_path: tf.Tensor,
    label_index: tf.Tensor,
    img_size: Tuple[int, int],
    channels: int,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read image file, decode, resize, and normalize to [0,1]."""

    image_bytes = tf.io.read_file(file_path)
    # decode_image supports jpg/png/etc. It returns uint8.
    image = tf.io.decode_image(image_bytes, channels=channels, expand_animations=False)
    image.set_shape([None, None, channels])
    image = tf.image.resize(image, img_size, method=tf.image.ResizeMethod.BILINEAR)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label_index


def _make_dataset(
    abs_paths: Sequence[str],
    labels: Sequence[str],
    label_to_index: Dict[str, int],
    img_size: Tuple[int, int],
    channels: int,
    batch_size: int,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    """Create tf.data pipeline for images."""

    label_indices = [label_to_index[lbl] for lbl in labels]

    ds = tf.data.Dataset.from_tensor_slices((list(abs_paths), label_indices))

    if training:
        ds = ds.shuffle(buffer_size=len(abs_paths), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(
        lambda p, y: _decode_and_resize(p, y, img_size, channels),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # Apply augmentation only for training.
    if training:
        augment = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip(mode="horizontal"),
                tf.keras.layers.RandomRotation(factor=0.05),
                tf.keras.layers.RandomZoom(height_factor=0.10, width_factor=0.10),
                tf.keras.layers.RandomContrast(factor=0.10),
            ],
            name="augmentation",
        )

        ds = ds.map(
            lambda x, y: (augment(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def create_config(language: str) -> Config:
    """Create configuration for specified language."""
    language = language.lower()
    
    data_dir = Path("datasets") / language
    model_dir = Path("models") / language
    
    return Config(
        language=language,
        data_dir=data_dir,
        model_dir=model_dir,
        model_path=model_dir / "model.h5",
        labels_path=model_dir / "labels.json",
        splits_path=model_dir / "splits.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sign language recognition model")
    parser.add_argument(
        "--language", 
        type=str, 
        required=True, 
        choices=["asl", "isl", "bsl"],
        help="Sign language to train (asl, isl, or bsl)"
    )
    args = parser.parse_args()
    
    cfg = create_config(args.language)

    # Reduce TF log noise for production training scripts.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    cfg.model_dir.mkdir(parents=True, exist_ok=True)

    file_paths, str_labels = _list_image_files(cfg.data_dir)
    class_names, label_to_index = _build_label_mapping(str_labels)

    splits = _create_splits(
        file_paths=file_paths,
        labels=str_labels,
        seed=cfg.seed,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
    )

    # Save class mapping and splits for exact reproducibility in evaluate.py.
    with cfg.labels_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "language": cfg.language,
                "class_names": class_names,
                "label_to_index": label_to_index,
                "num_classes": len(class_names),
                "img_size": list(cfg.img_size),
                "channels": cfg.channels,
            },
            f,
            indent=2,
        )

    with cfg.splits_path.open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    # Build absolute paths (from stored POSIX paths) robustly.
    # Stored paths are relative-ish like data/A/img.jpg or absolute depending on source.
    def to_abs(path_str: str) -> str:
        p = Path(path_str)
        if p.is_absolute():
            return str(p)
        return str((Path.cwd() / p).resolve())

    train_paths = [to_abs(p) for p in splits["train"]["paths"]]
    val_paths = [to_abs(p) for p in splits["val"]["paths"]]
    test_paths = [to_abs(p) for p in splits["test"]["paths"]]

    train_labels = splits["train"]["labels"]
    val_labels = splits["val"]["labels"]
    test_labels = splits["test"]["labels"]

    train_ds = _make_dataset(
        abs_paths=train_paths,
        labels=train_labels,
        label_to_index=label_to_index,
        img_size=cfg.img_size,
        channels=cfg.channels,
        batch_size=cfg.batch_size,
        training=True,
        seed=cfg.seed,
    )

    val_ds = _make_dataset(
        abs_paths=val_paths,
        labels=val_labels,
        label_to_index=label_to_index,
        img_size=cfg.img_size,
        channels=cfg.channels,
        batch_size=cfg.batch_size,
        training=False,
        seed=cfg.seed,
    )

    test_ds = _make_dataset(
        abs_paths=test_paths,
        labels=test_labels,
        label_to_index=label_to_index,
        img_size=cfg.img_size,
        channels=cfg.channels,
        batch_size=cfg.batch_size,
        training=False,
        seed=cfg.seed,
    )

    model = build_model(
        input_shape=(cfg.img_size[0], cfg.img_size[1], cfg.channels),
        num_classes=len(class_names),
        base_filters=32,
        dropout_rate=0.25,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks: List[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(cfg.model_path),
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs,
        callbacks=callbacks,
    )

    # Ensure final model exists at the required location.
    # ModelCheckpoint already writes best model; this is just an extra safety write.
    model.save(str(cfg.model_path), include_optimizer=False)

    # Quick final check on test set.
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test accuracy: {test_acc * 100:.2f}%")

    # If you need >=90% and you're not hitting it:
    # - Increase img_size to (128,128)
    # - Increase epochs
    # - Increase base_filters
    # - Ensure dataset is clean and only single-hand alphabet gestures

    _ = history  # explicit (keeps linters happy if enabled)


if __name__ == "__main__":
    main()

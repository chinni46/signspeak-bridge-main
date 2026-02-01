"""model.py

CNN architecture for single-hand sign language alphabet recognition.

This file intentionally contains only model definition code (no training).
"""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf


def build_model(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    base_filters: int = 32,
    dropout_rate: float = 0.25,
) -> tf.keras.Model:
    """Build a compact, CPU-friendly CNN classifier.

    Notes:
    - Uses SeparableConv2D blocks to reduce compute on CPU.
    - Includes BatchNorm to stabilize training.
    - Ends with GlobalAveragePooling to reduce parameters.

    Args:
        input_shape: Model input shape (H, W, C).
        num_classes: Number of gesture classes.
        base_filters: Starting number of filters (scales width of network).
        dropout_rate: Dropout applied before classifier head.

    Returns:
        Compiled (uncompiled) Keras model.
    """

    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")

    inputs = tf.keras.Input(shape=input_shape, name="image")

    # Small stem conv.
    x = tf.keras.layers.Conv2D(
        base_filters,
        kernel_size=3,
        strides=2,
        padding="same",
        use_bias=False,
        name="stem_conv",
    )(inputs)
    x = tf.keras.layers.BatchNormalization(name="stem_bn")(x)
    x = tf.keras.layers.ReLU(name="stem_relu")(x)

    def sep_block(x_in: tf.Tensor, filters: int, block_name: str) -> tf.Tensor:
        """Depthwise-separable conv block with residual-like stability."""

        x = tf.keras.layers.SeparableConv2D(
            filters,
            kernel_size=3,
            padding="same",
            depthwise_initializer="he_normal",
            pointwise_initializer="he_normal",
            use_bias=False,
            name=f"{block_name}_sepconv",
        )(x_in)
        x = tf.keras.layers.BatchNormalization(name=f"{block_name}_bn")(x)
        x = tf.keras.layers.ReLU(name=f"{block_name}_relu")(x)
        x = tf.keras.layers.MaxPool2D(pool_size=2, name=f"{block_name}_pool")(x)
        return x

    # Feature extractor blocks.
    x = sep_block(x, base_filters, "b1")
    x = sep_block(x, base_filters * 2, "b2")
    x = sep_block(x, base_filters * 4, "b3")

    # Lightweight head.
    x = tf.keras.layers.SeparableConv2D(
        base_filters * 4,
        kernel_size=3,
        padding="same",
        use_bias=False,
        name="head_sepconv",
    )(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
    x = tf.keras.layers.ReLU(name="head_relu")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout")(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="probs",
        kernel_initializer="glorot_uniform",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="asl_cnn")
    return model

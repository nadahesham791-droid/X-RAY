"""Three required TensorFlow/Keras neural architectures and exact hand-parameter verifier.

Models:
- Model A: Custom 4-block CNN built from scratch (Conv2D + BatchNorm + ReLU + MaxPool + GAP + Dense).
- Model B: Pretrained VGG16 (ImageNet) with frozen convolutional base + GAP binary head.
- Model C: Fine-tuned VGG16 initialized from Model B weights, unfreezing block5 only.

Note on VGG16 graph topology:
We connect directly from `base_model.input` to `base_model.output` (flattened Functional graph)
so that:
1. `model.summary()` displays every single VGG16 Conv2D layer matching hand calculations.
2. Unfreezing `block5` layers works uniformly across Keras 2 and Keras 3.
3. Grad-CAM extraction on `block5_conv3` operates without nested-graph disconnects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import tensorflow as tf


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    base_filters: int = 32,
    num_blocks: int = 4,
    kernel_size: int = 3,
    dense_units: int = 128,
    use_batchnorm: bool = True,
    use_dropout: bool = True,
    dropout_rate: float = 0.4,
) -> tf.keras.Model:
    """Build Model A: Custom CNN from scratch with explicit bias for exact AIE231 formulas.

    Default configuration (`base_filters=32, num_blocks=4, dense_units=128, use_batchnorm=True`):
      Block 1 (32):  Conv2D = (3*3*3 + 1)*32   =     896 | BN =   128 (64T / 64NT)
      Block 2 (64):  Conv2D = (3*3*32 + 1)*64  =  18,496 | BN =   256 (128T / 128NT)
      Block 3 (128): Conv2D = (3*3*64 + 1)*128 =  73,856 | BN =   512 (256T / 256NT)
      Block 4 (256): Conv2D = (3*3*128 + 1)*256= 295,168 | BN = 1,024 (512T / 512NT)
      Dense(128):    256 * 128 + 128           =  32,896
      Dense(1):      128 * 1 + 1               =     129
      Total: 423,361 params (422,401 trainable, 960 non-trainable).
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_xray")
    x = inputs

    for block_idx in range(num_blocks):
        filters = base_filters * (2**block_idx)
        x = tf.keras.layers.Conv2D(
            filters=filters,
            kernel_size=(kernel_size, kernel_size),
            padding="same",
            use_bias=True,
            kernel_initializer="he_normal",
            name=f"conv_block{block_idx + 1}",
        )(x)
        if use_batchnorm:
            x = tf.keras.layers.BatchNormalization(name=f"bn_block{block_idx + 1}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_block{block_idx + 1}")(x)
        x = tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2), name=f"pool_block{block_idx + 1}"
        )(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    if use_dropout and dropout_rate > 0:
        x = tf.keras.layers.Dropout(dropout_rate, name="dropout_gap")(x)

    x = tf.keras.layers.Dense(
        dense_units,
        activation="relu",
        kernel_initializer="he_normal",
        name="dense_head",
    )(x)
    if use_dropout and dropout_rate > 0:
        x = tf.keras.layers.Dropout(dropout_rate, name="dropout_head")(x)

    outputs = tf.keras.layers.Dense(
        1, activation="sigmoid", dtype="float32", name="output_sigmoid"
    )(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="model_a_custom_cnn")


def build_vgg16_frozen(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    weights: Optional[str] = "imagenet",
    dense_units: int = 256,
    use_dropout: bool = True,
    dropout_rate: float = 0.4,
    head_dropout_rate: float = 0.3,
) -> tf.keras.Model:
    """Build Model B: VGG16 transfer learning with completely frozen convolutional base.

    Parameter breakdown (with `dense_units=256`):
      VGG16 conv base (13 Conv2D layers, frozen): 14,714,688 non-trainable params
      Dense(256): 512 * 256 + 256                =    131,328 trainable params
      Dense(1):   256 * 1 + 1                    =        257 trainable params
      Total: 14,846,273 params (131,585 trainable, 14,714,688 non-trainable).
    """
    base_model = tf.keras.applications.VGG16(
        weights=weights,
        include_top=False,
        input_shape=input_shape,
    )
    for layer in base_model.layers:
        layer.trainable = False

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(base_model.output)
    if use_dropout and dropout_rate > 0:
        x = tf.keras.layers.Dropout(dropout_rate, name="dropout_gap")(x)

    x = tf.keras.layers.Dense(
        dense_units,
        activation="relu",
        kernel_initializer="he_normal",
        name="dense_head",
    )(x)
    if use_dropout and head_dropout_rate > 0:
        x = tf.keras.layers.Dropout(head_dropout_rate, name="dropout_head")(x)

    outputs = tf.keras.layers.Dense(
        1, activation="sigmoid", dtype="float32", name="output_sigmoid"
    )(x)

    return tf.keras.Model(
        inputs=base_model.input, outputs=outputs, name="model_b_vgg16_frozen"
    )


def unfreeze_vgg16_last_block(
    model: tf.keras.Model, unfreeze_prefix: str = "block5"
) -> tf.keras.Model:
    """Unfreeze only the final VGG16 convolutional block (block5) and classification head.

    Parameter breakdown after unfreezing `block5` (3 Conv2D layers x 2,359,808 = 7,079,424):
      Frozen (blocks 1-4):      7,635,264 non-trainable params
      Unfrozen (block5 + head): 7,211,009 trainable params
      Total:                   14,846,273 params.
    """
    head_layer_names = {
        "global_avg_pool",
        "dropout_gap",
        "dense_head",
        "dropout_head",
        "output_sigmoid",
    }
    for layer in model.layers:
        if layer.name.startswith(unfreeze_prefix) or layer.name in head_layer_names:
            layer.trainable = True
        elif layer.name.startswith(("block1", "block2", "block3", "block4")):
            layer.trainable = False
    return model


def build_vgg16_finetuned(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    weights: Optional[str] = "imagenet",
    init_from_checkpoint: Optional[Path | str] = None,
    dense_units: int = 256,
    use_dropout: bool = True,
    dropout_rate: float = 0.4,
    head_dropout_rate: float = 0.3,
    unfreeze_prefix: str = "block5",
) -> tf.keras.Model:
    """Build Model C: VGG16 fine-tuning starting from best Model B checkpoint.

    If `init_from_checkpoint` exists on disk, loads Model B's trained classification head
    and ImageNet base before unfreezing `block5`.
    """
    if init_from_checkpoint is not None and Path(init_from_checkpoint).exists():
        loaded = tf.keras.models.load_model(str(init_from_checkpoint), compile=False)
        model = tf.keras.Model(
            inputs=loaded.inputs,
            outputs=loaded.outputs,
            name="model_c_vgg16_finetuned",
        )
    else:
        loaded = build_vgg16_frozen(
            input_shape=input_shape,
            weights=weights,
            dense_units=dense_units,
            use_dropout=use_dropout,
            dropout_rate=dropout_rate,
            head_dropout_rate=head_dropout_rate,
        )
        model = tf.keras.Model(
            inputs=loaded.inputs,
            outputs=loaded.outputs,
            name="model_c_vgg16_finetuned",
        )

    return unfreeze_vgg16_last_block(model, unfreeze_prefix=unfreeze_prefix)


def build_model_from_config(config: Dict[str, Any]) -> tf.keras.Model:
    """Factory creating Model A, Model B, or Model C from a loaded YAML configuration."""
    m_cfg = config["model"]
    img_h, img_w = config["data"].get("image_size", [224, 224])
    channels = int(config["data"].get("channels", 3))
    input_shape = (int(img_h), int(img_w), channels)
    model_type = m_cfg["type"].lower()

    if model_type == "custom_cnn":
        return build_custom_cnn(
            input_shape=input_shape,
            base_filters=int(m_cfg.get("base_filters", 32)),
            num_blocks=int(m_cfg.get("num_blocks", 4)),
            kernel_size=int(m_cfg.get("kernel_size", 3)),
            dense_units=int(m_cfg.get("dense_units", 128)),
            use_batchnorm=bool(m_cfg.get("use_batchnorm", True)),
            use_dropout=bool(m_cfg.get("use_dropout", True)),
            dropout_rate=float(m_cfg.get("dropout_rate", 0.4)),
        )
    if model_type == "vgg16_frozen":
        return build_vgg16_frozen(
            input_shape=input_shape,
            weights=m_cfg.get("weights", "imagenet"),
            dense_units=int(m_cfg.get("dense_units", 256)),
            use_dropout=bool(m_cfg.get("use_dropout", True)),
            dropout_rate=float(m_cfg.get("dropout_rate", 0.4)),
            head_dropout_rate=float(m_cfg.get("head_dropout_rate", 0.3)),
        )
    if model_type == "vgg16_finetuned":
        return build_vgg16_finetuned(
            input_shape=input_shape,
            weights=m_cfg.get("weights", "imagenet"),
            init_from_checkpoint=m_cfg.get("init_from_checkpoint"),
            dense_units=int(m_cfg.get("dense_units", 256)),
            use_dropout=bool(m_cfg.get("use_dropout", True)),
            dropout_rate=float(m_cfg.get("dropout_rate", 0.4)),
            head_dropout_rate=float(m_cfg.get("head_dropout_rate", 0.3)),
            unfreeze_prefix=str(m_cfg.get("unfreeze_prefix", "block5")),
        )
    raise ValueError(f"Unknown model type in config: {model_type}")


def build_optimizer(
    optimizer_name: str, learning_rate: float, momentum: float = 0.9
) -> tf.keras.optimizers.Optimizer:
    """Instantiate one of the three AIE231-required optimizers (SGD, SGD+Momentum, Adam)."""
    name = optimizer_name.lower()
    if name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.0)
    if name in ("sgd_momentum", "sgd+momentum"):
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=momentum)
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    raise ValueError(
        f"Unsupported optimizer '{optimizer_name}'. Expected 'sgd', 'sgd_momentum', or 'adam'."
    )


def get_parameter_counts(model: tf.keras.Model) -> Dict[str, int]:
    """Return total, trainable, and non-trainable parameter counts from Keras."""
    trainable = int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))
    non_trainable = int(
        sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)
    )
    return {
        "total_params": trainable + non_trainable,
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
    }


def _get_layer_in_out_shapes(layer: tf.keras.layers.Layer) -> Tuple[Any, Any]:
    """Safely inspect input and output shapes across Keras 2 and Keras 3."""
    in_shape = None
    out_shape = None
    try:
        in_shape = layer.input_shape
    except AttributeError:
        try:
            if layer.input is not None:
                in_shape = tuple(layer.input.shape)
        except Exception:
            in_shape = None

    try:
        out_shape = layer.output_shape
    except AttributeError:
        try:
            if layer.output is not None:
                out_shape = tuple(layer.output.shape)
        except Exception:
            out_shape = None

    return in_shape, out_shape


def verify_hand_parameter_calculations(model: tf.keras.Model) -> pd.DataFrame:
    """Compute every layer's parameters manually by AIE231 formulas and verify exact match.

    Formulas applied:
    - Conv2D: (K_h * K_w * C_in + bias) * filters
    - BatchNormalization: 4 * C_in (2*C_in trainable gamma/beta, 2*C_in non-trainable stats)
    - Dense: in_features * units + (units if use_bias else 0)
    - Parameter-free layers (Input, ReLU, MaxPooling2D, GAP, Dropout, Flatten): 0

    Raises AssertionError if ANY layer differs from Keras `layer.count_params()`.

    Returns
    -------
    pd.DataFrame
        Layer-by-layer verification table with formula string, hand count, Keras count,
        trainable status, and output shape.
    """
    records: List[Dict[str, Any]] = []
    hand_total = 0
    hand_trainable = 0

    for layer in model.layers:
        in_shape, out_shape = _get_layer_in_out_shapes(layer)
        keras_params = int(layer.count_params())

        if isinstance(layer, tf.keras.layers.Conv2D):
            k_h, k_w = layer.kernel_size
            c_in = (
                int(in_shape[-1])
                if in_shape is not None
                else int(layer.kernel.shape[2])
            )
            filters = int(layer.filters)
            bias_term = 1 if layer.use_bias else 0
            hand_params = (k_h * k_w * c_in + bias_term) * filters
            hand_tr = hand_params if layer.trainable else 0
            formula = f"({k_h}x{k_w}x{c_in} + {bias_term}) x {filters}"

        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            c_in = (
                int(in_shape[-1])
                if in_shape is not None
                else int(layer.gamma.shape[0])
            )
            hand_params = 4 * c_in
            hand_tr = 2 * c_in if layer.trainable else 0
            formula = f"4 x {c_in} ({2 * c_in}T + {2 * c_in}NT)"

        elif isinstance(layer, tf.keras.layers.Dense):
            in_feat = (
                int(in_shape[-1])
                if in_shape is not None
                else int(layer.kernel.shape[0])
            )
            units = int(layer.units)
            bias_term = units if layer.use_bias else 0
            hand_params = in_feat * units + bias_term
            hand_tr = hand_params if layer.trainable else 0
            formula = f"{in_feat} x {units} + {bias_term}"

        else:
            hand_params = 0
            hand_tr = 0
            formula = "0 (parameter-free)"

        assert hand_params == keras_params, (
            f"Hand parameter mismatch in layer '{layer.name}': "
            f"hand={hand_params} vs keras={keras_params}"
        )

        hand_total += hand_params
        hand_trainable += hand_tr
        records.append(
            {
                "layer_name": layer.name,
                "layer_type": layer.__class__.__name__,
                "output_shape": str(out_shape),
                "trainable": bool(layer.trainable),
                "formula": formula,
                "hand_params": hand_params,
                "keras_params": keras_params,
                "match": hand_params == keras_params,
            }
        )

    keras_counts = get_parameter_counts(model)
    assert hand_total == keras_counts["total_params"], (
        f"Total hand params ({hand_total}) != Keras total ({keras_counts['total_params']})"
    )
    assert hand_trainable == keras_counts["trainable_params"], (
        f"Trainable hand params ({hand_trainable}) != Keras trainable "
        f"({keras_counts['trainable_params']})"
    )

    return pd.DataFrame(records)


def find_last_conv_layer_name(model: tf.keras.Model) -> str:
    """Locate the final Conv2D layer in a model (used by Grad-CAM explainability)."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError(f"No Conv2D layer found in model '{model.name}'.")

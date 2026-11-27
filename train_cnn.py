#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UTS Object Detection and Recognition - Bagian III
Implementasi dan optimasi Convolutional Neural Network (CNN) untuk klasifikasi
citra makanan tradisional Indonesia (rendang, gado-gado, bakso).

Masukan : data/processed/{train,val,test,unseen,unseen_own,train_aug}/<kelas>/*.jpg
          (keluaran prepare_dataset.py dari Bagian I)
Keluaran: outputs/part3/ (model, metrik JSON/CSV, grafik, Grad-CAM)

Percobaan:
  baseline   : CNN dari nol tanpa regularisasi (pembanding)
  optimized  : CNN dari nol + BatchNorm + GAP + Dropout + augmentasi + AdamW
               + label smoothing + cosine decay + early stopping
  transfer   : MobileNetV2 / EfficientNetB0 pralatih ImageNet (head, lalu fine-tuning)

Contoh:
  python train_cnn.py --experiments baseline optimized transfer
  python train_cnn.py --search 8            # pencarian hiperparameter acak
  python train_cnn.py --ablation            # studi ablasi komponen optimasi
"""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from scipy import stats as sps  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import keras  # noqa: E402
from keras import layers  # noqa: E402

LOGGER = logging.getLogger("train_cnn")
EVAL_SPLITS = ["val", "test", "unseen", "unseen_own"]


# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    data_dir: str = "data/processed"
    summary_file: str = "outputs/summary.json"
    out_dir: str = "outputs/part3"
    classes_override: Optional[List[str]] = None  # bawaan: baca dari data/processed/train
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 40
    patience: int = 8
    seed: int = 42
    # hiperparameter CNN dari nol
    base_filters: int = 32
    dropout: float = 0.4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    warmup_epochs: int = 2
    use_bn: bool = True
    use_aug: bool = True
    offline_aug: bool = False  # True: pakai train + train_aug dari Bagian I
    class_weight: bool = False
    # transfer learning
    backbone: str = "mobilenetv2"  # mobilenetv2 | efficientnetb0
    pretrained: bool = True
    head_epochs: int = 8
    ft_epochs: int = 12
    ft_fraction: float = 0.3  # porsi lapisan teratas backbone yang dilatih ulang
    ft_lr: float = 1e-4
    max_steps_per_epoch: Optional[int] = None  # hanya untuk uji cepat


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_classes(cfg: TrainConfig) -> Tuple[List[str], Dict[str, float], dict]:
    """Membaca kelas, bobot kelas, dan statistik normalisasi dari keluaran Bagian I.

    Kelas yang dipakai selalu sama dengan subfolder data/processed/train agar tidak
    pernah tidak cocok dengan data. Urutan mengikuti summary.json bila himpunannya sama.
    """
    train_dir = Path(cfg.data_dir) / "train"
    if not train_dir.exists():
        raise FileNotFoundError(
            f"{train_dir} tidak ditemukan. Jalankan prepare_dataset.py dahulu."
        )
    on_disk = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    classes, weights = list(cfg.classes_override or on_disk), {}
    summary_path = Path(cfg.summary_file)
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        s_classes = summary.get("classes", [])
        if not cfg.classes_override and set(s_classes) == set(on_disk):
            classes = s_classes
            weights = summary.get("class_weights", {})
        elif not cfg.classes_override:
            LOGGER.warning(
                "summary.json (%s) tidak cocok dengan folder train (%s). Memakai folder train; "
                "bobot kelas diabaikan. Jalankan ulang prepare_dataset.py bila perlu.",
                s_classes,
                on_disk,
            )
    if len(classes) < 2:
        raise ValueError(f"Hanya {len(classes)} kelas ditemukan di {train_dir}: {classes}")
    weights = {c: w for c, w in weights.items() if c in classes and w == w}  # buang NaN
    norm_path = Path(cfg.data_dir) / "normalization.json"
    if not norm_path.exists():
        raise FileNotFoundError(
            f"{norm_path} tidak ditemukan. Jalankan prepare_dataset.py dahulu."
        )
    norm = json.loads(norm_path.read_text())
    LOGGER.info("Kelas: %s", classes)
    return classes, weights, norm


def make_dataset(
    cfg: TrainConfig, split: str, classes: List[str], shuffle: bool
) -> Optional[tf.data.Dataset]:
    path = Path(cfg.data_dir) / split
    if not path.exists() or not any(path.rglob("*.jpg")):
        return None
    ds = keras.utils.image_dataset_from_directory(
        path,
        labels="inferred",
        label_mode="categorical",
        class_names=classes,
        image_size=(cfg.image_size, cfg.image_size),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        seed=cfg.seed,
    )
    paths = list(ds.file_paths)
    # simpan sebagai uint8 agar cache hemat memori; dikonversi di dalam model
    ds = ds.map(lambda x, y: (tf.cast(x, tf.uint8), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds.file_paths = paths
    return ds


def build_train_val(cfg: TrainConfig, classes: List[str]):
    """Dataset latih (diacak ulang tiap epoch) dan validasi (urutan tetap)."""
    train_ds = make_dataset(cfg, "train", classes, shuffle=False)
    if train_ds is None:
        raise FileNotFoundError("Folder data/processed/train kosong atau tidak ada.")
    n_train = len(train_ds.file_paths)
    train_ds = train_ds.unbatch()
    if cfg.offline_aug:
        aug_ds = make_dataset(cfg, "train_aug", classes, shuffle=False)
        if aug_ds is not None:
            n_train += len(aug_ds.file_paths)
            train_ds = train_ds.concatenate(aug_ds.unbatch())
    val_ds = make_dataset(cfg, "val", classes, shuffle=False)
    if val_ds is None:
        raise FileNotFoundError("Folder data/processed/val kosong atau tidak ada.")
    n_val = len(val_ds.file_paths)
    steps = cfg.max_steps_per_epoch or int(np.ceil(n_train / cfg.batch_size))
    # cache hanya bila muat di memori (uint8, 3 kanal)
    if n_train * cfg.image_size * cfg.image_size * 3 < 2e9:
        train_ds = train_ds.cache()
    train_ds = (
        train_ds.shuffle(min(n_train, 4096), seed=cfg.seed, reshuffle_each_iteration=True)
        .batch(cfg.batch_size)
        .repeat()
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, n_train, n_val, steps


# ---------------------------------------------------------------------------
# Arsitektur
# ---------------------------------------------------------------------------
def augmentation_block(name: str = "augment") -> keras.Sequential:
    """Augmentasi sepadan dengan Bagian I (aktif hanya saat pelatihan)."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(20 / 360.0, fill_mode="constant", fill_value=0.0),
            layers.RandomZoom((-0.2, 0.0), fill_mode="constant", fill_value=0.0),
            layers.RandomBrightness(0.3, value_range=(0, 255)),
            layers.RandomContrast(0.2, value_range=(0, 255)),
        ],
        name=name,
    )


def conv_block(x, filters: int, use_bn: bool, n_convs: int, name: str):
    for i in range(n_convs):
        x = layers.Conv2D(
            filters,
            3,
            padding="same",
            use_bias=not use_bn,
            kernel_initializer="he_normal",
            name=f"{name}_conv{i + 1}",
        )(x)
        if use_bn:
            x = layers.BatchNormalization(momentum=0.9, name=f"{name}_bn{i + 1}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i + 1}")(x)
    return layers.MaxPooling2D(2, name=f"{name}_pool")(x)


def build_baseline(cfg: TrainConfig, norm: dict, n_classes: int) -> keras.Model:
    """CNN sederhana: 3 blok Conv-Pool, Flatten, Dense. Tanpa regularisasi."""
    inputs = keras.Input((cfg.image_size, cfg.image_size, 3), name="image")
    x = layers.Rescaling(1.0 / 255, name="rescale")(inputs)
    x = layers.Normalization(
        mean=norm["mean"], variance=[s**2 for s in norm["std"]], name="standardize"
    )(x)
    for i, f in enumerate([cfg.base_filters, cfg.base_filters * 2, cfg.base_filters * 4]):
        x = layers.Conv2D(f, 3, padding="same", activation="relu", name=f"b{i + 1}_conv")(x)
        x = layers.MaxPooling2D(2, name=f"b{i + 1}_pool")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation="relu", name="fc")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="cnn_baseline")


def build_optimized(cfg: TrainConfig, norm: dict, n_classes: int) -> keras.Model:
    """CNN dari nol dengan BatchNorm, GAP, dropout, dan augmentasi."""
    f = cfg.base_filters
    inputs = keras.Input((cfg.image_size, cfg.image_size, 3), name="image")
    x = layers.Rescaling(1.0, name="to_float")(inputs)  # uint8 -> float32 (0..255)
    if cfg.use_aug:
        x = augmentation_block()(x)
    x = layers.Rescaling(1.0 / 255, name="rescale")(x)
    x = layers.Normalization(
        mean=norm["mean"], variance=[s**2 for s in norm["std"]], name="standardize"
    )(x)
    for i, (mult, n_convs) in enumerate([(1, 1), (2, 2), (4, 2), (8, 2)]):
        x = conv_block(x, f * mult, cfg.use_bn, n_convs, name=f"block{i + 1}")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(cfg.dropout, name="dropout")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="cnn_optimized")


def get_backbone(cfg: TrainConfig):
    size = (cfg.image_size, cfg.image_size, 3)
    weights = "imagenet" if cfg.pretrained else None
    if cfg.backbone == "mobilenetv2":
        base = keras.applications.MobileNetV2(
            input_shape=size, include_top=False, weights=weights
        )
        pre = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")
    elif cfg.backbone == "efficientnetb0":
        base = keras.applications.EfficientNetB0(
            input_shape=size, include_top=False, weights=weights
        )
        pre = layers.Identity(name="efficientnet_preprocess")  # sudah ada di dalam model
    else:
        raise ValueError("backbone harus mobilenetv2 atau efficientnetb0")
    base = keras.Model(base.input, base.output, name="backbone")
    return base, pre


def build_transfer(cfg: TrainConfig, norm: dict, n_classes: int) -> keras.Model:
    base, pre = get_backbone(cfg)
    base.trainable = False
    inputs = keras.Input((cfg.image_size, cfg.image_size, 3), name="image")
    x = layers.Rescaling(1.0, name="to_float")(inputs)
    if cfg.use_aug:
        x = augmentation_block()(x)
    x = pre(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(cfg.dropout, name="dropout")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name=f"transfer_{cfg.backbone}")


BUILDERS = {
    "baseline": build_baseline,
    "optimized": build_optimized,
    "transfer": build_transfer,
}


# ---------------------------------------------------------------------------
# Pelatihan
# ---------------------------------------------------------------------------
def make_schedule(steps_per_epoch: int, epochs: int, lr: float, warmup_epochs: int):
    """Laju belajar: pemanasan linear lalu peluruhan kosinus (Loshchilov dan Hutter, 2017)."""
    total = max(steps_per_epoch * epochs, 1)
    warm = min(steps_per_epoch * warmup_epochs, total - 1) if warmup_epochs > 0 else 0
    if warm > 0:
        return keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=lr * 0.1,
            decay_steps=total - warm,
            alpha=0.01,
            warmup_target=lr,
            warmup_steps=warm,
        )
    return keras.optimizers.schedules.CosineDecay(lr, total, alpha=0.01)


def make_optimizer(
    cfg: TrainConfig,
    steps_per_epoch: int,
    epochs: int,
    lr: float,
    warmup_epochs: int,
    adamw: bool = True,
):
    schedule = make_schedule(steps_per_epoch, epochs, lr, warmup_epochs)
    if adamw:
        return keras.optimizers.AdamW(learning_rate=schedule, weight_decay=cfg.weight_decay)
    return keras.optimizers.Adam(learning_rate=schedule)


def compile_model(model, cfg, steps, epochs, lr, warmup, adamw=True, smoothing=None):
    smoothing = cfg.label_smoothing if smoothing is None else smoothing
    model.compile(
        optimizer=make_optimizer(cfg, steps, epochs, lr, warmup, adamw),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=smoothing),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )


def class_weight_dict(classes: List[str], weights: Dict[str, float]):
    if not weights:
        return None
    return {i: float(weights[c]) for i, c in enumerate(classes) if c in weights}


def fit_stage(model, cfg, train_ds, val_ds, steps, epochs, cw, callbacks_extra=None):
    cbs = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg.patience, restore_best_weights=True
        )
    ]
    cbs += callbacks_extra or []
    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        steps_per_epoch=steps,
        callbacks=cbs,
        class_weight=cw,
        verbose=2,
    )


def merge_history(histories: List[keras.callbacks.History]) -> pd.DataFrame:
    frames = []
    for h in histories:
        frames.append(pd.DataFrame(h.history))
    out = pd.concat(frames, ignore_index=True)
    out.index.name = "epoch"
    return out


def train_experiment(name: str, cfg: TrainConfig, classes, weights, norm, data):
    keras.utils.set_random_seed(cfg.seed)
    train_ds, val_ds, n_train, n_val, steps = data
    cw = class_weight_dict(classes, weights) if cfg.class_weight else None
    t0 = time.time()
    kind = (
        "transfer"
        if name.startswith("transfer")
        else ("optimized" if name.startswith("opt") else name)
    )
    model = BUILDERS[kind](cfg, norm, len(classes))
    histories, ft_start = [], None

    if kind == "baseline":
        compile_model(model, cfg, steps, cfg.epochs, 1e-3, 0, adamw=False, smoothing=0.0)
        histories.append(fit_stage(model, cfg, train_ds, val_ds, steps, cfg.epochs, cw))
    elif kind == "optimized":
        compile_model(model, cfg, steps, cfg.epochs, cfg.learning_rate, cfg.warmup_epochs)
        histories.append(fit_stage(model, cfg, train_ds, val_ds, steps, cfg.epochs, cw))
    else:
        compile_model(model, cfg, steps, cfg.head_epochs, 1e-3, 1)
        histories.append(
            fit_stage(model, cfg, train_ds, val_ds, steps, cfg.head_epochs, cw)
        )
        ft_start = len(histories[0].epoch)
        base = model.get_layer("backbone")
        base.trainable = True
        n_layers = len(base.layers)
        cutoff = int(n_layers * (1 - cfg.ft_fraction))
        for i, layer in enumerate(base.layers):
            layer.trainable = i >= cutoff and not isinstance(
                layer, layers.BatchNormalization
            )
        compile_model(model, cfg, steps, cfg.ft_epochs, cfg.ft_lr, 0)
        histories.append(fit_stage(model, cfg, train_ds, val_ds, steps, cfg.ft_epochs, cw))

    hist = merge_history(histories)
    seconds = time.time() - t0
    return model, hist, ft_start, seconds


# ---------------------------------------------------------------------------
# Evaluasi
# ---------------------------------------------------------------------------
def predict_probs(model, ds):
    probs, y_true = [], []
    for xb, yb in ds:
        probs.append(model.predict(xb, verbose=0))
        y_true.append(np.argmax(yb.numpy(), axis=1))
    return np.concatenate(probs), np.concatenate(y_true)


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


def expected_calibration_error(probs, y, bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def metrics_from_probs(probs, y, classes) -> dict:
    pred = probs.argmax(axis=1)
    n = len(y)
    k = int((pred == y).sum())
    lo, hi = wilson_interval(k, n)
    eps = 1e-12
    return {
        "n": n,
        "accuracy": k / n,
        "acc_ci95_low": lo,
        "acc_ci95_high": hi,
        "macro_precision": float(
            precision_score(y, pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(recall_score(y, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "log_loss": float(-np.mean(np.log(probs[np.arange(n), y] + eps))),
        "ece": expected_calibration_error(probs, y),
        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(classes))).tolist(),
        "report": classification_report(
            y,
            pred,
            labels=range(len(classes)),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),
    }


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Uji McNemar eksak (binomial) untuk dua model pada data uji yang sama."""
    b = int(np.sum(correct_a & ~correct_b))  # A benar, B salah
    c = int(np.sum(~correct_a & correct_b))  # A salah, B benar
    if b + c == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    p = float(sps.binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"b": b, "c": c, "p_value": p}


def selective_table(
    probs, y, thresholds=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
) -> pd.DataFrame:
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    rows = []
    for t in thresholds:
        keep = conf >= t
        rows.append(
            {
                "threshold": t,
                "coverage": float(keep.mean()),
                "accuracy_on_accepted": (
                    float((pred[keep] == y[keep]).mean()) if keep.any() else float("nan")
                ),
                "rejected": int((~keep).sum()),
            }
        )
    return pd.DataFrame(rows)


def measure_latency(model, cfg, repeats: int = 20) -> float:
    x = np.random.randint(0, 255, (1, cfg.image_size, cfg.image_size, 3), dtype=np.uint8)
    model.predict(x, verbose=0)
    t0 = time.time()
    for _ in range(repeats):
        model.predict(x, verbose=0)
    return (time.time() - t0) / repeats * 1000.0


def count_params(model) -> Tuple[int, int]:
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    total = int(model.count_params())
    return total, trainable


# ---------------------------------------------------------------------------
# Grafik (hitam-putih agar sesuai laporan)
# ---------------------------------------------------------------------------
def plot_history(hist: pd.DataFrame, ft_start: Optional[int], path: Path, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric, label in zip(axes, ["loss", "accuracy"], ["Loss", "Akurasi"]):
        ax.plot(hist.index + 1, hist[metric], "k-", label="latih")
        ax.plot(hist.index + 1, hist[f"val_{metric}"], "k--", label="validasi")
        if ft_start:
            ax.axvline(
                ft_start + 0.5, color="0.5", linestyle=":", label="mulai fine-tuning"
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion(cm, classes, path: Path, title: str):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(cm, cmap="Greys")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                int(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_reliability(probs, y, path: Path, title: str, bins: int = 10):
    conf, correct = probs.max(axis=1), (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "k:", label="kalibrasi sempurna")
    ax.plot(xs, ys, "ko-", label="model")
    ax.set_xlabel("Keyakinan rata-rata")
    ax.set_ylabel("Akurasi")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
def make_cam_model(model: keras.Model) -> keras.Model:
    """Model yang mengeluarkan peta fitur konvolusi terakhir (masukan lapis GAP)
    dan probabilitas kelas. Berlaku untuk CNN dari nol maupun transfer learning."""
    feat = model.get_layer("gap").input
    return keras.Model(model.inputs, [feat, model.output])


def gradcam(cam_model: keras.Model, image: np.ndarray, class_index: Optional[int] = None):
    """image: uint8 H x W x 3. Mengembalikan (peta panas 0..1, kelas, probabilitas)."""
    x = tf.convert_to_tensor(image[None, ...], dtype=tf.uint8)
    with tf.GradientTape() as tape:
        feat, probs = cam_model(x, training=False)
        tape.watch(feat)
        if class_index is None:
            class_index = int(tf.argmax(probs[0]))
        score = probs[:, class_index]
    grads = tape.gradient(score, feat)
    weights = tf.reduce_mean(grads, axis=(1, 2))  # alpha_k
    cam = tf.nn.relu(tf.reduce_sum(weights[:, None, None, :] * feat, axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], image.shape[:2])[..., 0].numpy()
    return cam, class_index, probs.numpy()[0]


def overlay_cam(image: np.ndarray, cam: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Menempelkan peta Grad-CAM (abu-abu) pada citra uint8 H x W x 3."""
    heat = (np.clip(cam, 0, 1) * 255).astype(np.float32)[..., None]
    out = (1 - alpha) * image.astype(np.float32) + alpha * heat
    return np.clip(out, 0, 255).astype(np.uint8)


def predict_with_cam(cam_model: keras.Model, image: np.ndarray, classes: List[str]) -> dict:
    """Prediksi satu citra beserta Grad-CAM untuk kelas terprediksi (dipakai Streamlit)."""
    cam, idx, probs = gradcam(cam_model, image)
    return {
        "class": classes[idx],
        "index": idx,
        "confidence": float(probs[idx]),
        "probs": probs,
        "overlay": overlay_cam(image, cam),
    }


def save_gradcam_grid(model, cfg, classes, path: Path, per_class: int = 3):
    from PIL import Image

    cam_model = make_cam_model(model)
    test_dir = Path(cfg.data_dir) / "test"
    picks = []
    for c in classes:
        files = sorted((test_dir / c).glob("*.jpg"))[:per_class]
        picks += [(f, c) for f in files]
    if not picks:
        return
    fig, axes = plt.subplots(2, len(picks), figsize=(2.2 * len(picks), 4.6), squeeze=False)
    for j, (f, c) in enumerate(picks):
        img = np.asarray(
            Image.open(f).convert("RGB").resize((cfg.image_size, cfg.image_size)),
            dtype=np.uint8,
        )
        cam, idx, probs = gradcam(cam_model, img)
        axes[0, j].imshow(img)
        axes[0, j].set_title(f"asli: {c}", fontsize=8)
        axes[1, j].imshow(img)
        axes[1, j].imshow(cam, cmap="gray", alpha=0.55)
        axes[1, j].set_title(f"{classes[idx]} ({probs[idx]:.2f})", fontsize=8)
        for r in range(2):
            axes[r, j].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_misclassified(probs, y, paths, classes, out: Path, k: int = 8):
    from PIL import Image

    pred = probs.argmax(axis=1)
    wrong = np.where(pred != y)[0]
    if len(wrong) == 0:
        return
    order = wrong[np.argsort(-probs[wrong, pred[wrong]])][:k]
    fig, axes = plt.subplots(1, len(order), figsize=(2.2 * len(order), 2.8), squeeze=False)
    for ax, i in zip(axes[0], order):
        ax.imshow(Image.open(paths[i]).convert("RGB"))
        ax.set_title(
            f"benar: {classes[y[i]]}\nprediksi: {classes[pred[i]]} ({probs[i, pred[i]]:.2f})",
            fontsize=7,
        )
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Satu percobaan penuh: latih, evaluasi, simpan
# ---------------------------------------------------------------------------
def run_experiment(
    name: str, cfg: TrainConfig, classes, weights, norm, data, save_extras=True
):
    out = Path(cfg.out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    model, hist, ft_start, seconds = train_experiment(
        name, cfg, classes, weights, norm, data
    )
    hist.to_csv(out / "history.csv")
    model.save(out / "model.keras")
    total, trainable = count_params(model)
    result = {
        "name": name,
        "config": asdict(cfg),
        "epochs_run": int(len(hist)),
        "best_val_loss": float(hist["val_loss"].min()),
        "best_val_accuracy": float(hist["val_accuracy"].max()),
        "final_train_accuracy": float(hist["accuracy"].iloc[-1]),
        "train_seconds": round(seconds, 1),
        "params_total": total,
        "params_trainable": trainable,
        "model_size_mb": round((out / "model.keras").stat().st_size / 1e6, 2),
        "latency_ms_per_image": round(measure_latency(model, cfg), 1),
        "splits": {},
    }
    probs_store = {}
    for split in EVAL_SPLITS:
        ds = make_dataset(cfg, split, classes, shuffle=False)
        if ds is None:
            continue
        probs, y = predict_probs(model, ds)
        result["splits"][split] = metrics_from_probs(probs, y, classes)
        probs_store[split] = (probs, y)
        np.savez_compressed(out / f"probs_{split}.npz", probs=probs, y=y)
        LOGGER.info(
            "[%s] %s: acc=%.4f macroF1=%.4f (n=%d)",
            name,
            split,
            result["splits"][split]["accuracy"],
            result["splits"][split]["macro_f1"],
            len(y),
        )
    if save_extras and "test" in probs_store:
        probs, y = probs_store["test"]
        plot_history(hist, ft_start, out / "training_curves.png", name)
        plot_confusion(
            result["splits"]["test"]["confusion_matrix"],
            classes,
            out / "confusion_test.png",
            f"{name} (uji)",
        )
        plot_reliability(probs, y, out / "reliability_test.png", f"{name} (uji)")
        selective_table(probs, y).to_csv(out / "selective_test.csv", index=False)
        ds = make_dataset(cfg, "test", classes, shuffle=False)
        test_paths = list(ds.file_paths)
        if test_paths:
            save_misclassified(
                probs, y, test_paths, classes, out / "misclassified_test.png"
            )
        if name != "baseline":
            try:
                save_gradcam_grid(model, cfg, classes, out / "gradcam_test.png")
            except Exception as exc:  # Grad-CAM bersifat pelengkap
                LOGGER.warning("Grad-CAM dilewati: %s", exc)
    (out / "results.json").write_text(json.dumps(result, indent=2, default=str))
    return result


# ---------------------------------------------------------------------------
# Pencarian hiperparameter dan ablasi
# ---------------------------------------------------------------------------
def random_search(
    cfg: TrainConfig, n_trials: int, classes, weights, norm, data
) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for t in range(n_trials):
        trial = TrainConfig(**asdict(cfg))
        trial.learning_rate = float(10 ** rng.uniform(-3.5, -2.3))
        trial.weight_decay = float(10 ** rng.uniform(-5, -2))
        trial.dropout = float(rng.choice([0.2, 0.3, 0.4, 0.5]))
        trial.label_smoothing = float(rng.choice([0.0, 0.05, 0.1]))
        trial.base_filters = int(rng.choice([16, 32, 48]))
        trial.epochs = min(cfg.epochs, 15)
        trial.patience = 4
        LOGGER.info(
            "Percobaan %d/%d: %s",
            t + 1,
            n_trials,
            {
                k: getattr(trial, k)
                for k in [
                    "learning_rate",
                    "weight_decay",
                    "dropout",
                    "label_smoothing",
                    "base_filters",
                ]
            },
        )
        model, hist, _, secs = train_experiment(
            "optimized", trial, classes, weights, norm, data
        )
        rows.append(
            {
                "trial": t + 1,
                "learning_rate": trial.learning_rate,
                "weight_decay": trial.weight_decay,
                "dropout": trial.dropout,
                "label_smoothing": trial.label_smoothing,
                "base_filters": trial.base_filters,
                "val_accuracy": float(hist["val_accuracy"].max()),
                "val_loss": float(hist["val_loss"].min()),
                "seconds": round(secs, 1),
            }
        )
        keras.backend.clear_session()
    df = pd.DataFrame(rows).sort_values(
        ["val_accuracy", "val_loss"], ascending=[False, True]
    )
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "random_search.csv", index=False)
    best = df.iloc[0]
    (out / "best_hparams.json").write_text(best.to_json(indent=2))
    return df


ABLATIONS = {
    "full": {},
    "tanpa_augmentasi": {"use_aug": False},
    "augmentasi_offline": {"use_aug": False, "offline_aug": True},
    "tanpa_batchnorm": {"use_bn": False},
    "tanpa_dropout": {"dropout": 0.0},
    "tanpa_label_smoothing": {"label_smoothing": 0.0},
    "tanpa_weight_decay": {"weight_decay": 0.0},
}


def run_ablation(
    cfg: TrainConfig, classes, weights, norm, n_seeds: int = 1
) -> pd.DataFrame:
    """Melepas satu komponen optimasi pada satu waktu, diulang pada beberapa seed."""
    rows = []
    for seed in range(cfg.seed, cfg.seed + n_seeds):
        for name, change in ABLATIONS.items():
            c = TrainConfig(**asdict(cfg))
            c.seed = seed
            for k, v in change.items():
                setattr(c, k, v)
            data = build_train_val(c, classes)
            model, hist, _, secs = train_experiment(
                "optimized", c, classes, weights, norm, data
            )
            val_ds = make_dataset(c, "val", classes, shuffle=False)
            test_ds = make_dataset(c, "test", classes, shuffle=False)
            pv, yv = predict_probs(model, val_ds)
            pt, yt = predict_probs(model, test_ds)
            rows.append(
                {
                    "varian": name,
                    "seed": seed,
                    "train_acc": float(hist["accuracy"].iloc[-1]),
                    "val_acc": float((pv.argmax(1) == yv).mean()),
                    "test_acc": float((pt.argmax(1) == yt).mean()),
                    "test_macro_f1": float(f1_score(yt, pt.argmax(1), average="macro")),
                    "gap_train_val": float(
                        hist["accuracy"].iloc[-1] - (pv.argmax(1) == yv).mean()
                    ),
                    "epochs": int(len(hist)),
                    "seconds": round(secs, 1),
                }
            )
            keras.backend.clear_session()
    runs = pd.DataFrame(rows)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "ablation_runs.csv", index=False)
    num = [
        "train_acc",
        "val_acc",
        "test_acc",
        "test_macro_f1",
        "gap_train_val",
        "epochs",
        "seconds",
    ]
    agg = runs.groupby("varian", sort=False)[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(out / "ablation.csv", index=False)
    return agg


# ---------------------------------------------------------------------------
# Perbandingan antarmodel
# ---------------------------------------------------------------------------
def compare_models(cfg: TrainConfig, names: List[str], classes) -> None:
    out = Path(cfg.out_dir)
    rows, correct = [], {}
    for n in names:
        res_file = out / n / "results.json"
        if not res_file.exists():
            continue
        r = json.loads(res_file.read_text())
        for split, m in r["splits"].items():
            rows.append(
                {
                    "model": n,
                    "split": split,
                    "n": m["n"],
                    "accuracy": m["accuracy"],
                    "ci_low": m["acc_ci95_low"],
                    "ci_high": m["acc_ci95_high"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "macro_f1": m["macro_f1"],
                    "log_loss": m["log_loss"],
                    "ece": m["ece"],
                    "params_total": r["params_total"],
                    "model_size_mb": r["model_size_mb"],
                    "latency_ms": r["latency_ms_per_image"],
                    "train_seconds": r["train_seconds"],
                }
            )
        pf = out / n / "probs_test.npz"
        if pf.exists():
            z = np.load(pf)
            correct[n] = z["probs"].argmax(1) == z["y"]
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    pairs = []
    keys = list(correct)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            res = mcnemar_exact(correct[keys[i]], correct[keys[j]])
            pairs.append({"model_a": keys[i], "model_b": keys[j], **res})
    pd.DataFrame(pairs).to_csv(out / "mcnemar_test.csv", index=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    d = TrainConfig()
    p = argparse.ArgumentParser(
        description="Bagian III: CNN untuk klasifikasi makanan Indonesia"
    )
    p.add_argument("--data-dir", default=d.data_dir)
    p.add_argument("--summary-file", default=d.summary_file)
    p.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="urutan kelas (bawaan: dari folder train)",
    )
    p.add_argument("--out-dir", default=d.out_dir)
    p.add_argument("--image-size", type=int, default=d.image_size)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        choices=["baseline", "optimized", "transfer"],
        help="bawaan: ketiganya, kecuali bila hanya --search atau --ablation yang diminta",
    )
    p.add_argument(
        "--backbone", default=d.backbone, choices=["mobilenetv2", "efficientnetb0"]
    )
    p.add_argument(
        "--no-pretrained",
        action="store_true",
        help="uji cepat tanpa mengunduh bobot ImageNet",
    )
    p.add_argument("--head-epochs", type=int, default=d.head_epochs)
    p.add_argument("--ft-epochs", type=int, default=d.ft_epochs)
    p.add_argument("--ft-fraction", type=float, default=d.ft_fraction)
    p.add_argument("--ft-lr", type=float, default=d.ft_lr)
    p.add_argument("--base-filters", type=int, default=d.base_filters)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--learning-rate", type=float, default=d.learning_rate)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--label-smoothing", type=float, default=d.label_smoothing)
    p.add_argument(
        "--offline-aug", action="store_true", help="pakai train + train_aug dari Bagian I"
    )
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--class-weight", action="store_true")
    p.add_argument("--search", type=int, default=0, help="jumlah percobaan pencarian acak")
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--ablation-seeds", type=int, default=1, help="jumlah seed untuk ablasi")
    p.add_argument(
        "--max-steps", type=int, default=None, help="batasi langkah per epoch (uji cepat)"
    )
    p.add_argument(
        "--use-best-hparams",
        action="store_true",
        help="baca outputs/part3/best_hparams.json",
    )
    a = p.parse_args(argv)
    cfg = TrainConfig(
        data_dir=a.data_dir,
        summary_file=a.summary_file,
        out_dir=a.out_dir,
        image_size=a.image_size,
        batch_size=a.batch_size,
        epochs=a.epochs,
        patience=a.patience,
        seed=a.seed,
        base_filters=a.base_filters,
        dropout=a.dropout,
        learning_rate=a.learning_rate,
        weight_decay=a.weight_decay,
        label_smoothing=a.label_smoothing,
        use_aug=not a.no_aug,
        offline_aug=a.offline_aug,
        class_weight=a.class_weight,
        backbone=a.backbone,
        pretrained=not a.no_pretrained,
        head_epochs=a.head_epochs,
        ft_epochs=a.ft_epochs,
        ft_fraction=a.ft_fraction,
        ft_lr=a.ft_lr,
        max_steps_per_epoch=a.max_steps,
    )
    if a.use_best_hparams:
        bp = Path(cfg.out_dir) / "best_hparams.json"
        if bp.exists():
            best = json.loads(bp.read_text())
            for k in ["learning_rate", "weight_decay", "dropout", "label_smoothing"]:
                setattr(cfg, k, float(best[k]))
            cfg.base_filters = int(best["base_filters"])
    return cfg, a


def main(argv=None):
    cfg, args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    keras.utils.set_random_seed(cfg.seed)
    gpus = tf.config.list_physical_devices("GPU")
    LOGGER.info(
        "TensorFlow %s | Keras %s | GPU: %s",
        tf.__version__,
        keras.__version__,
        [g.name for g in gpus] or "tidak ada (CPU)",
    )
    classes, weights, norm = load_classes(cfg)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.out_dir) / "classes.json").write_text(json.dumps(classes))
    data = build_train_val(cfg, classes)
    LOGGER.info(
        "Citra latih: %d, validasi: %d, langkah/epoch: %d", data[2], data[3], data[4]
    )

    if args.search > 0:
        df = random_search(cfg, args.search, classes, weights, norm, data)
        LOGGER.info("Hasil pencarian:\n%s", df.to_string(index=False))
    if args.ablation:
        df = run_ablation(cfg, classes, weights, norm, args.ablation_seeds)
        LOGGER.info("Hasil ablasi:\n%s", df.to_string(index=False))
    experiments = args.experiments
    if experiments is None:
        experiments = (
            [] if (args.search or args.ablation) else ["baseline", "optimized", "transfer"]
        )
    names = []
    for exp in experiments:
        name = exp if exp != "transfer" else f"transfer_{cfg.backbone}"
        run_experiment(name, cfg, classes, weights, norm, data)
        names.append(name)
        keras.backend.clear_session()
    if names:
        compare_models(cfg, names, classes)
    LOGGER.info("Selesai. Keluaran pada %s", cfg.out_dir)


if __name__ == "__main__":
    main()

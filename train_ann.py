#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UTS Object Detection and Recognition - Bagian II
Artificial Neural Network (multilayer perceptron) untuk klasifikasi tiga kelas makanan.

Masukan : data/processed/arrays_64x64.npz dan folder data/processed/{unseen,unseen_own}
          (keduanya dihasilkan oleh prepare_dataset.py pada Bagian I)
Keluaran: outputs/ann/*  dan  models/ann_best.pt

Alur (--mode all):
    1. baseline : ANN sederhana tanpa penyetelan
    2. tune     : random search hiperparameter pada data validasi
    3. final    : model terbaik dilatih ulang dengan beberapa seed, dievaluasi pada data uji
    4. ablation : (opsional) pengaruh tiap komponen terhadap akurasi
    5. predict  : prediksi citra baru (unseen dan unseen_own)

Contoh:
    python train_ann.py --mode all --trials 30 --ablation
"""

import argparse
import copy
import json
import logging
import math
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)  # noqa: E402

LOGGER = logging.getLogger("train_ann")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}


# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
@dataclass
class ANNConfig:
    hidden: List[int] = field(default_factory=lambda: [512, 256])
    activation: str = "relu"
    batchnorm: bool = False
    dropout: float = 0.3
    init: str = "he"  # he | xavier
    optimizer: str = "adamw"  # adamw | adam | sgd
    lr: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.9  # hanya untuk SGD
    batch_size: int = 64
    epochs: int = 100
    patience: int = 15
    scheduler: str = "cosine"  # cosine | plateau | none
    label_smoothing: float = 0.0
    class_weights: bool = False
    use_aug: bool = True
    seed: int = 42


def baseline_config(epochs: int, patience: int) -> ANNConfig:
    """ANN paling sederhana sebagai pembanding: satu lapis tersembunyi, tanpa regularisasi."""
    return ANNConfig(
        hidden=[128],
        activation="relu",
        batchnorm=False,
        dropout=0.0,
        init="he",
        optimizer="adam",
        lr=1e-3,
        weight_decay=0.0,
        batch_size=64,
        epochs=epochs,
        patience=patience,
        scheduler="none",
        label_smoothing=0.0,
        class_weights=False,
        use_aug=False,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def preprocess(x_uint8: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """uint8 (N,H,W,3) -> skala [0,1] -> standardisasi per kanal -> vektor (N, H*W*3)."""
    x = x_uint8.astype(np.float32) / 255.0
    x = (x - mean.astype(np.float32)) / std.astype(np.float32)
    return x.reshape(len(x), -1)


def load_data(npz_path: Path, device: torch.device):
    raw = np.load(npz_path, allow_pickle=False)
    classes = [str(c) for c in raw["classes"]]
    mean, std = raw["mean"], raw["std"]
    data = {}
    for split in ["train", "train_aug", "val", "test", "unseen", "unseen_own"]:
        if f"X_{split}" in raw.files:
            x = torch.from_numpy(preprocess(raw[f"X_{split}"], mean, std)).to(device)
            y = torch.from_numpy(raw[f"y_{split}"]).long().to(device)
            data[split] = (x, y)
    ann_size = int(raw["X_train"].shape[1])
    return data, classes, mean, std, ann_size


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, hidden, n_classes, activation, batchnorm, dropout, init):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(ACTIVATIONS[activation]())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)
        self.activation, self.init_name = activation, init
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if self.init_name == "xavier":
                nn.init.xavier_uniform_(module.weight)
            else:
                leaky = self.activation == "leaky_relu"
                nn.init.kaiming_normal_(
                    module.weight,
                    a=0.01 if leaky else 0.0,
                    mode="fan_in",
                    nonlinearity="leaky_relu" if leaky else "relu",
                )
            nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)


def build_model(cfg: ANNConfig, in_dim: int, n_classes: int) -> MLP:
    return MLP(
        in_dim,
        cfg.hidden,
        n_classes,
        cfg.activation,
        cfg.batchnorm,
        cfg.dropout,
        cfg.init,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def describe_architecture(cfg: ANNConfig, in_dim: int, n_classes: int) -> str:
    sizes = [in_dim] + list(cfg.hidden) + [n_classes]
    lines = ["ARSITEKTUR ANN", "=" * 70]
    total = 0
    for i in range(len(sizes) - 1):
        params = sizes[i] * sizes[i + 1] + sizes[i + 1]
        total += params
        if i == 0:
            role = f"Masukan -> Hidden 1"
        elif i < len(sizes) - 2:
            role = f"Hidden {i} -> Hidden {i + 1}"
        else:
            role = f"Hidden {i} -> Keluaran"
        act = (
            cfg.activation if i < len(sizes) - 2 else "softmax (di dalam cross-entropy)"
        )
        lines.append(
            f"Lapis {i + 1}: {role:<24} {sizes[i]:>6} -> {sizes[i + 1]:<6} "
            f"params {params:>10,}  aktivasi: {act}"
        )
    lines += [
        "-" * 70,
        f"Jumlah hidden layer     : {len(cfg.hidden)}",
        f"Neuron masukan          : {in_dim}",
        f"Neuron per hidden layer : {list(cfg.hidden)}",
        f"Neuron keluaran         : {n_classes}",
        f"Fungsi aktivasi hidden  : {cfg.activation}",
        f"Batch normalization     : {cfg.batchnorm}",
        f"Dropout                 : {cfg.dropout}",
        f"Inisialisasi bobot      : {cfg.init} (bias = 0)",
        f"Optimizer               : {cfg.optimizer} (lr={cfg.lr}, weight_decay={cfg.weight_decay})",
        f"Scheduler               : {cfg.scheduler}",
        f"Loss                    : cross-entropy (label_smoothing={cfg.label_smoothing}, "
        f"class_weights={cfg.class_weights})",
        f"Batch size / epoch maks : {cfg.batch_size} / {cfg.epochs} (early stopping sabar {cfg.patience})",
        f"Data latih memakai aug. : {cfg.use_aug}",
        f"Total parameter (Linear): {total:,}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pelatihan dan evaluasi
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, x, y, batch=2048):
    model.eval()
    logits = torch.cat([model(x[i : i + batch]) for i in range(0, len(x), batch)])
    loss = F.cross_entropy(logits, y).item()
    probs = torch.softmax(logits, dim=1)
    pred = probs.argmax(dim=1)
    acc = (pred == y).float().mean().item()
    return loss, acc, pred.cpu().numpy(), probs.cpu().numpy()


def make_optimizer(model, cfg: ANNConfig):
    params = model.parameters()
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
            nesterov=True,
        )
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)


def train_model(cfg: ANNConfig, data: dict, device, n_classes: int, verbose=False):
    set_seed(cfg.seed)
    x_tr, y_tr = data["train"]
    if cfg.use_aug and "train_aug" in data:
        x_tr = torch.cat([x_tr, data["train_aug"][0]])
        y_tr = torch.cat([y_tr, data["train_aug"][1]])
    x_val, y_val = data["val"]
    n = len(x_tr)

    model = build_model(cfg, x_tr.shape[1], n_classes).to(device)
    weight = None
    if cfg.class_weights:
        counts = torch.bincount(y_tr, minlength=n_classes).float()
        weight = (n / (n_classes * counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    optimizer = make_optimizer(model, cfg)
    scheduler = None
    if cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs
        )
    elif cfg.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=5
        )

    best_loss, best_state, best_epoch, wait, history = math.inf, None, 0, 0, []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        run_loss, run_correct, seen = 0.0, 0, 0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            if len(idx) < 2:  # BatchNorm membutuhkan minimal 2 sampel
                continue
            xb, yb = x_tr[idx], y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * len(idx)
            run_correct += (out.argmax(1) == yb).sum().item()
            seen += len(idx)
        val_loss, val_acc, _, _ = evaluate(model, x_val, y_val)
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(val_loss) if cfg.scheduler == "plateau" else scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": run_loss / seen,
                "train_acc": run_correct / seen,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": lr_now,
            }
        )
        if verbose and (epoch == 1 or epoch % 10 == 0):
            LOGGER.info(
                "epoch %3d | train %.4f/%.3f | val %.4f/%.3f | lr %.2e",
                epoch,
                run_loss / seen,
                run_correct / seen,
                val_loss,
                val_acc,
                lr_now,
            )
        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.time() - start
    model.load_state_dict(best_state)
    val_loss, val_acc, _, _ = evaluate(model, x_val, y_val)
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "best_epoch": best_epoch,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "train_time": train_time,
        "epochs_run": len(history),
        "params": count_parameters(model),
    }


def wilson_interval(k: int, n: int, z: float = 1.96):
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def classification_metrics(y_true, y_pred, classes) -> dict:
    labels = list(range(len(classes)))
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    correct = int((np.asarray(y_true) == np.asarray(y_pred)).sum())
    lo, hi = wilson_interval(correct, len(y_true))
    return {
        "n": int(len(y_true)),
        "accuracy": correct / len(y_true),
        "accuracy_ci95": [lo, hi],
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            c: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def run_seeds(cfg: ANNConfig, data, device, classes, seeds: List[int], tag: str):
    runs = []
    for seed in seeds:
        c = copy.deepcopy(cfg)
        c.seed = seed
        res = train_model(c, data, device, len(classes))
        x_te, y_te = data["test"]
        _, _, pred, _ = evaluate(res["model"], x_te, y_te)
        res["test"] = classification_metrics(y_te.cpu().numpy(), pred, classes)
        res["cfg"] = c
        runs.append(res)
        LOGGER.info(
            "[%s] seed %d | val acc %.4f | test acc %.4f | epoch terbaik %d | %.1f dtk",
            tag,
            seed,
            res["val_acc"],
            res["test"]["accuracy"],
            res["best_epoch"],
            res["train_time"],
        )
    return runs


def summarize_runs(runs) -> dict:
    def ms(values):
        arr = np.asarray(values, dtype=float)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        }

    return {
        "seeds": [r["cfg"].seed for r in runs],
        "val_accuracy": ms([r["val_acc"] for r in runs]),
        "test_accuracy": ms([r["test"]["accuracy"] for r in runs]),
        "test_macro_f1": ms([r["test"]["macro_f1"] for r in runs]),
        "train_time_sec": ms([r["train_time"] for r in runs]),
        "best_epoch": ms([r["best_epoch"] for r in runs]),
        "params": runs[0]["params"],
        "per_seed": [
            {
                "seed": r["cfg"].seed,
                "val_acc": r["val_acc"],
                "val_loss": r["val_loss"],
                "test_acc": r["test"]["accuracy"],
                "test_macro_f1": r["test"]["macro_f1"],
                "train_time_sec": r["train_time"],
                "best_epoch": r["best_epoch"],
            }
            for r in runs
        ],
    }


# ---------------------------------------------------------------------------
# Penyetelan hiperparameter (random search)
# ---------------------------------------------------------------------------
def sample_config(rng: np.random.Generator, epochs: int, patience: int) -> ANNConfig:
    n_layers = int(rng.choice([1, 2, 3]))
    width = int(rng.choice([128, 256, 512, 1024]))
    hidden = [max(32, width // (2**i)) for i in range(n_layers)]
    optimizer = str(rng.choice(["adamw", "adam", "sgd"]))
    lr = (
        float(10 ** rng.uniform(-3.0, -1.0))
        if optimizer == "sgd"
        else float(10 ** rng.uniform(-4.0, -2.3))
    )
    weight_decay = 0.0 if rng.random() < 0.25 else float(10 ** rng.uniform(-5.0, -2.0))
    return ANNConfig(
        hidden=hidden,
        activation=str(rng.choice(["relu", "leaky_relu", "gelu"])),
        batchnorm=bool(rng.choice([False, True])),
        dropout=float(rng.choice([0.0, 0.1, 0.3, 0.5])),
        init=str(rng.choice(["he", "xavier"])),
        optimizer=optimizer,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=int(rng.choice([32, 64, 128])),
        epochs=epochs,
        patience=patience,
        scheduler=str(rng.choice(["cosine", "plateau", "none"])),
        label_smoothing=float(rng.choice([0.0, 0.05, 0.1])),
        class_weights=bool(rng.choice([False, True])),
        use_aug=bool(rng.choice([True, False])),
    )


def random_search(data, device, classes, trials, epochs, patience, seed, out_dir: Path):
    rng = np.random.default_rng(seed)
    rows, best_cfg, best_key = [], None, (-1.0, math.inf)
    for t in range(1, trials + 1):
        cfg = sample_config(rng, epochs, patience)
        cfg.seed = seed
        try:
            res = train_model(cfg, data, device, len(classes))
        except RuntimeError as exc:  # misalnya kehabisan memori GPU
            LOGGER.warning("Trial %d gagal: %s", t, exc)
            continue
        row = {
            "trial": t,
            **{
                k: (str(v) if isinstance(v, list) else v)
                for k, v in asdict(cfg).items()
            },
            "val_acc": res["val_acc"],
            "val_loss": res["val_loss"],
            "best_epoch": res["best_epoch"],
            "params": res["params"],
            "train_time_sec": res["train_time"],
        }
        rows.append(row)
        key = (res["val_acc"], -res["val_loss"])
        if key > (best_key[0], -best_key[1]):
            best_key, best_cfg = (res["val_acc"], res["val_loss"]), cfg
        LOGGER.info(
            "trial %2d/%d | val acc %.4f | val loss %.4f | %s %s lr=%.2e",
            t,
            trials,
            res["val_acc"],
            res["val_loss"],
            cfg.hidden,
            cfg.optimizer,
            cfg.lr,
        )
        pd.DataFrame(rows).sort_values(
            ["val_acc", "val_loss"], ascending=[False, True]
        ).to_csv(out_dir / "tuning_results.csv", index=False)
    return best_cfg


def ablation_variants(best: ANNConfig) -> Dict[str, ANNConfig]:
    def mod(**kw):
        c = copy.deepcopy(best)
        for k, v in kw.items():
            setattr(c, k, v)
        return c

    variants = {
        "konfigurasi terbaik": best,
        "tanpa augmentasi" if best.use_aug else "dengan augmentasi": mod(
            use_aug=not best.use_aug
        ),
        "tanpa dropout": mod(dropout=0.0),
        "batchnorm dibalik": mod(batchnorm=not best.batchnorm),
        "satu hidden layer": mod(hidden=[best.hidden[0]]),
        "inisialisasi xavier" if best.init == "he" else "inisialisasi he": mod(
            init="xavier" if best.init == "he" else "he"
        ),
        "tanpa weight decay": mod(weight_decay=0.0),
        "aktivasi sigmoid": mod(activation="sigmoid"),
    }
    return variants


# ---------------------------------------------------------------------------
# Visualisasi
# ---------------------------------------------------------------------------
def plot_curves(history: pd.DataFrame, path: Path, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["epoch"], history["train_loss"], "k-", label="latih")
    axes[0].plot(history["epoch"], history["val_loss"], "k--", label="validasi")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].legend()
    axes[0].set_title("Kurva loss")
    axes[1].plot(history["epoch"], history["train_acc"], "k-", label="latih")
    axes[1].plot(history["epoch"], history["val_acc"], "k--", label="validasi")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Akurasi")
    axes[1].legend()
    axes[1].set_title("Kurva akurasi")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(cm, classes, path: Path, title: str):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Greys")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=20)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Inferensi: bundle model dan prediksi citra baru
# ---------------------------------------------------------------------------
def save_bundle(path: Path, run: dict, classes, mean, std, ann_size, in_dim):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": run["model"].state_dict(),
            "config": asdict(run["cfg"]),
            "classes": classes,
            "mean": [float(m) for m in mean],
            "std": [float(s) for s in std],
            "ann_size": int(ann_size),
            "in_dim": int(in_dim),
        },
        path,
    )


def load_bundle(path, device="cpu"):
    bundle = torch.load(path, map_location=device, weights_only=True)
    cfg = ANNConfig(**bundle["config"])
    model = build_model(cfg, bundle["in_dim"], len(bundle["classes"]))
    model.load_state_dict(bundle["state_dict"])
    return model.to(device).eval(), bundle


def pil_to_vector(im: Image.Image, bundle: dict) -> np.ndarray:
    """Meniru Bagian I: koreksi EXIF -> RGB -> pad ke 224 -> LANCZOS ke ukuran ANN."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    im = ImageOps.pad(im, (224, 224), Image.BILINEAR, color=(0, 0, 0))
    size = bundle["ann_size"]
    arr = np.asarray(im.resize((size, size), Image.LANCZOS), dtype=np.uint8)[None]
    return preprocess(arr, np.array(bundle["mean"]), np.array(bundle["std"]))


@torch.no_grad()
def predict_pil(model, bundle: dict, im: Image.Image, device="cpu"):
    x = torch.from_numpy(pil_to_vector(im, bundle)).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    return bundle["classes"][int(probs.argmax())], probs


def predict_folder(
    model, bundle, folder: Path, device, split_name: str
) -> pd.DataFrame:
    rows = []
    if not folder.exists():
        return pd.DataFrame()
    for class_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            pred, probs = predict_pil(model, bundle, Image.open(path), device)
            row = {
                "split": split_name,
                "file": str(path),
                "true": class_dir.name,
                "pred": pred,
                "confidence": float(probs.max()),
                "correct": pred == class_dir.name,
            }
            row.update({f"p_{c}": float(p) for c, p in zip(bundle["classes"], probs)})
            rows.append(row)
    return pd.DataFrame(rows)


def plot_prediction_grid(df: pd.DataFrame, path: Path, n_per_class=4):
    classes = sorted(df["true"].unique())
    fig, axes = plt.subplots(
        len(classes), n_per_class, figsize=(2.6 * n_per_class, 2.9 * len(classes))
    )
    axes = np.atleast_2d(axes)
    for r, c in enumerate(classes):
        sub = df[df["true"] == c].head(n_per_class)
        for k in range(n_per_class):
            axes[r, k].axis("off")
            if k < len(sub):
                row = sub.iloc[k]
                axes[r, k].imshow(Image.open(row["file"]).convert("RGB"))
                mark = "benar" if row["correct"] else "SALAH"
                axes[r, k].set_title(
                    f"asli: {row['true']}\nprediksi: {row['pred']} "
                    f"({row['confidence']:.2f}) {mark}",
                    fontsize=8,
                )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Program utama
# ---------------------------------------------------------------------------
def run(args) -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    )
    LOGGER.info(
        "Perangkat: %s",
        torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    processed = Path(args.processed_dir)
    npz_path = processed / f"arrays_{args.ann_size}x{args.ann_size}.npz"
    data, classes, mean, std, ann_size = load_data(npz_path, device)
    in_dim = data["train"][0].shape[1]
    LOGGER.info(
        "Kelas: %s | masukan: %d neuron | ukuran: %s",
        classes,
        in_dim,
        {k: len(v[0]) for k, v in data.items()},
    )
    summary: Dict[str, dict] = {}

    # 1. baseline
    base_cfg = baseline_config(args.epochs, args.patience)
    (out_dir / "architecture_baseline.txt").write_text(
        describe_architecture(base_cfg, in_dim, len(classes))
    )
    base_runs = run_seeds(base_cfg, data, device, classes, args.seeds, "baseline")
    summary["baseline"] = {"config": asdict(base_cfg), **summarize_runs(base_runs)}

    # 2. penyetelan
    tuned_path = out_dir / "ann_config_best.json"
    if args.mode in ("all", "tune") or not tuned_path.exists():
        LOGGER.info("Random search: %d percobaan", args.trials)
        best = random_search(
            data,
            device,
            classes,
            args.trials,
            args.tune_epochs,
            args.patience,
            args.seeds[0],
            out_dir,
        )
        best.epochs = args.epochs
        tuned_path.write_text(json.dumps(asdict(best), indent=2))
    best_cfg = ANNConfig(**json.loads(tuned_path.read_text()))
    best_cfg.epochs = args.epochs
    if args.mode == "tune":
        return

    # 3. final
    (out_dir / "architecture_tuned.txt").write_text(
        describe_architecture(best_cfg, in_dim, len(classes))
    )
    tuned_runs = run_seeds(best_cfg, data, device, classes, args.seeds, "tuned")
    summary["tuned"] = {"config": asdict(best_cfg), **summarize_runs(tuned_runs)}
    best_run = max(tuned_runs, key=lambda r: (r["val_acc"], -r["val_loss"]))
    summary["selected_seed_by_validation"] = best_run["cfg"].seed
    summary["tuned_test_detail"] = best_run["test"]
    summary["baseline_test_detail"] = max(
        base_runs, key=lambda r: (r["val_acc"], -r["val_loss"])
    )["test"]
    best_run["history"].to_csv(out_dir / "history_tuned.csv", index=False)
    max(base_runs, key=lambda r: r["val_acc"])["history"].to_csv(
        out_dir / "history_baseline.csv", index=False
    )
    plot_curves(
        best_run["history"], out_dir / "curves_tuned.png", "ANN hasil penyetelan"
    )
    plot_curves(
        max(base_runs, key=lambda r: r["val_acc"])["history"],
        out_dir / "curves_baseline.png",
        "ANN baseline",
    )
    plot_confusion(
        best_run["test"]["confusion_matrix"],
        classes,
        out_dir / "confusion_matrix_tuned.png",
        "Matriks konfusi (uji), ANN tuned",
    )
    plot_confusion(
        summary["baseline_test_detail"]["confusion_matrix"],
        classes,
        out_dir / "confusion_matrix_baseline.png",
        "Matriks konfusi (uji), ANN baseline",
    )
    pd.DataFrame(best_run["test"]["per_class"]).T.to_csv(
        out_dir / "per_class_metrics_tuned.csv"
    )
    save_bundle(
        Path(args.model_dir) / "ann_best.pt",
        best_run,
        classes,
        mean,
        std,
        ann_size,
        in_dim,
    )

    # 4. ablasi
    if args.ablation:
        rows = []
        for name, cfg in ablation_variants(best_cfg).items():
            runs = run_seeds(
                cfg, data, device, classes, args.seeds[:3], f"ablasi:{name}"
            )
            s = summarize_runs(runs)
            rows.append(
                {
                    "varian": name,
                    "params": s["params"],
                    "val_acc_mean": s["val_accuracy"]["mean"],
                    "val_acc_std": s["val_accuracy"]["std"],
                    "test_acc_mean": s["test_accuracy"]["mean"],
                    "test_acc_std": s["test_accuracy"]["std"],
                    "train_time_sec": s["train_time_sec"]["mean"],
                }
            )
        pd.DataFrame(rows).to_csv(out_dir / "ablation.csv", index=False)

    # 5. prediksi citra baru
    model, bundle = load_bundle(Path(args.model_dir) / "ann_best.pt", device)
    frames = [
        predict_folder(model, bundle, processed / "unseen", device, "unseen"),
        predict_folder(model, bundle, processed / "unseen_own", device, "unseen_own"),
    ]
    preds = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if not preds.empty:
        preds.to_csv(out_dir / "predictions_new_images.csv", index=False)
        for name, sub in preds.groupby("split"):
            labels = {c: i for i, c in enumerate(classes)}
            m = classification_metrics(
                sub["true"].map(labels).to_numpy(),
                sub["pred"].map(labels).to_numpy(),
                classes,
            )
            summary[f"new_images_{name}"] = m
            plot_prediction_grid(sub, out_dir / f"prediction_grid_{name}.png")
            plot_confusion(
                m["confusion_matrix"],
                classes,
                out_dir / f"confusion_matrix_{name}.png",
                f"Matriks konfusi: {name}",
            )
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    LOGGER.info("Selesai. Ringkasan: %s", out_dir / "metrics.json")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="ANN untuk klasifikasi citra makanan (Bagian II)"
    )
    p.add_argument("--mode", choices=["all", "tune", "final"], default="all")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--ann-size", type=int, default=64)
    p.add_argument("--out-dir", default="outputs/ann")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--tune-epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu"], default="auto")
    return p.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    run(parse_args())

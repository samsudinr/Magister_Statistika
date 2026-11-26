#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UTS Object Detection and Recognition - Bagian I
Pengumpulan dan Persiapan Data untuk klasifikasi citra makanan tradisional Indonesia.

Tahapan:
    1. Ekstraksi arsip ZIP (jika ada) dan penemuan citra per kelas
    2. Audit citra (file rusak, ukuran minimum, hash MD5, dHash, kecerahan, kontras)
    3. Pembersihan (duplikat persis, duplikat hampir sama, konflik label)
    4. Pembagian data stratified: unseen / train / val / test
    5. Resize ke ukuran seragam dan penyimpanan ke folder per split
    6. Augmentasi offline (hanya untuk data latih)
    7. Statistik normalisasi (mean dan std per kanal dari data latih)
    8. Ekspor array NumPy untuk ANN, manifest CSV, grafik, dan ringkasan JSON

Contoh pemakaian:
    python prepare_dataset.py --raw-dir data/raw --out-dir data/processed
"""

import argparse
import hashlib
import json
import logging
import platform
import re
import shutil
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageEnhance, ImageFilter, ImageOps  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

Image.MAX_IMAGE_PIXELS = 100_000_000  # perlindungan terhadap decompression bomb

LOGGER = logging.getLogger("prepare_dataset")

DATA_SPLITS = ["train", "val", "test", "unseen"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Alias nama folder pada dataset sumber (Mendeley Data: Indonesian Food Image).
# Pencocokan dilakukan pada nama folder yang sudah dinormalisasi (huruf kecil, tanpa simbol).
CLASS_ALIASES: Dict[str, List[str]] = {
    "rendang": ["rendang"],
    "gado_gado": ["gadogado", "gado"],
    "bakso": ["bakso"],
    "gudeg": ["gudeg"],
    "nasi_goreng": ["nasigoreng"],
    "pempek": ["pempek"],
    "rawon": ["rawon"],
    "sate": ["sate", "satay"],
    "soto": ["soto"],
    "bebek_betutu": ["bebekbetutu", "betutu"],
}


@dataclass
class Config:
    raw_dir: str = "data/raw"
    out_dir: str = "data/processed"
    report_dir: str = "outputs"
    own_dir: str = "data/own"  # foto buatan sendiri (opsional), subfolder = nama kelas
    classes: List[str] = field(
        default_factory=lambda: ["rendang", "gado_gado", "bakso"]
    )
    image_size: int = 224  # ukuran untuk CNN
    ann_size: int = 64  # ukuran untuk ANN (citra diratakan menjadi vektor)
    resize_mode: str = "pad"  # pad | crop | stretch
    min_side: int = 64  # sisi terpendek minimum (piksel)
    dhash_threshold: int = 4  # jarak Hamming maksimum untuk dianggap near-duplicate
    max_per_class: Optional[int] = None
    unseen_per_class: int = 30  # citra "baru" yang tidak ikut train/val/test
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    augment_factor: int = 2  # jumlah salinan augmentasi per citra latih (0 = nonaktif)
    jpeg_quality: int = 95
    seed: int = 42
    export_ann: bool = True


# ---------------------------------------------------------------------------
# Utilitas dasar
# ---------------------------------------------------------------------------
def normalize_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def safe_extract_zip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"Entri ZIP tidak aman: {member.filename}")
        zf.extractall(dest)


def extract_archives(raw_dir: Path) -> None:
    for zip_path in sorted(raw_dir.glob("*.zip")):
        dest = raw_dir / "_extracted" / zip_path.stem
        if dest.exists():
            LOGGER.info("Arsip %s sudah diekstrak, dilewati.", zip_path.name)
            continue
        LOGGER.info("Mengekstrak %s ...", zip_path.name)
        safe_extract_zip(zip_path, dest)


def file_md5(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Langkah 1: penemuan citra
# ---------------------------------------------------------------------------
def discover_images(raw_dir: Path, classes: List[str]) -> pd.DataFrame:
    """Mencari seluruh citra dan menetapkan label berdasarkan nama folder induk."""
    alias_map = {
        c: [normalize_name(a) for a in CLASS_ALIASES.get(c, [c])] for c in classes
    }
    rows = []
    ambiguous = 0
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parents = [normalize_name(p) for p in path.relative_to(raw_dir).parts[:-1]]
        matched = {
            c
            for c, aliases in alias_map.items()
            if any(a and a in parent for a in aliases for parent in parents)
        }
        if len(matched) == 1:
            rows.append({"path": str(path), "label": matched.pop()})
        elif len(matched) > 1:
            ambiguous += 1
    if ambiguous:
        LOGGER.warning(
            "%d berkas dilewati karena cocok dengan lebih dari satu kelas.", ambiguous
        )
    df = pd.DataFrame(rows, columns=["path", "label"])
    if df.empty:
        raise FileNotFoundError(
            f"Tidak ada citra untuk kelas {classes} di {raw_dir}. "
            "Periksa nama folder atau perbarui CLASS_ALIASES."
        )
    return df


# ---------------------------------------------------------------------------
# Langkah 2: audit citra
# ---------------------------------------------------------------------------
def dhash64(gray9x8: np.ndarray) -> int:
    """Difference hash 64 bit: bit = 1 jika piksel kanan lebih terang dari piksel kiri."""
    bits = (gray9x8[:, 1:] > gray9x8[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def inspect_image(path: str) -> dict:
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            width, height = im.size
            small = np.asarray(
                im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16
            )
            gray = (
                np.asarray(
                    im.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32
                )
                / 255.0
            )
        return {
            "ok": True,
            "width": width,
            "height": height,
            "brightness": float(gray.mean()),
            "contrast": float(gray.std()),
            "dhash": dhash64(small),
            "md5": file_md5(Path(path)),
            "error": "",
        }
    except Exception as exc:  # citra rusak atau format tidak didukung
        return {
            "ok": False,
            "width": 0,
            "height": 0,
            "brightness": np.nan,
            "contrast": np.nan,
            "dhash": 0,
            "md5": "",
            "error": str(exc)[:120],
        }


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_to_all(target: np.uint64, others: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(others, target)
    return _POPCOUNT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def audit_and_clean(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    LOGGER.info("Audit %d citra ...", len(df))
    info = pd.DataFrame([inspect_image(p) for p in df["path"]])
    df = pd.concat([df.reset_index(drop=True), info], axis=1)
    df["status"] = "kept"

    df.loc[~df["ok"], "status"] = "corrupt"
    small = df["ok"] & (np.minimum(df["width"], df["height"]) < cfg.min_side)
    df.loc[small, "status"] = "too_small"

    valid = df["status"] == "kept"
    dup_md5 = valid & df.duplicated(subset="md5", keep="first")
    df.loc[dup_md5, "status"] = "duplicate_exact"

    idx = df.index[df["status"] == "kept"].to_numpy()
    hashes = df.loc[idx, "dhash"].astype(np.uint64).to_numpy()
    labels = df.loc[idx, "label"].to_numpy()
    removed = np.zeros(len(idx), dtype=bool)
    conflict = np.zeros(len(idx), dtype=bool)
    for i in range(len(idx)):
        if removed[i]:
            continue
        if i + 1 >= len(idx):
            break
        dist = hamming_to_all(hashes[i], hashes[i + 1 :])
        for j in np.nonzero(dist <= cfg.dhash_threshold)[0] + i + 1:
            if removed[j]:
                continue
            if labels[j] == labels[i]:
                removed[j] = True
            else:
                conflict[i] = conflict[j] = True
    df.loc[idx[removed], "status"] = "duplicate_near"
    df.loc[idx[conflict], "status"] = "label_conflict"

    summary = df["status"].value_counts().to_dict()
    LOGGER.info("Hasil audit: %s", summary)
    return df


# ---------------------------------------------------------------------------
# Langkah 3: pembagian data
# ---------------------------------------------------------------------------
def assign_splits(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    kept = df[df["status"] == "kept"].copy()
    rng = np.random.default_rng(cfg.seed)

    if cfg.max_per_class:
        parts = [
            g.sample(n=min(len(g), cfg.max_per_class), random_state=cfg.seed)
            for _, g in kept.groupby("label")
        ]
        capped = pd.concat(parts)
        df.loc[kept.index.difference(capped.index), "status"] = "excluded_by_cap"
        kept = capped

    counts = kept["label"].value_counts()
    need = cfg.unseen_per_class + 10
    if (counts < need).any():
        raise ValueError(
            f"Jumlah citra bersih per kelas terlalu sedikit: {counts.to_dict()} "
            f"(dibutuhkan minimal {need} per kelas)."
        )

    df["split"] = ""
    unseen_idx = []
    for _, group in kept.groupby("label"):
        unseen_idx.extend(
            rng.choice(group.index.to_numpy(), cfg.unseen_per_class, replace=False)
        )
    df.loc[unseen_idx, "split"] = "unseen"

    rest = kept.drop(index=unseen_idx)
    holdout = cfg.val_ratio + cfg.test_ratio
    train_idx, temp_idx = train_test_split(
        rest.index, test_size=holdout, stratify=rest["label"], random_state=cfg.seed
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=cfg.test_ratio / holdout,
        stratify=rest.loc[temp_idx, "label"],
        random_state=cfg.seed,
    )
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    return df


# ---------------------------------------------------------------------------
# Langkah 4-5: resize dan augmentasi
# ---------------------------------------------------------------------------
def load_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def resize_image(im: Image.Image, size: int, mode: str) -> Image.Image:
    if mode == "stretch":
        return im.resize((size, size), Image.BILINEAR)
    if mode == "crop":
        return ImageOps.fit(im, (size, size), Image.BILINEAR, centering=(0.5, 0.5))
    return ImageOps.pad(
        im, (size, size), Image.BILINEAR, color=(0, 0, 0), centering=(0.5, 0.5)
    )


def augment_image(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Augmentasi fotometrik dan geometrik ringan yang tidak mengubah identitas objek."""
    out = im
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)
    out = out.rotate(
        float(rng.uniform(-20, 20)), resample=Image.BILINEAR, fillcolor=(0, 0, 0)
    )
    w, h = out.size
    scale = float(rng.uniform(0.80, 1.00))
    cw, ch = int(w * scale), int(h * scale)
    x0 = int(rng.integers(0, w - cw + 1))
    y0 = int(rng.integers(0, h - ch + 1))
    out = out.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BILINEAR)
    out = ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.70, 1.30)))
    out = ImageEnhance.Contrast(out).enhance(float(rng.uniform(0.80, 1.20)))
    out = ImageEnhance.Color(out).enhance(float(rng.uniform(0.80, 1.20)))
    if rng.random() < 0.20:
        out = out.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.2))))
    if rng.random() < 0.30:
        arr = np.asarray(out, dtype=np.float32)
        arr = arr + rng.normal(0.0, float(rng.uniform(2, 8)), arr.shape)
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return out


def export_images(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out_root = Path(cfg.out_dir)
    if out_root.exists():
        shutil.rmtree(out_root)
    rng = np.random.default_rng(cfg.seed)
    df["processed_path"] = ""
    aug_rows = []
    work = df[df["split"] != ""]
    LOGGER.info("Memproses dan menyimpan %d citra ...", len(work))
    counters: Dict[str, int] = {}
    for idx, row in work.iterrows():
        key = f"{row['split']}/{row['label']}"
        counters[key] = counters.get(key, 0) + 1
        name = f"{row['label']}_{row['split']}_{counters[key]:05d}"
        target_dir = out_root / row["split"] / row["label"]
        target_dir.mkdir(parents=True, exist_ok=True)
        resized = resize_image(load_rgb(row["path"]), cfg.image_size, cfg.resize_mode)
        target = target_dir / f"{name}.jpg"
        resized.save(target, quality=cfg.jpeg_quality)
        df.at[idx, "processed_path"] = str(target)

        if row["split"] == "train" and cfg.augment_factor > 0:
            aug_dir = out_root / "train_aug" / row["label"]
            aug_dir.mkdir(parents=True, exist_ok=True)
            for k in range(cfg.augment_factor):
                aug_path = aug_dir / f"{name}_aug{k + 1}.jpg"
                augment_image(resized, rng).save(aug_path, quality=cfg.jpeg_quality)
                aug_rows.append(
                    {
                        "path": row["path"],
                        "label": row["label"],
                        "status": "augmented",
                        "split": "train_aug",
                        "processed_path": str(aug_path),
                    }
                )
    if aug_rows:
        df = pd.concat([df, pd.DataFrame(aug_rows)], ignore_index=True)
    return df


# ---------------------------------------------------------------------------
# Langkah 6: statistik normalisasi dan ekspor array
# ---------------------------------------------------------------------------
def channel_statistics(paths: List[str]) -> Dict[str, List[float]]:
    total = np.zeros(3, dtype=np.float64)
    total_sq = np.zeros(3, dtype=np.float64)
    count = 0
    for p in paths:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
        total += arr.sum(axis=(0, 1))
        total_sq += (arr**2).sum(axis=(0, 1))
        count += arr.shape[0] * arr.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 0.0))
    return {"mean": mean.round(6).tolist(), "std": std.round(6).tolist()}


def export_ann_arrays(
    df: pd.DataFrame, cfg: Config, classes: List[str], stats: dict
) -> Path:
    label_to_id = {c: i for i, c in enumerate(classes)}
    arrays = {}
    for split in ["train", "train_aug", "val", "test", "unseen", "unseen_own"]:
        subset = df[(df["split"] == split) & (df["processed_path"] != "")]
        if subset.empty:
            continue
        images = [
            np.asarray(
                Image.open(p)
                .convert("RGB")
                .resize((cfg.ann_size, cfg.ann_size), Image.LANCZOS),
                dtype=np.uint8,
            )
            for p in subset["processed_path"]
        ]
        arrays[f"X_{split}"] = np.stack(images)
        arrays[f"y_{split}"] = subset["label"].map(label_to_id).to_numpy(dtype=np.int64)
    target = Path(cfg.out_dir) / f"arrays_{cfg.ann_size}x{cfg.ann_size}.npz"
    np.savez_compressed(
        target,
        classes=np.array(classes),
        mean=np.array(stats["mean"]),
        std=np.array(stats["std"]),
        **arrays,
    )
    return target


# ---------------------------------------------------------------------------
# Visualisasi
# ---------------------------------------------------------------------------
def make_figures(df: pd.DataFrame, cfg: Config, classes: List[str]) -> None:
    fig_dir = Path(cfg.report_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    # 1. Distribusi kelas per split
    splits = [s for s in DATA_SPLITS if (df["split"] == s).any()]
    table = pd.crosstab(df[df["split"].isin(splits)]["label"], df["split"]).reindex(
        index=classes, columns=splits, fill_value=0
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(splits)
    shades = ["0.15", "0.4", "0.65", "0.85"]
    for i, split in enumerate(splits):
        ax.bar(
            np.arange(len(classes)) + i * width,
            table[split],
            width,
            label=split,
            color=shades[i],
            edgecolor="black",
        )
    ax.set_xticks(np.arange(len(classes)) + width * (len(splits) - 1) / 2)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Jumlah citra")
    ax.set_title("Distribusi kelas pada setiap subset data")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "class_distribution.png", dpi=200)
    plt.close(fig)

    # 2. Histogram kecerahan
    valid = df[
        df["status"].isin(["kept", "excluded_by_cap"]) & df["brightness"].notna()
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, c in enumerate(classes):
        ax.hist(
            valid[valid["label"] == c]["brightness"],
            bins=25,
            histtype="step",
            linewidth=1.6,
            linestyle=["-", "--", ":", "-."][i % 4],
            color="black",
            label=c,
        )
    ax.set_xlabel("Rata-rata luminans (0 sampai 1)")
    ax.set_ylabel("Jumlah citra")
    ax.set_title("Variasi pencahayaan per kelas")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "brightness_histogram.png", dpi=200)
    plt.close(fig)

    # 3. Ukuran citra asli
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for i, c in enumerate(classes):
        sub = valid[valid["label"] == c]
        ax.scatter(
            sub["width"],
            sub["height"],
            s=8,
            marker=["o", "x", "^", "s"][i % 4],
            color="black",
            alpha=0.5,
            label=c,
        )
    ax.set_xlabel("Lebar (piksel)")
    ax.set_ylabel("Tinggi (piksel)")
    ax.set_title("Sebaran resolusi citra asli")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "image_size_scatter.png", dpi=200)
    plt.close(fig)

    # 4. Contoh citra
    train = df[df["split"] == "train"]
    n = 5
    fig, axes = plt.subplots(len(classes), n, figsize=(2.2 * n, 2.4 * len(classes)))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(classes):
        paths = train[train["label"] == c]["processed_path"].head(n).tolist()
        for k in range(n):
            axes[r, k].axis("off")
            if k < len(paths):
                axes[r, k].imshow(Image.open(paths[k]))
            if k == 0:
                axes[r, k].set_title(c, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "sample_grid.png", dpi=200)
    plt.close(fig)

    # 5. Pratinjau augmentasi
    if len(train):
        rng = np.random.default_rng(cfg.seed)
        original = Image.open(train.iloc[0]["processed_path"]).convert("RGB")
        fig, axes = plt.subplots(2, 4, figsize=(9, 4.8))
        axes = axes.flatten()
        axes[0].imshow(original)
        axes[0].set_title("Asli", fontsize=10)
        for k in range(1, 8):
            axes[k].imshow(augment_image(original, rng))
            axes[k].set_title(f"Augmentasi {k}", fontsize=10)
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(fig_dir / "augmentation_preview.png", dpi=200)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Pipeline utama
# ---------------------------------------------------------------------------
def run_pipeline(cfg: Config) -> dict:
    start = time.time()
    raw_dir = Path(cfg.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg.report_dir).mkdir(parents=True, exist_ok=True)
    classes = list(cfg.classes)
    if len(classes) != 3:
        raise ValueError("Soal meminta tepat tiga kategori objek.")

    extract_archives(raw_dir)
    df = discover_images(raw_dir, classes)
    LOGGER.info("Citra ditemukan per kelas: %s", df["label"].value_counts().to_dict())
    df = audit_and_clean(df, cfg)
    df = assign_splits(df, cfg)

    own_path = Path(cfg.own_dir)
    if own_path.exists():
        try:
            own_df = audit_and_clean(discover_images(own_path, classes), cfg)
            own_df = own_df[own_df["status"] == "kept"].copy()
            own_df["split"] = "unseen_own"
            df = pd.concat([df, own_df], ignore_index=True)
            LOGGER.info(
                "Foto mandiri dipakai sebagai unseen_own: %d citra", len(own_df)
            )
        except FileNotFoundError:
            LOGGER.info(
                "Folder %s ada tetapi tidak berisi citra kelas yang cocok.", own_path
            )

    df = export_images(df, cfg)

    train_paths = df[df["split"] == "train"]["processed_path"].tolist()
    stats = channel_statistics(train_paths)
    (Path(cfg.out_dir) / "normalization.json").write_text(json.dumps(stats, indent=2))

    npz_path = export_ann_arrays(df, cfg, classes, stats) if cfg.export_ann else None
    make_figures(df, cfg, classes)

    clean = df[df["split"].isin(DATA_SPLITS)]
    counts = (
        clean.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=classes)
    )
    class_totals = clean["label"].value_counts().reindex(classes)
    n_total, k = int(class_totals.sum()), len(classes)
    proportions = class_totals / n_total
    entropy = float(-(proportions * np.log2(proportions)).sum() / np.log2(k))
    class_weights = {c: float(n_total / (k * class_totals[c])) for c in classes}

    manifest_path = Path(cfg.report_dir) / "dataset_manifest.csv"
    df.drop(columns=["dhash"]).to_csv(manifest_path, index=False)

    summary = {
        "classes": classes,
        "audit_status": df[df["split"] != "train_aug"]["status"]
        .value_counts()
        .to_dict(),
        "images_per_split_per_class": counts.to_dict(),
        "images_per_class_clean": class_totals.to_dict(),
        "imbalance_ratio": float(class_totals.max() / class_totals.min()),
        "normalized_entropy": entropy,
        "class_weights": class_weights,
        "normalization": stats,
        "augmented_images": int((df["split"] == "train_aug").sum()),
        "ann_array_file": str(npz_path) if npz_path else None,
        "config": asdict(cfg),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pillow": Image.__version__,
        },
        "elapsed_seconds": round(time.time() - start, 2),
    }
    (Path(cfg.report_dir) / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    LOGGER.info(
        "Selesai dalam %.1f detik. Ringkasan: %s/summary.json",
        summary["elapsed_seconds"],
        cfg.report_dir,
    )
    return summary


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(
        description="Persiapan data klasifikasi citra makanan Indonesia"
    )
    d = Config()
    p.add_argument("--raw-dir", default=d.raw_dir)
    p.add_argument("--out-dir", default=d.out_dir)
    p.add_argument("--report-dir", default=d.report_dir)
    p.add_argument("--own-dir", default=d.own_dir)
    p.add_argument("--classes", nargs=3, default=d.classes, metavar=("C1", "C2", "C3"))
    p.add_argument("--image-size", type=int, default=d.image_size)
    p.add_argument("--ann-size", type=int, default=d.ann_size)
    p.add_argument(
        "--resize-mode", choices=["pad", "crop", "stretch"], default=d.resize_mode
    )
    p.add_argument("--min-side", type=int, default=d.min_side)
    p.add_argument("--dhash-threshold", type=int, default=d.dhash_threshold)
    p.add_argument("--max-per-class", type=int, default=None)
    p.add_argument("--unseen-per-class", type=int, default=d.unseen_per_class)
    p.add_argument("--val-ratio", type=float, default=d.val_ratio)
    p.add_argument("--test-ratio", type=float, default=d.test_ratio)
    p.add_argument("--augment-factor", type=int, default=d.augment_factor)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--no-ann-export", action="store_true")
    a = p.parse_args(argv)
    return Config(
        raw_dir=a.raw_dir,
        out_dir=a.out_dir,
        report_dir=a.report_dir,
        own_dir=a.own_dir,
        classes=a.classes,
        image_size=a.image_size,
        ann_size=a.ann_size,
        resize_mode=a.resize_mode,
        min_side=a.min_side,
        dhash_threshold=a.dhash_threshold,
        max_per_class=a.max_per_class,
        unseen_per_class=a.unseen_per_class,
        val_ratio=a.val_ratio,
        test_ratio=a.test_ratio,
        augment_factor=a.augment_factor,
        seed=a.seed,
        export_ann=not a.no_ann_export,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    run_pipeline(parse_args())

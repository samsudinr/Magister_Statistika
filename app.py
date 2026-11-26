# -*- coding: utf-8 -*-
"""Aplikasi Streamlit untuk Bagian I: eksplorasi, pipeline, dan pratinjau preprocessing."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import prepare_dataset as pd_mod

st.set_page_config(page_title="ODR UTS - Bagian I", layout="wide")
st.title("Pengumpulan dan Persiapan Data Citra Makanan Indonesia")
st.caption("Object Detection and Recognition - Bagian I")

AVAILABLE = list(pd_mod.CLASS_ALIASES.keys())

with st.sidebar:
    st.header("Konfigurasi")
    raw_dir = st.text_input("Folder data mentah", "data/raw")
    out_dir = st.text_input("Folder keluaran data", "data/processed")
    report_dir = st.text_input("Folder laporan", "outputs")
    classes = st.multiselect(
        "Tiga kelas objek",
        AVAILABLE,
        default=["rendang", "gado_gado", "bakso"],
        max_selections=3,
    )
    image_size = st.selectbox("Ukuran citra CNN", [128, 160, 224, 256], index=2)
    ann_size = st.selectbox("Ukuran citra ANN", [32, 48, 64, 96], index=2)
    resize_mode = st.selectbox("Mode resize", ["pad", "crop", "stretch"])
    unseen = st.number_input("Citra unseen per kelas", 10, 200, 30)
    val_ratio = st.slider("Rasio validasi", 0.05, 0.30, 0.15, 0.05)
    test_ratio = st.slider("Rasio uji", 0.05, 0.30, 0.15, 0.05)
    aug = st.number_input("Faktor augmentasi", 0, 10, 2)
    seed = st.number_input("Random seed", 0, 99999, 42)


def make_config() -> pd_mod.Config:
    return pd_mod.Config(
        raw_dir=raw_dir,
        out_dir=out_dir,
        report_dir=report_dir,
        classes=classes,
        image_size=int(image_size),
        ann_size=int(ann_size),
        resize_mode=resize_mode,
        unseen_per_class=int(unseen),
        val_ratio=float(val_ratio),
        test_ratio=float(test_ratio),
        augment_factor=int(aug),
        seed=int(seed),
    )


tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Eksplorasi data mentah",
        "2. Jalankan pipeline",
        "3. Pratinjau preprocessing",
        "4. ANN (Bagian II)",
    ]
)

with tab1:
    if len(classes) != 3:
        st.warning("Pilih tepat tiga kelas pada sidebar.")
    elif st.button("Pindai folder data mentah"):
        try:
            raw = Path(raw_dir)
            pd_mod.extract_archives(raw)
            found = pd_mod.discover_images(raw, classes)
            counts = (
                found["label"].value_counts().reindex(classes).fillna(0).astype(int)
            )
            st.bar_chart(counts)
            st.dataframe(counts.rename("jumlah citra"))
            for label in classes:
                st.subheader(label)
                sample = found[found["label"] == label].sample(
                    min(5, int((found["label"] == label).sum())), random_state=int(seed)
                )
                cols = st.columns(5)
                for col, p in zip(cols, sample["path"]):
                    col.image(Image.open(p), width="stretch")
        except Exception as exc:
            st.error(str(exc))

with tab2:
    st.write(
        "Pipeline menjalankan audit, pembersihan, pembagian data, resize, augmentasi, "
        "statistik normalisasi, dan ekspor array untuk ANN."
    )
    if st.button("Jalankan pipeline", type="primary"):
        if len(classes) != 3:
            st.warning("Pilih tepat tiga kelas pada sidebar.")
        else:
            with st.spinner("Memproses data ..."):
                try:
                    summary = pd_mod.run_pipeline(make_config())
                    st.success(f"Selesai dalam {summary['elapsed_seconds']} detik.")
                except Exception as exc:
                    st.error(str(exc))
                    summary = None
            if summary:
                st.json(summary["audit_status"])
                st.dataframe(pd.DataFrame(summary["images_per_split_per_class"]))
                st.write(
                    "Rata-rata dan simpangan baku per kanal (RGB):",
                    summary["normalization"],
                )
                st.write("Bobot kelas:", summary["class_weights"])
    fig_dir = Path(report_dir) / "figures"
    if fig_dir.exists():
        for fig in sorted(fig_dir.glob("*.png")):
            st.image(str(fig), caption=fig.name, width=620)

with tab3:
    uploaded = st.file_uploader(
        "Unggah satu citra", type=["jpg", "jpeg", "png", "webp"]
    )
    if uploaded:
        original = pd_mod.ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        resized = pd_mod.resize_image(original, int(image_size), resize_mode)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        stats_file = Path(out_dir) / "normalization.json"
        if stats_file.exists():
            stats = json.loads(stats_file.read_text())
            mean, std = np.array(stats["mean"]), np.array(stats["std"])
        else:
            mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
            st.info(
                "normalization.json belum ada, memakai nilai ImageNet sebagai contoh."
            )
        z = (arr - mean) / std
        c1, c2 = st.columns(2)
        c1.image(original, caption=f"Asli {original.size}", width="stretch")
        c2.image(
            resized,
            caption=f"Resize {resize_mode} {resized.size}",
            width="stretch",
        )
        st.write(f"Rentang setelah skala [0,1]: {arr.min():.3f} sampai {arr.max():.3f}")
        st.write(
            f"Statistik setelah standardisasi: mean {z.mean():.3f}, std {z.std():.3f}"
        )
        rng = np.random.default_rng(int(seed))
        st.subheader("Contoh augmentasi")
        for row in range(2):
            cols = st.columns(4)
            for col in cols:
                col.image(pd_mod.augment_image(resized, rng), width="stretch")


with tab4:
    import ann_tab

    ann_tab.render()

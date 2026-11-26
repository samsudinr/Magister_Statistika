# -*- coding: utf-8 -*-
"""Tab Streamlit untuk Bagian III (CNN): ringkasan hasil, prediksi satu citra, dan Grad-CAM."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import prepare_dataset as pd_mod


@st.cache_resource(show_spinner="Memuat model ...")
def _load_cnn(path: str):
    import keras

    import train_cnn

    model = keras.models.load_model(path)
    return model, train_cnn.make_cam_model(model)


def render(model_root: str = "outputs/part3", resize_mode: str = "pad") -> None:
    root = Path(model_root)
    st.subheader("Hasil CNN")
    comparison = root / "comparison.csv"
    if comparison.exists():
        df = pd.read_csv(comparison)
        st.dataframe(df[df["split"].isin(["val", "test", "unseen", "unseen_own"])].round(4))
    model_files = sorted(root.glob("*/model.keras"))
    if not model_files:
        st.info("Belum ada model. Jalankan: python train_cnn.py")
        return
    for fig in ["training_curves.png", "confusion_test.png"]:
        for f in sorted(root.glob(f"*/{fig}")):
            st.image(str(f), caption=f"{f.parent.name}: {fig}", width=620)

    st.subheader("Prediksi citra baru dan Grad-CAM")
    classes_file = root / "classes.json"
    if not classes_file.exists():
        st.warning("classes.json tidak ditemukan. Latih ulang dengan train_cnn.py.")
        return
    class_names = json.loads(classes_file.read_text())
    names = [f.parent.name for f in model_files]
    chosen = st.selectbox("Model CNN", names, index=len(names) - 1, key="cnn_model")
    tau = st.slider("Ambang keyakinan otomatis", 0.0, 1.0, 0.70, 0.05, key="cnn_tau")
    st.caption("Harga per porsi hanya contoh, sesuaikan dengan menu kantin.")
    cols = st.columns(len(class_names))
    prices = {
        c: col.number_input(f"Harga {c} (Rp)", 0, 200000, 15000, 500, key=f"cnn_price_{c}")
        for c, col in zip(class_names, cols)
    }
    photo = st.file_uploader(
        "Unggah foto hidangan", type=["jpg", "jpeg", "png", "webp"], key="cnn_upload"
    )
    if not photo:
        return
    import train_cnn

    model, cam_model = _load_cnn(str(root / chosen / "model.keras"))
    size = int(model.input_shape[1])
    original = pd_mod.ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    prepared = np.asarray(pd_mod.resize_image(original, size, resize_mode), dtype=np.uint8)
    result = train_cnn.predict_with_cam(cam_model, prepared, class_names)
    c1, c2 = st.columns(2)
    c1.image(prepared, caption=f"Masukan model {size} x {size}", use_container_width=True)
    c2.image(result["overlay"], caption="Grad-CAM", use_container_width=True)
    st.metric("Prediksi", result["class"], f"keyakinan {result['confidence']:.1%}")
    if result["confidence"] >= tau:
        st.success(f"Otomatis: {result['class']}, Rp {prices[result['class']]:,}".replace(",", "."))
    else:
        st.warning("Keyakinan di bawah ambang. Minta kasir mengonfirmasi hidangan.")
    st.bar_chart(pd.Series(result["probs"], index=class_names, name="probabilitas"))

# -*- coding: utf-8 -*-
"""Tab Streamlit untuk Bagian II (ANN): ringkasan hasil, grafik, dan prediksi satu citra."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image


def _mean_std(block: dict) -> str:
    return f"{block['mean'] * 100:.2f} ± {block['std'] * 100:.2f}"


def render(
    out_dir: str = "outputs/ann", model_path: str = "models/ann_best.pt"
) -> None:
    out = Path(out_dir)
    st.subheader("Hasil ANN")
    metrics_file = out / "metrics.json"
    if not metrics_file.exists():
        st.info("Belum ada hasil. Jalankan: python train_ann.py --mode all --ablation")
    else:
        m = json.loads(metrics_file.read_text())
        rows = []
        for key, name in [
            ("baseline", "ANN baseline"),
            ("tuned", "ANN hasil penyetelan"),
        ]:
            if key in m:
                rows.append(
                    {
                        "Model": name,
                        "Akurasi validasi (%)": _mean_std(m[key]["val_accuracy"]),
                        "Akurasi uji (%)": _mean_std(m[key]["test_accuracy"]),
                        "Macro F1 uji (%)": _mean_std(m[key]["test_macro_f1"]),
                        "Parameter": f"{m[key]['params']:,}",
                        "Waktu latih (dtk)": f"{m[key]['train_time_sec']['mean']:.1f}",
                    }
                )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        for key in ["new_images_unseen", "new_images_unseen_own"]:
            if key in m:
                lo, hi = m[key]["accuracy_ci95"]
                st.write(
                    f"Akurasi {key.replace('new_images_', '')}: "
                    f"{m[key]['accuracy'] * 100:.2f}% "
                    f"(n = {m[key]['n']}, selang Wilson 95%: {lo * 100:.1f}% sampai {hi * 100:.1f}%)"
                )
        for name in [
            "curves_tuned.png",
            "confusion_matrix_tuned.png",
            "prediction_grid_unseen.png",
            "prediction_grid_unseen_own.png",
        ]:
            if (out / name).exists():
                st.image(str(out / name), caption=name, width=640)
        for name, title in [
            ("tuning_results.csv", "10 percobaan penyetelan terbaik"),
            ("ablation.csv", "Hasil ablasi"),
        ]:
            if (out / name).exists():
                st.write(title)
                df = pd.read_csv(out / name)
                st.dataframe(df.head(10), width="stretch")

    st.subheader("Prediksi satu citra")
    uploaded = st.file_uploader(
        "Unggah citra makanan", type=["jpg", "jpeg", "png", "webp"], key="ann_upload"
    )
    if uploaded is None:
        return
    if not Path(model_path).exists():
        st.warning(f"Model {model_path} belum ada. Latih ANN terlebih dahulu.")
        return
    try:
        import train_ann
    except ImportError:
        st.error(
            "PyTorch belum terpasang pada lingkungan ini. Jalankan aplikasi dari image GPU "
            "(docker compose -f docker-compose.ann.yml up app_gpu)."
        )
        return
    model, bundle = train_ann.load_bundle(model_path, "cpu")
    image = Image.open(uploaded)
    label, probs = train_ann.predict_pil(model, bundle, image, "cpu")
    st.image(image, width=320)
    st.success(f"Prediksi: {label} (keyakinan {probs.max() * 100:.1f}%)")
    st.bar_chart(pd.Series(probs, index=bundle["classes"]))

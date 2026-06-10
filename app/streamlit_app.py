"""Calory — Streamlit app: food detection + calorie estimation.

Run locally:  streamlit run app/streamlit_app.py
Inference uses the ONNX model via onnxruntime (DirectML locally, CPU on cloud).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

# Make the project root importable so `src` works both locally and on cloud.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calorie_estimator import estimate_default, estimate_reference  # noqa: E402
from src.config import BEST_ONNX, CONF_THRESHOLD, FOOD_BY_ID, TRAINED_CLASS_IDS  # noqa: E402
from src.detector import FoodDetector  # noqa: E402
from src.visualization import draw_detections  # noqa: E402

DEV_ONNX = ROOT / "models" / "_dev.onnx"  # 1-epoch stand-in used before final model

st.set_page_config(page_title="Calory — Deteksi Makanan & Kalori", page_icon="🍱", layout="wide")


# --------------------------------------------------------------------------- #
# Model loading (cached)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Memuat model deteksi…")
def load_detector(conf: float) -> FoodDetector | None:
    model_path = BEST_ONNX if BEST_ONNX.exists() else (DEV_ONNX if DEV_ONNX.exists() else None)
    if model_path is None:
        return None
    return FoodDetector(model_path, conf=conf)


def init_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []  # list of dicts: {name, total, n_items}


# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
def sidebar() -> tuple[float, str]:
    st.sidebar.header("⚙️ Pengaturan")
    conf = st.sidebar.slider(
        "Confidence threshold", 0.05, 0.9, CONF_THRESHOLD, 0.05,
        help="Ambang keyakinan minimum deteksi. Naikkan untuk kurangi false positive.",
    )
    mode = st.sidebar.radio(
        "Mode estimasi kalori",
        ["Default (1 deteksi = 1 porsi)", "Reference (input 1 gramasi)"],
        help="Default: 1 deteksi = 1 porsi standar. Reference: estimasi gramasi proporsional dari 1 item yang diketahui beratnya.",
    )
    st.sidebar.markdown("---")
    using_final = BEST_ONNX.exists()
    st.sidebar.caption(
        ("✅ Model final (`best.onnx`)" if using_final
         else "⚠️ Model sementara (1-epoch dev). Model final menyusul setelah training selesai.")
    )
    st.sidebar.caption(
        f"Model mendeteksi **{len(TRAINED_CLASS_IDS)} kelas** yang punya data latih: "
        + ", ".join(FOOD_BY_ID[i].name for i in TRAINED_CLASS_IDS)
    )
    return conf, mode


# --------------------------------------------------------------------------- #
# Result rendering
# --------------------------------------------------------------------------- #
def render_result(result, detections, image: Image.Image) -> None:
    col_img, col_data = st.columns([1, 1])

    with col_img:
        st.image(draw_detections(image, detections), caption="Hasil deteksi", use_container_width=True)

    with col_data:
        st.metric("Total Kalori (estimasi)", f"{result.total_calories:,.0f} kkal")

        rows = []
        for item in result.items:
            rows.append({
                "Makanan": item.name,
                "Basis": "per butir" if item.basis == "per_unit" else "per 100 g",
                "Gram (est.)": f"{item.grams:.0f}" if item.grams is not None else "—",
                "Kalori": round(item.calories, 1),
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        if result.notes:
            for note in result.notes:
                st.info(note)

    # Breakdown chart
    if result.items:
        chart_df = pd.DataFrame(
            {"Makanan": [i.name for i in result.items],
             "Kalori": [i.calories for i in result.items]}
        )
        fig = px.bar(chart_df, x="Makanan", y="Kalori", color="Makanan",
                     title="Breakdown kalori per item", text_auto=".0f")
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()
    st.title("🍱 Calory — Deteksi Makanan & Estimasi Kalori")
    st.caption("Upload foto makanan → deteksi item → estimasi total kalori.")

    conf, mode = sidebar()
    detector = load_detector(conf)
    if detector is None:
        st.error("Model belum tersedia. Jalankan `notebooks/02_training.ipynb` dulu, atau pastikan `models/best.onnx` ada.")
        st.stop()
    st.caption(f"Inference provider: `{detector.provider}`")

    tab_upload, tab_camera = st.tabs(["📁 Upload", "📷 Kamera"])
    image = None
    with tab_upload:
        up = st.file_uploader("Pilih gambar makanan", type=["jpg", "jpeg", "png"])
        if up is not None:
            image = Image.open(up)
    with tab_camera:
        cam = st.camera_input("Ambil foto (butuh HTTPS / Streamlit Cloud)")
        if cam is not None:
            image = Image.open(cam)

    if image is None:
        st.info("Belum ada gambar. Upload atau ambil foto untuk mulai.")
        return

    detections = detector.detect(image)
    if not detections:
        st.warning("Tidak ada makanan terdeteksi. Coba turunkan confidence threshold atau gambar lain.")
        st.image(image, use_container_width=True)
        return

    # Mode handling
    if mode.startswith("Default"):
        result = estimate_default(detections)
    else:
        st.subheader("Reference mode")
        labels = [f"#{i} — {d.name} ({d.confidence:.0%})" for i, d in enumerate(detections)]
        ref_idx = st.selectbox("Pilih item referensi", range(len(detections)),
                               format_func=lambda i: labels[i])
        ref_grams = st.number_input("Berat item referensi (gram)", min_value=1.0, value=100.0, step=5.0)
        result = estimate_reference(detections, ref_index=ref_idx, ref_grams=ref_grams)

    render_result(result, detections, image)

    # Session history
    st.session_state.history.append(
        {"item": len(detections), "total_kkal": round(result.total_calories), "mode": result.mode}
    )
    with st.expander(f"🕘 Riwayat sesi ({len(st.session_state.history)})"):
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()

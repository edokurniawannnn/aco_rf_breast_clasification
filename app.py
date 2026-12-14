from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocessing import (BENIGN, FEATURE_LABELS, FEATURES, MALIGNANT,
                           VALUE_MAX, VALUE_MIN, validate_input)
from train import MODELS_DIR, RESULTS_DIR, run_training

MODEL_PATH = MODELS_DIR / "rf_aco_final.pkl"
FEATURES_PATH = MODELS_DIR / "selected_features.pkl"

st.set_page_config(page_title="Klasifikasi Kanker Payudara", layout="wide")
st.title("Klasifikasi Kanker Payudara: ACO + Random Forest")
st.caption("Seleksi fitur Ant Colony Optimization, pengklasifikasi Random Forest, dataset WBCD Original.")

@st.cache_resource
def load_artifacts(mtime):
    """Muat model dan fitur terpilih. `mtime` memaksa muat ulang jika model dilatih ulang."""
    return joblib.load(MODEL_PATH), joblib.load(FEATURES_PATH)

def train_with_ui():
    with st.spinner("Melatih model: ACO mencari fitur lalu RF dilatih. Tunggu sekitar 1 menit."):
        logs = []
        try:
            run_training(log=logs.append)
        except Exception as e:
            st.error(f"Pelatihan gagal: {e}")
            return False
    load_artifacts.clear()
    return True

# Model belum ada -> latih dulu
if not (MODEL_PATH.exists() and FEATURES_PATH.exists()):
    st.warning("Model belum tersedia. Latih model lebih dulu: klik tombol di bawah, "
               "atau jalankan `python train.py` di terminal.")
    if st.button("Latih model sekarang", type="primary"):
        if train_with_ui():
            st.rerun()
    st.stop()

model, selected = load_artifacts(MODEL_PATH.stat().st_mtime)

with st.sidebar:
    st.header("Model")
    st.write(f"Fitur dipakai ACO-RF: **{len(selected)} dari {len(FEATURES)}**")
    st.write(", ".join(selected))
    dropped = [f for f in FEATURES if f not in selected]
    st.write("Dibuang: " + (", ".join(dropped) if dropped else "tidak ada"))
    if st.button("Latih ulang model"):
        if train_with_ui():
            st.rerun()

tab_pred, tab_eval = st.tabs(["Prediksi", "Hasil Pengujian"])

# Tab prediksi
with tab_pred:
    st.subheader("Masukkan 9 nilai fitur diagnostik")
    st.caption(f"Setiap nilai berupa bilangan bulat {VALUE_MIN} sampai {VALUE_MAX}.")

    with st.form("form_input"):
        cols = st.columns(3)
        values = {}
        for i, f in enumerate(FEATURES):
            values[f] = cols[i % 3].number_input(
                FEATURE_LABELS[f], min_value=VALUE_MIN, max_value=VALUE_MAX,
                value=VALUE_MIN, step=1, key=f"in_{f}")
        submitted = st.form_submit_button("Klasifikasikan", type="primary")

    if submitted:
        ok, errors = validate_input(values)                    # validasi input
        if not ok:
            for msg in errors:
                st.error(msg)
        else:
            row = pd.DataFrame([values])[FEATURES]
            used = row[selected]                                # ambil fitur sesuai subset ACO
            pred = int(model.predict(used)[0])                  # prediksi RF
            proba = model.predict_proba(used)[0]
            p_malignant = float(proba[list(model.classes_).index(MALIGNANT)])
            p_benign = float(proba[list(model.classes_).index(BENIGN)])

            if pred == MALIGNANT:
                st.error("Hasil klasifikasi: **Ganas (Malignant)**")
            else:
                st.success("Hasil klasifikasi: **Jinak (Benign)**")
            c1, c2 = st.columns(2)
            c1.metric("Probabilitas jinak", f"{p_benign:.1%}")
            c2.metric("Probabilitas ganas", f"{p_malignant:.1%}")
            with st.expander("Fitur yang dipakai model"):
                st.dataframe(used, hide_index=True)
            st.caption("Hasil ini keluaran model komputasi untuk keperluan akademik, "
                       "bukan pengganti diagnosis klinis.")

# Tab hasil pengujian
with tab_eval:
    eval_csv = RESULTS_DIR / "evaluation.csv"
    if not eval_csv.exists():
        st.info("Belum ada hasil pengujian. Jalankan `python train.py`.")
    else:
        st.subheader("Perbandingan RF Baseline vs ACO-RF (data uji)")
        st.dataframe(pd.read_csv(eval_csv, index_col=0).round(4), width="stretch")
        for name, caption in (("comparison.png", "Perbandingan metrik"),
                              ("confusion_matrix.png", "Confusion matrix")):
            img = RESULTS_DIR / name
            if img.exists():
                st.image(str(img), caption=caption, width="stretch")

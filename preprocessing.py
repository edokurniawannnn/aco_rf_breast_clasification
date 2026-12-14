import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = [
    "clump_thickness",
    "size_uniformity",
    "shape_uniformity",
    "marginal_adhesion",
    "epithelial_size",
    "bare_nucleoli",
    "bland_chromatin",
    "normal_nucleoli",
    "mitoses",
]
TARGET = "class"
BENIGN, MALIGNANT = 2, 4          # label asli dataset: 2 = jinak, 4 = ganas
VALUE_MIN, VALUE_MAX = 1, 10      # rentang nilai setiap fitur

FEATURE_LABELS = {
    "clump_thickness": "Ketebalan gumpalan sel (Clump Thickness)",
    "size_uniformity": "Keseragaman ukuran sel (Uniformity of Cell Size)",
    "shape_uniformity": "Keseragaman bentuk sel (Uniformity of Cell Shape)",
    "marginal_adhesion": "Adhesi tepi (Marginal Adhesion)",
    "epithelial_size": "Ukuran sel epitel tunggal (Single Epithelial Cell Size)",
    "bare_nucleoli": "Inti sel telanjang (Bare Nuclei)",
    "bland_chromatin": "Kromatin (Bland Chromatin)",
    "normal_nucleoli": "Nukleolus normal (Normal Nucleoli)",
    "mitoses": "Aktivitas mitosis (Mitoses)",
}


def load_and_clean(path):
    df = pd.read_csv(path)
    n_raw = len(df)

    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom tidak ditemukan di dataset: {missing_cols}")

    df = df.drop(columns=["id"], errors="ignore")      # atribut identitas bukan fitur
    df = df.replace("?", np.nan)                        # nilai hilang ditandai '?'
    n_missing = int(df.isna().any(axis=1).sum())
    df = df.dropna().reset_index(drop=True).astype(int)

    info = {
        "n_raw": n_raw,
        "n_missing": n_missing,
        "n_clean": len(df),
        "n_benign": int((df[TARGET] == BENIGN).sum()),
        "n_malignant": int((df[TARGET] == MALIGNANT).sum()),
    }
    return df[FEATURES], df[TARGET], info


def split_data(X, y, test_size=0.20, seed=42):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def validate_input(values):
    errors = []
    for f in FEATURES:
        v = values.get(f)
        if v is None:
            errors.append(f"{FEATURE_LABELS[f]}: nilai belum diisi.")
        elif float(v) != int(v):
            errors.append(f"{FEATURE_LABELS[f]}: harus bilangan bulat.")
        elif not (VALUE_MIN <= int(v) <= VALUE_MAX):
            errors.append(f"{FEATURE_LABELS[f]}: harus di antara {VALUE_MIN} dan {VALUE_MAX}.")
    return len(errors) == 0, errors

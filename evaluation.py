import matplotlib

matplotlib.use("Agg")   # tanpa jendela GUI, aman untuk server/Streamlit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from preprocessing import BENIGN, MALIGNANT
from random_forest import predict_rf

METRIC_ROWS = ["Akurasi", "Presisi", "Recall", "F1-score"]

def evaluate(model, X_test, y_test, cols, train_time):
    pred, t_pred = predict_rf(model, X_test, cols)
    cm = confusion_matrix(y_test, pred, labels=[BENIGN, MALIGNANT])   # [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    metrics = {
        "Jumlah fitur": len(cols),
        "Akurasi": accuracy_score(y_test, pred),
        "Presisi": precision_score(y_test, pred, pos_label=MALIGNANT),
        "Recall": recall_score(y_test, pred, pos_label=MALIGNANT),
        "F1-score": f1_score(y_test, pred, pos_label=MALIGNANT),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Waktu latih (s)": train_time,
        "Waktu prediksi (s)": t_pred,
    }
    return metrics, cm


def build_table(res_base, res_aco, aco_search_time):
    base = dict(res_base)
    aco = dict(res_aco)
    base["Waktu pencarian ACO (s)"] = 0.0
    aco["Waktu pencarian ACO (s)"] = aco_search_time
    base["Waktu total (s)"] = base["Waktu latih (s)"]
    aco["Waktu total (s)"] = aco["Waktu latih (s)"] + aco_search_time
    return pd.DataFrame({"RF Baseline": base, "ACO-RF": aco})

def save_confusion_matrix_png(cm_base, cm_aco, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, cm, title in zip(axes, (cm_base, cm_aco), ("RF Baseline", "ACO-RF")):
        ax.imshow(cm, cmap="Blues")
        ax.set(title=f"Confusion Matrix {title}", xlabel="Prediksi", ylabel="Aktual",
               xticks=[0, 1], yticks=[0, 1],
               xticklabels=["Jinak (2)", "Ganas (4)"], yticklabels=["Jinak (2)", "Ganas (4)"])
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=16,
                    color="white" if v > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def save_comparison_png(table, path):
    x = np.arange(len(METRIC_ROWS))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - w / 2, table.loc[METRIC_ROWS, "RF Baseline"].astype(float), w, label="RF Baseline")
    b2 = ax.bar(x + w / 2, table.loc[METRIC_ROWS, "ACO-RF"].astype(float), w, label="ACO-RF")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
    ax.set(title="Perbandingan Kinerja RF Baseline vs ACO-RF (data uji)",
           xticks=x, xticklabels=METRIC_ROWS, ylim=(0, 1.25), ylabel="Nilai")
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

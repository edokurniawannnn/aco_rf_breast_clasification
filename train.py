import argparse
from pathlib import Path

import joblib

from ant_colony import ACOConfig, run_aco
from evaluation import (build_table, evaluate, save_comparison_png,
                        save_confusion_matrix_png)
from preprocessing import FEATURES, load_and_clean, split_data
from random_forest import default_params, train_rf

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "breast_cancer_wdbc_original.csv"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def run_training(data_path=DATASET_PATH, test_size=0.20, seed=42, n_trees=100,
                 aco_config=None, log=print):
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    aco_config = aco_config or ACOConfig(seed=seed)
    rf_params = default_params(seed, n_trees)

    # 1. Praproses data
    log("[1/6] Praproses data")
    X, y, info = load_and_clean(data_path)
    log(f"  Data awal {info['n_raw']} baris | nilai hilang {info['n_missing']} baris (dihapus) "
        f"| data bersih {info['n_clean']} (jinak {info['n_benign']}, ganas {info['n_malignant']})")

    # 2. Pembagian data latih dan uji
    log("[2/6] Pembagian data latih dan uji")
    X_tr, X_te, y_tr, y_te = split_data(X, y, test_size, seed)
    log(f"  Data latih {len(X_tr)} | data uji {len(X_te)}")

    # 3. RF baseline: latih dengan 9 fitur, uji pada data uji
    log("[3/6] Latih dan uji RF baseline (9 fitur)")
    rf_base, t_base = train_rf(X_tr, y_tr, FEATURES, rf_params)
    res_base, cm_base = evaluate(rf_base, X_te, y_te, FEATURES, t_base)

    # 4. ACO mencari subset fitur terbaik (hanya data latih)
    log("[4/6] ACO mencari subset fitur terbaik")
    aco = run_aco(X_tr, y_tr, aco_config, rf_params, log)
    selected = aco["selected_features"]
    log(f"  Fitur terpilih ({len(selected)}/{len(FEATURES)}): {selected}")

    # 5. RF final dengan fitur terpilih, uji pada data uji yang sama
    log("[5/6] Latih dan uji RF final dengan fitur terpilih ACO")
    rf_aco, t_aco_train = train_rf(X_tr, y_tr, selected, rf_params)
    res_aco, cm_aco = evaluate(rf_aco, X_te, y_te, selected, t_aco_train)

    # 6. Perbandingan hasil, simpan model dan hasil pengujian
    log("[6/6] Simpan model dan hasil pengujian")
    table = build_table(res_base, res_aco, aco["elapsed"])
    joblib.dump(rf_base, MODELS_DIR / "rf_baseline.pkl")
    joblib.dump(rf_aco, MODELS_DIR / "rf_aco_final.pkl")
    joblib.dump(selected, MODELS_DIR / "selected_features.pkl")
    table.to_csv(RESULTS_DIR / "evaluation.csv")
    save_confusion_matrix_png(cm_base, cm_aco, RESULTS_DIR / "confusion_matrix.png")
    save_comparison_png(table, RESULTS_DIR / "comparison.png")

    log("\nHasil perbandingan (data uji):")
    log(table.round(4).to_string())
    return {"table": table, "selected": selected, "info": info, "aco": aco}


def main():
    p = argparse.ArgumentParser(description="Latih dan uji RF baseline vs ACO-RF")
    p.add_argument("--data", default=str(DATASET_PATH))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.20)
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--ants", type=int, default=20)
    p.add_argument("--iterations", type=int, default=30)
    a = p.parse_args()
    cfg = ACOConfig(n_ants=a.ants, max_iter=a.iterations, seed=a.seed)
    run_training(a.data, a.test_size, a.seed, a.trees, cfg)


if __name__ == "__main__":
    main()

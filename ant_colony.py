import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score

from random_forest import default_params, make_rf

@dataclass
class ACOConfig:
    n_ants: int = 20          # jumlah semut
    max_iter: int = 30        # iterasi maksimum
    patience: int = 8         # berhenti dini jika tidak membaik selama N iterasi
    alpha: float = 1.0        # bobot feromon
    beta: float = 2.0         # bobot heuristik
    rho: float = 0.3          # laju penguapan
    q: float = 1.0            # konstanta deposit feromon
    tau_init: float = 1.0     # feromon awal (merata)
    tau_min: float = 1e-3     # batas bawah feromon
    cv_folds: int = 5         # CV stratifikasi untuk fitness
    seed: int = 42

class FitnessEvaluator:
    def __init__(self, X_train, y_train, cv_folds, seed, rf_params):
        self.X, self.y = X_train, y_train
        self.rf_params = rf_params
        self.cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        self.cache = {}       # subset yang sama tidak dievaluasi ulang
        self.n_evals = 0

    def __call__(self, subset):
        key = tuple(sorted(subset))
        if key not in self.cache:
            cols = list(self.X.columns[list(key)])
            scores = cross_val_score(make_rf(self.rf_params), self.X[cols], self.y,
                                     cv=self.cv, scoring="accuracy")
            self.cache[key] = float(scores.mean())
            self.n_evals += 1
        return self.cache[key]


def run_aco(X_train, y_train, config=None, rf_params=None, log=print):
    config = config or ACOConfig()
    rf_params = rf_params or default_params(config.seed)
    rng = np.random.default_rng(config.seed)

    names = list(X_train.columns)
    n = len(names)
    evaluator = FitnessEvaluator(X_train, y_train, config.cv_folds, config.seed, rf_params)

    tau = np.full(n, config.tau_init, dtype=float)
    mi = mutual_info_classif(X_train, y_train, discrete_features=True, random_state=config.seed)
    eta = mi / mi.max() if mi.max() > 0 else np.ones(n)
    eta = np.clip(eta, 1e-3, None)

    best_subset, best_fit = None, -1.0
    no_improve = 0
    rows = []
    t0 = time.perf_counter()

    for it in range(1, config.max_iter + 1):
        solutions = []
        improved = False

        for _ in range(config.n_ants):
            #p_j = tau_j^alpha * eta_j^beta / jumlah seluruhnya
            size = int(rng.integers(1, n + 1))
            available = list(range(n))
            chosen = []
            while len(chosen) < size:
                w = (tau[available] ** config.alpha) * (eta[available] ** config.beta)
                j = int(rng.choice(available, p=w / w.sum()))
                chosen.append(j)
                available.remove(j)

            fit = evaluator(chosen)
            solutions.append((chosen, fit))

            better = fit > best_fit + 1e-12
            # Tie-break: fitness sama -> pilih subset dengan fitur lebih sedikit
            tie_smaller = (best_subset is not None and abs(fit - best_fit) <= 1e-12
                           and len(chosen) < len(best_subset))
            if better or tie_smaller:
                best_fit, best_subset = fit, sorted(chosen)
                improved = improved or better

        # delta_tau = Q * akurasi RF untuk fitur yang dipilih semut
        delta = np.zeros(n)
        for subset, fit in solutions:
            delta[subset] += config.q * fit
        tau = np.maximum((1 - config.rho) * tau + delta, config.tau_min)

        fits = [f for _, f in solutions]
        rows.append({"Iterasi": it, "Terbaik iterasi": max(fits),
                     "Terbaik global": best_fit, "Rata-rata semut": float(np.mean(fits))})
        log(f"  Iterasi {it:02d} | terbaik iterasi {max(fits):.4f} | terbaik global {best_fit:.4f} "
            f"| fitur {len(best_subset)} | evaluasi unik {evaluator.n_evals}")

        # Kriteria berhenti: iterasi maksimum atau tidak ada perbaikan selama `patience` iterasi
        no_improve = 0 if improved else no_improve + 1
        if no_improve >= config.patience:
            log(f"  Berhenti dini: tidak ada perbaikan selama {config.patience} iterasi.")
            break

    return {
        "selected_idx": best_subset,
        "selected_features": [names[i] for i in best_subset],
        "best_fitness": best_fit,
        "tau": tau,
        "eta": eta,
        "history": pd.DataFrame(rows),
        "n_unique_evals": evaluator.n_evals,
        "elapsed": time.perf_counter() - t0,
    }

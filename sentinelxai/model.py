"""Model detekcji: las losowy (Random Forest) - budowa, trening, zapis i odczyt.

Uzycie:  python -m sentinelxai.model    # model bazowy na data/processed -> models/rf_baseline.joblib
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from sentinelxai.config import MODELS_DIR, RANDOM_STATE, RESULTS_DIR
from sentinelxai.data import load_processed

MODEL_RESULTS_DIR = RESULTS_DIR / "model"
BASELINE_PATH = MODELS_DIR / "rf_baseline.joblib"

# model bazowy = domyslne ustawienia scikit-learn; oob_score daje ocene bez siegania po zbior testowy
BASELINE_PARAMS = {"n_estimators": 100, "oob_score": True, "n_jobs": -1, "random_state": RANDOM_STATE}


def build_model(**params) -> RandomForestClassifier:
    return RandomForestClassifier(**{**BASELINE_PARAMS, **params})


def train(X_train: pd.DataFrame, y_train: pd.Series, drop_features=(), **params):
    """Uczy las losowy. drop_features pozwala pominac cechy (np. Destination Port).

    Zwraca (model, czas uczenia w sekundach).
    """
    X = X_train.drop(columns=list(drop_features))
    model = build_model(**params)
    start = time.perf_counter()
    model.fit(X, y_train)
    return model, time.perf_counter() - start


def predict(model: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    """Predykcja na tych samych kolumnach (i w tej samej kolejnosci), na ktorych model byl uczony."""
    return model.predict(X[model.feature_names_in_])


def quick_check(model: RandomForestClassifier, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Szybkie sprawdzenie, czy model dziala. Pelna ocena (macierz pomylek, CV) - zadanie 6."""
    start = time.perf_counter()
    y_pred = predict(model, X_test)
    seconds = time.perf_counter() - start
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "czas_predykcji_s": seconds,
        "przeplywy_na_sekunde": len(X_test) / seconds,
    }


def forest_stats(model: RandomForestClassifier) -> dict:
    depths = np.array([tree.get_depth() for tree in model.estimators_])
    leaves = np.array([tree.get_n_leaves() for tree in model.estimators_])
    return {
        "drzewa": len(model.estimators_),
        "cechy": int(model.n_features_in_),
        "glebokosc_srednia": float(depths.mean()),
        "glebokosc_min": int(depths.min()),
        "glebokosc_max": int(depths.max()),
        "liscie_srednio": float(leaves.mean()),
        "liscie_max": int(leaves.max()),
    }


def save_model(model: RandomForestClassifier, path: Path = BASELINE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    return path


def load_model(path: Path = BASELINE_PATH) -> RandomForestClassifier:
    return joblib.load(path)


def summarize(model, train_seconds, path, X_train, X_test, y_test) -> dict:
    return {
        "parametry": {k: model.get_params()[k] for k in
                      ["n_estimators", "criterion", "max_depth", "min_samples_split", "min_samples_leaf",
                       "max_features", "bootstrap", "class_weight", "oob_score", "random_state"]},
        "wiersze_uczace": len(X_train),
        "czas_uczenia_s": train_seconds,
        "oob_accuracy": model.oob_score_,
        "rozmiar_pliku_MB": path.stat().st_size / 1e6,
        **forest_stats(model),
        **{f"test_{k}": v for k, v in quick_check(model, X_test, y_test).items()},
    }


def save_summary(summary: dict, name: str = "model_bazowy.json") -> Path:
    MODEL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_RESULTS_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return path


def run() -> dict:
    X_train, X_test, y_train, y_test = load_processed()
    model, train_seconds = train(X_train, y_train)
    path = save_model(model)
    summary = summarize(model, train_seconds, path, X_train, X_test, y_test)
    save_summary(summary)
    return summary


if __name__ == "__main__":
    for key, value in run().items():
        print(f"{key}: {value}")

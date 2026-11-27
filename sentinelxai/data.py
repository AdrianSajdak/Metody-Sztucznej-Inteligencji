"""Wczytywanie i przygotowanie danych CIC-IDS2017 (czyszczenie, podzial train/test, zapis).

Uzycie:  python -m sentinelxai.data      # caly potok: dane surowe -> data/processed/*.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sentinelxai.config import (ATTACK, BENIGN, LABEL_COL, PROCESSED_DIR, RANDOM_STATE, RAW_DIR,
                                RESULTS_DIR, WEDNESDAY_FILE)

PREP_DIR = RESULTS_DIR / "preprocessing"
DUPLICATED_COLUMN = "Fwd Header Length.1"
# -1 w tych kolumnach oznacza "brak wartosci" (CICFlowMeter), wiec nie traktujemy go jako bledu
NEGATIVE_ALLOWED = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]
TARGET = "y"  # etykieta binarna: 0 - BENIGN, 1 - DoS Hulk


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Surowy plik CSV bez zadnych zmian (nazwy kolumn jak w pliku, razem ze spacjami)."""
    return pd.read_csv(path or RAW_DIR / WEDNESDAY_FILE)


def _features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (LABEL_COL, TARGET)]


def clean(raw: pd.DataFrame, labels=(BENIGN, ATTACK)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Czyszczenie danych (metoda obrobki w scenariuszu 1).

    Zwraca oczyszczone dane (cechy float32 + kolumna y) i tabele z efektem kazdego kroku.
    """
    steps = []

    def log(name, frame):
        steps.append({"krok": name, "wiersze": len(frame), "kolumny": frame.shape[1],
                      "pamiec_MB": round(frame.memory_usage(deep=True).sum() / 1e6, 1)})

    df = raw.copy()
    log("dane surowe", df)

    df.columns = df.columns.str.strip()
    df = df[df[LABEL_COL].isin(labels)]
    log("wybór BENIGN + DoS Hulk", df)

    if DUPLICATED_COLUMN in df and df[DUPLICATED_COLUMN].equals(df["Fwd Header Length"]):
        df = df.drop(columns=[DUPLICATED_COLUMN])
    log("usunięcie zdublowanej kolumny", df)

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    log("usunięcie NaN / Inf", df)

    checked = [c for c in _features(df) if c not in NEGATIVE_ALLOWED]
    df = df[(df[checked] >= 0).all(axis=1)]
    log("usunięcie wartości ujemnych", df)

    # float32 przed szukaniem duplikatow - po konwersji rozne wiersze moglyby stac sie identyczne
    df = df.astype({c: "float32" for c in _features(df)})
    log("konwersja cech do float32", df)

    # duplikaty usuwamy PRZED podzialem, zeby ten sam przeplyw nie trafil do train i test
    df = df.drop_duplicates()
    log("usunięcie duplikatów", df)

    feats = _features(df)
    h = pd.util.hash_pandas_object(df[feats], index=False)
    conflict = df.groupby(h.values)[LABEL_COL].transform("nunique") > 1
    df = df[~conflict.values]
    log("usunięcie sprzecznych etykiet", df)

    constant = [c for c in feats if df[c].nunique() <= 1]
    df = df.drop(columns=constant)
    log("usunięcie kolumn stałych", df)

    df[TARGET] = (df.pop(LABEL_COL) == ATTACK).astype("int8")
    df = df.reset_index(drop=True)
    log("etykieta binarna 0/1", df)

    return df, pd.DataFrame(steps)


def split(df: pd.DataFrame, test_size: float = 0.3):
    """Podzial 70/30 z zachowaniem proporcji klas."""
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def overlap(X_train: pd.DataFrame, X_test: pd.DataFrame) -> int:
    """Ile wierszy testowych ma identyczny wektor cech jak jakis wiersz uczacy (powinno byc 0)."""
    h_train = set(pd.util.hash_pandas_object(X_train, index=False))
    return int(pd.util.hash_pandas_object(X_test, index=False).isin(h_train).sum())


def save_processed(X_train, X_test, y_train, y_test, out_dir: Path = PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{TARGET: y_train}).to_parquet(out_dir / "train.parquet", index=False)
    X_test.assign(**{TARGET: y_test}).to_parquet(out_dir / "test.parquet", index=False)


def load_processed(out_dir: Path = PROCESSED_DIR):
    """Zwraca X_train, X_test, y_train, y_test zapisane przez save_processed()."""
    train = pd.read_parquet(out_dir / "train.parquet")
    test = pd.read_parquet(out_dir / "test.parquet")
    return (train.drop(columns=[TARGET]), test.drop(columns=[TARGET]), train[TARGET], test[TARGET])


def split_summary(y_train: pd.Series, y_test: pd.Series) -> pd.DataFrame:
    rows = []
    for name, y in (("train", y_train), ("test", y_test)):
        rows.append({"zbiór": name, "wiersze": len(y), "BENIGN": int((y == 0).sum()),
                     "DoS Hulk": int((y == 1).sum()), "udział ataku_%": round(100 * y.mean(), 2)})
    return pd.DataFrame(rows)


def class_balance_summary(raw: pd.DataFrame, cleaned: pd.DataFrame) -> pd.DataFrame:
    raw_stripped = raw.rename(columns=str.strip)
    before = raw_stripped[raw_stripped[LABEL_COL].isin([BENIGN, ATTACK])][LABEL_COL].value_counts()
    after = cleaned[TARGET].map({0: BENIGN, 1: ATTACK}).value_counts()
    balance = pd.DataFrame({"przed": before, "po": after})
    balance["usunięto_%"] = (100 * (1 - balance["po"] / balance["przed"])).round(1)
    balance["udział_po_%"] = (100 * balance["po"] / balance["po"].sum()).round(1)
    return balance


def run() -> None:
    raw = load_raw()
    df, steps = clean(raw)
    X_train, X_test, y_train, y_test = split(df)
    save_processed(X_train, X_test, y_train, y_test)
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    steps.to_csv(PREP_DIR / "kroki_czyszczenia.csv", index=False)
    split_summary(y_train, y_test).to_csv(PREP_DIR / "podzial.csv", index=False)
    class_balance_summary(raw, df).to_csv(PREP_DIR / "klasy_przed_po.csv")
    removed = sorted(set(raw.columns.str.strip()) - set(df.columns) - {LABEL_COL})
    pd.Series(removed, name="usunieta_kolumna").to_csv(PREP_DIR / "usuniete_kolumny.csv", index=False)
    print(steps.to_string(index=False))
    print(f"\ntrain: {len(X_train)}, test: {len(X_test)}, cechy: {X_train.shape[1]}, "
          f"wspolne wiersze train/test: {overlap(X_train, X_test)}")


if __name__ == "__main__":
    run()

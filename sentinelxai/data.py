"""Wczytywanie danych CIC-IDS2017."""
from pathlib import Path

import pandas as pd

from sentinelxai.config import RAW_DIR, WEDNESDAY_FILE


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Surowy plik CSV bez zadnych zmian (nazwy kolumn jak w pliku, razem ze spacjami)."""
    return pd.read_csv(path or RAW_DIR / WEDNESDAY_FILE)

"""Funkcje pomocnicze do analizy eksploracyjnej (EDA) pliku Wednesday z CIC-IDS2017."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sentinelxai.config import ATTACK, BENIGN, LABEL_COL, RANDOM_STATE, RESULTS_DIR

EDA_DIR = RESULTS_DIR / "eda"
COLORS = {BENIGN: "#2E74B5", ATTACK: "#C0392B"}

# cechy, ktore porownujemy miedzy ruchem normalnym a DoS Hulk (hipotezy z rozdzialu 2.3 sprawozdania)
KEY_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Length of Fwd Packets", "Fwd Packet Length Max",
    "Bwd Packet Length Max", "Flow Packets/s", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.titleweight": "bold"})


def save_fig(fig, name: str) -> Path:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    path = EDA_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return path


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != LABEL_COL]


# ---------- tabele ----------

def label_table(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[LABEL_COL].value_counts()
    return pd.DataFrame({"liczba": counts, "udzial_%": (100 * counts / counts.sum()).round(2)})


def column_report(df: pd.DataFrame) -> pd.DataFrame:
    """Dla kazdej cechy: typ, liczba unikalnych wartosci, NaN, Inf, wartosci ujemne, min, max."""
    feats = feature_columns(df)
    num = df[feats]
    return pd.DataFrame({
        "typ": num.dtypes.astype(str),
        "unikalne": num.nunique(),
        "nan": num.isna().sum(),
        "inf": np.isinf(num).sum(),
        "ujemne": (num < 0).sum(),
        "min": num.replace([np.inf, -np.inf], np.nan).min(),
        "max": num.replace([np.inf, -np.inf], np.nan).max(),
    })


def conflicting_duplicates(df: pd.DataFrame) -> int:
    """Liczba wierszy, ktorych wektor cech wystepuje w danych z wiecej niz jedna etykieta."""
    h = pd.util.hash_pandas_object(df[feature_columns(df)], index=False)
    n_labels = df.groupby(h.values)[LABEL_COL].transform("nunique")
    return int((n_labels > 1).sum())


def quality_summary(df: pd.DataFrame) -> dict:
    rep = column_report(df)
    num = df[feature_columns(df)]
    return {
        "wiersze": len(df),
        "kolumny": df.shape[1],
        "pamiec_MB": round(df.memory_usage(deep=True).sum() / 1e6, 1),
        "duplikaty_wierszy": int(df.duplicated().sum()),
        "wiersze_ze_sprzeczna_etykieta": conflicting_duplicates(df),
        "kolumny_stale": rep.index[rep["unikalne"] <= 1].tolist(),
        "kolumny_z_nan": rep.loc[rep["nan"] > 0, "nan"].to_dict(),
        "kolumny_z_inf": rep.loc[rep["inf"] > 0, "inf"].to_dict(),
        # NaN i Inf czesto wystepuja w tym samym wierszu (Flow Duration = 0), wiec liczymy wiersze, nie komorki
        "wiersze_z_nan_lub_inf": int((np.isinf(num) | num.isna()).any(axis=1).sum()),
    }


def duplicates_per_label(df: pd.DataFrame) -> pd.DataFrame:
    dup = df.duplicated()
    out = pd.DataFrame({"wszystkie": df[LABEL_COL].value_counts(),
                        "duplikaty": df.loc[dup, LABEL_COL].value_counts()}).fillna(0).astype(int)
    out["duplikaty_%"] = (100 * out["duplikaty"] / out["wszystkie"]).round(1)
    return out.sort_values("wszystkie", ascending=False)


def class_comparison(df: pd.DataFrame, features=KEY_FEATURES) -> pd.DataFrame:
    """Mediana i srednia wybranych cech osobno dla BENIGN i DoS Hulk."""
    sub = df[df[LABEL_COL].isin([BENIGN, ATTACK])].replace([np.inf, -np.inf], np.nan)
    agg = sub.groupby(LABEL_COL)[list(features)].agg(["median", "mean"]).T
    return agg[[BENIGN, ATTACK]].round(1)


def top_ports(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    rows = []
    for label in (BENIGN, ATTACK):
        vc = df.loc[df[LABEL_COL] == label, "Destination Port"].value_counts(normalize=True).head(n)
        for port, share in vc.items():
            rows.append({"etykieta": label, "port": int(port), "udzial_%": round(100 * share, 2)})
    return pd.DataFrame(rows)


def high_correlations(df: pd.DataFrame, threshold: float = 0.95, sample: int = 200_000) -> pd.DataFrame:
    """Pary cech o |r| >= threshold (liczone na probce, bez kolumn stalych)."""
    feats = [c for c in feature_columns(df) if df[c].nunique() > 1]
    data = df[feats].replace([np.inf, -np.inf], np.nan).dropna()
    data = data.sample(min(sample, len(data)), random_state=RANDOM_STATE)
    corr = data.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    pairs = upper[upper >= threshold].sort_values(ascending=False)
    return pairs.rename("abs_r").reset_index().rename(columns={"level_0": "cecha_1", "level_1": "cecha_2"})


# ---------- wykresy ----------

def plot_labels(df: pd.DataFrame):
    counts = df[LABEL_COL].value_counts()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [COLORS.get(lab, "#A6A6A6") for lab in counts.index]
    bars = ax.barh(counts.index[::-1], counts.values[::-1], color=colors[::-1])
    ax.set_xscale("log")
    ax.set_xlabel("liczba przepływów (skala logarytmiczna)")
    ax.set_title("Rozkład etykiet w pliku Wednesday (dane surowe)")
    for b, v in zip(bars, counts.values[::-1]):
        ax.text(v * 1.1, b.get_y() + b.get_height() / 2, f"{v:,}".replace(",", " "), va="center", fontsize=10)
    ax.set_xlim(right=counts.max() * 6)
    sns.despine(fig)
    return fig


def plot_boxplots(df: pd.DataFrame, features=KEY_FEATURES, per_class: int = 30_000):
    """Rozklady cech dla obu klas (probka po per_class przeplywow, os symlog bo sa wartosci -1 i 0)."""
    sub = df[df[LABEL_COL].isin([BENIGN, ATTACK])].replace([np.inf, -np.inf], np.nan)
    sub = sub.groupby(LABEL_COL, group_keys=False).sample(per_class, random_state=RANDOM_STATE)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
    for ax, feat in zip(axes.flat, features):
        sns.boxplot(data=sub, x=LABEL_COL, y=feat, hue=LABEL_COL, order=[BENIGN, ATTACK],
                    palette=COLORS, ax=ax, showfliers=False, legend=False, width=0.55)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(bottom=-2)  # jedyna sensowna wartosc ujemna to -1 ("brak wartosci")
        ax.set_title(feat, fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle(f"Porównanie cech: BENIGN vs. DoS Hulk (próbka {per_class:,} przepływów z każdej klasy)"
                 .replace(",", " "), fontweight="bold")
    fig.tight_layout()
    return fig


def plot_correlation(df: pd.DataFrame, sample: int = 200_000):
    feats = [c for c in feature_columns(df) if df[c].nunique() > 1]
    data = df[feats].replace([np.inf, -np.inf], np.nan).dropna()
    data = data.sample(min(sample, len(data)), random_state=RANDOM_STATE)
    corr = data.corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax,
                xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.6, "label": "współczynnik Pearsona"})
    ax.tick_params(labelsize=6.5)
    ax.set_title("Macierz korelacji cech (bez kolumn stałych)")
    return fig

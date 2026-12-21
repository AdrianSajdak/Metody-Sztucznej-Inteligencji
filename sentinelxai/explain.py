"""Wyjasnianie decyzji modelu (XAI): waznosc cech MDI i permutacyjna, grupy skorelowanych cech,
modele bez wybranych cech i modele na top-k cechach.

Uzycie:  python -m sentinelxai.explain    # wszystkie analizy -> results/xai/
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, precision_score, recall_score

from sentinelxai import model as rf
from sentinelxai.config import RANDOM_STATE, RESULTS_DIR
from sentinelxai.data import load_processed

XAI_DIR = RESULTS_DIR / "xai"
BLUE, RED, GREEN = "#2E74B5", "#C0392B", "#548235"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.titleweight": "bold"})


# ---------- waznosc pojedynczych cech ----------

def mdi(model) -> pd.Series:
    """Wbudowana waznosc lasu losowego (Mean Decrease in Impurity), liczona na danych uczacych."""
    return (pd.Series(model.feature_importances_, index=model.feature_names_in_, name="MDI")
            .sort_values(ascending=False))


def permutation(model, X, y, n_repeats: int = 5) -> pd.DataFrame:
    """Waznosc permutacyjna na zbiorze testowym: spadek F1 po wymieszaniu jednej cechy."""
    X = X[model.feature_names_in_]
    # n_jobs=1, bo model.predict i tak uzywa wszystkich rdzeni
    r = permutation_importance(model, X, y, scoring="f1", n_repeats=n_repeats,
                               random_state=RANDOM_STATE, n_jobs=1)
    return (pd.DataFrame({"spadek_F1": r.importances_mean, "odch_std": r.importances_std}, index=X.columns)
            .sort_values("spadek_F1", ascending=False))


# ---------- grupy skorelowanych cech ----------

def correlated_groups(X: pd.DataFrame, threshold: float = 0.9, sample: int = 100_000) -> list[list[str]]:
    """Laczy cechy o |r Spearmana| >= threshold w grupy (klasteryzacja hierarchiczna, srednie wiazanie)."""
    data = X.sample(min(sample, len(X)), random_state=RANDOM_STATE)
    corr = data.corr(method="spearman").fillna(0).to_numpy()
    corr = (corr + corr.T) / 2
    np.fill_diagonal(corr, 1)
    link = hierarchy.linkage(squareform(1 - np.abs(corr), checks=False), method="average")
    labels = hierarchy.fcluster(link, t=1 - threshold, criterion="distance")
    groups: dict[int, list[str]] = {}
    for col, label in zip(X.columns, labels):
        groups.setdefault(label, []).append(col)
    return list(groups.values())


def one_per_group(ranking: pd.Series, groups: list[list[str]]) -> list[str]:
    """Ranking MDI, ale tylko z najwazniejsza cecha kazdej grupy (bez "blizniakow")."""
    group_of = {c: i for i, g in enumerate(groups) for c in g}
    picked, seen = [], set()
    for feat in ranking.index:
        if group_of[feat] not in seen:
            seen.add(group_of[feat])
            picked.append(feat)
    return picked


def response_size_features(groups: list[list[str]]) -> list[str]:
    """Wszystkie cechy rozmiaru odpowiedzi serwera: grupa Bwd Packet Length Max + pozostale Bwd Packet Length *."""
    size_group = next(g for g in groups if "Bwd Packet Length Max" in g)
    others = [c for g in groups for c in g if c.startswith("Bwd Packet Length") and c not in size_group]
    return size_group + others


def group_name(cols: list[str], ranking: pd.Series) -> str:
    """Nazwa grupy = najwazniejsza (wg MDI) cecha w grupie + liczba pozostalych."""
    lead = max(cols, key=lambda c: ranking.get(c, 0))
    return lead if len(cols) == 1 else f"{lead} (+{len(cols) - 1})"


def group_permutation(model, X, y, groups, ranking: pd.Series, n_repeats: int = 5) -> pd.DataFrame:
    """Spadek F1 po wymieszaniu calej grupy cech naraz (te same permutacje wierszy dla wszystkich cech grupy).

    Przy pojedynczych cechach model po wymieszaniu jednej z nich korzysta z jej "blizniaka",
    wiec waznosc obu wychodzi zanizona - grupy omijaja ten problem.
    """
    X = X[model.feature_names_in_]
    rng = np.random.default_rng(RANDOM_STATE)
    base = f1_score(y, model.predict(X))
    rows = []
    for cols in groups:
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            drops.append(base - f1_score(y, model.predict(shuffled)))
        rows.append({"grupa": group_name(cols, ranking), "liczba_cech": len(cols), "cechy": ", ".join(cols),
                     "spadek_F1": float(np.mean(drops)), "odch_std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("spadek_F1", ascending=False).reset_index(drop=True)


# ---------- eksperymenty z podzbiorami cech ----------

def _scores(model, X_test, y_test) -> dict:
    y_pred = rf.predict(model, X_test)
    return {"precision": precision_score(y_test, y_pred), "recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred), "bledy": int((y_pred != y_test.to_numpy()).sum())}


def without_features(X_train, y_train, X_test, y_test, variants: dict[str, list[str]]) -> pd.DataFrame:
    """Uczy model bez wybranych cech - czy model nie opiera sie na jednym "skrocie"?"""
    rows = []
    for name, dropped in variants.items():
        model, seconds = rf.train(X_train, y_train, drop_features=dropped)
        rows.append({"wariant": name, "usuniete_cechy": len(dropped), "cechy": model.n_features_in_,
                     **_scores(model, X_test, y_test), "czas_uczenia_s": seconds})
    return pd.DataFrame(rows)


def top_k(X_train, y_train, X_test, y_test, ranking: list[str], ks=(1, 2, 3, 5, 10, 20)) -> pd.DataFrame:
    """Model uczony tylko na k najwazniejszych cechach.

    Ranking bierzemy z MDI (liczonej na danych uczacych), zeby wyboru cech nie robic na zbiorze testowym.
    """
    rows = []
    for k in ks:
        feats = ranking[:k]
        model, seconds = rf.train(X_train[feats], y_train)
        rows.append({"k": k, **_scores(model, X_test, y_test), "czas_uczenia_s": seconds,
                     "cechy": ", ".join(feats)})
    return pd.DataFrame(rows)


# ---------- wykresy ----------

def save_fig(fig, name: str):
    XAI_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(XAI_DIR / name, dpi=200, bbox_inches="tight", facecolor="white")


def plot_mdi_vs_permutation(mdi_s: pd.Series, perm: pd.DataFrame, top: int = 15):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.2))
    m = mdi_s.head(top)[::-1]
    a1.barh(m.index, m.values, color=BLUE)
    a1.set_title(f"MDI – top {top} (dane uczące)")
    a1.set_xlabel("ważność MDI (suma = 1)")
    p = perm.head(top)[::-1]
    a2.barh(p.index, p["spadek_F1"], xerr=p["odch_std"], color=RED, ecolor="#555555", capsize=2)
    a2.set_title(f"Ważność permutacyjna – top {top} (zbiór testowy)")
    a2.set_xlabel("spadek F1 po wymieszaniu cechy")
    a2.xaxis.set_major_locator(plt.MaxNLocator(5))
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_groups(groups_df: pd.DataFrame, top: int = 12):
    g = groups_df.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [RED if n > 1 else BLUE for n in g["liczba_cech"]]
    ax.barh(g["grupa"], g["spadek_F1"], color=colors)
    # skala log, bo jedna grupa dominuje i reszta bylaby niewidoczna
    ax.set_xscale("log")
    for y, v in enumerate(g["spadek_F1"]):
        label = f"{v:.4f}".replace(".", ",") if v >= 1e-4 else "< 0,0001"
        ax.text(v * 1.15, y, label, va="center", fontsize=9)
    ax.set_xlim(right=g["spadek_F1"].max() * 4)
    ax.set_xlabel("spadek F1 po wymieszaniu całej grupy (skala logarytmiczna)")
    ax.set_title(f"Ważność permutacyjna grup skorelowanych cech – top {top}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=RED), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              labels=["grupa kilku cech", "pojedyncza cecha"], loc="lower right", frameon=False)
    fig.tight_layout()
    return fig


def plot_top_k(topk_df: pd.DataFrame, full_f1: float, n_features: int, topk_groups_df: pd.DataFrame | None = None):
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    series = [(topk_df, BLUE, "top-k cech wg MDI", -12)]
    if topk_groups_df is not None:
        series.append((topk_groups_df, GREEN, "top-k cech wg MDI, po jednej z grupy", 8))
    other = topk_groups_df.set_index("k")["F1"] if topk_groups_df is not None else pd.Series(dtype=float)
    for df, color, label, dy in series:
        ax.plot(df["k"], df["F1"], marker="o", color=color, label=label)
        for k, f1 in zip(df["k"], df["F1"]):
            if color == BLUE and k in other.index and abs(other[k] - f1) < 5e-4:
                continue  # ta sama wartosc co na drugiej krzywej - jedna etykieta wystarczy
            offset_x = -14 if (color == GREEN and k == 3) else 0
            offset_y = dy - 3 if (color == BLUE and k == 20) else dy
            va = "top" if offset_y < 0 else "bottom"
            ax.annotate(f"{f1:.4f}".replace(".", ","), (k, f1), textcoords="offset points",
                        xytext=(offset_x, offset_y), ha="center", va=va, fontsize=8.5, color=color)
    ax.axhline(full_f1, color=RED, linestyle="--", label=f"wszystkie {n_features} cech")
    ax.set_ylim(bottom=min(topk_df["F1"].min(), 0.949) - 0.004, top=1.0055)
    ax.set_xscale("log")
    ax.set_xticks(topk_df["k"], [str(k) for k in topk_df["k"]])
    ax.set_xlabel("liczba cech k (skala logarytmiczna)")
    ax.set_ylabel("F1 na zbiorze testowym")
    ax.set_title("Skuteczność modelu uczonego tylko na k najważniejszych cechach")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ---------- calosc ----------

def run() -> dict:
    X_train, X_test, y_train, y_test = load_processed()
    model = rf.load_model() if rf.BASELINE_PATH.exists() else rf.train(X_train, y_train)[0]
    full_f1 = f1_score(y_test, rf.predict(model, X_test))

    mdi_s = mdi(model)
    perm = permutation(model, X_test, y_test)
    groups = correlated_groups(X_train)
    groups_df = group_permutation(model, X_test, y_test, groups, mdi_s)
    size_group = next(g for g in groups if "Bwd Packet Length Max" in g)
    all_size = response_size_features(groups)
    strict = ["Destination Port", *all_size]
    variants = {
        "wszystkie cechy": [],
        "bez Destination Port": ["Destination Port"],
        "bez grupy Bwd Packet Length Max": size_group,
        "bez portu i wszystkich cech rozmiaru odpowiedzi": strict,
    }
    without = without_features(X_train, y_train, X_test, y_test, variants)
    m_strict, _ = rf.train(X_train, y_train, drop_features=strict)
    mdi_strict = mdi(m_strict)
    topk = top_k(X_train, y_train, X_test, y_test, list(mdi_s.index))
    topk_groups = top_k(X_train, y_train, X_test, y_test, one_per_group(mdi_s, groups))

    XAI_DIR.mkdir(parents=True, exist_ok=True)
    mdi_s.to_csv(XAI_DIR / "mdi.csv")
    perm.to_csv(XAI_DIR / "permutacyjna.csv")
    groups_df.to_csv(XAI_DIR / "grupy.csv", index=False)
    without.to_csv(XAI_DIR / "bez_cech.csv", index=False)
    topk.to_csv(XAI_DIR / "top_k.csv", index=False)
    topk_groups.to_csv(XAI_DIR / "top_k_po_jednej_z_grupy.csv", index=False)
    mdi_strict.to_csv(XAI_DIR / "mdi_bez_skrotow.csv")
    save_fig(plot_mdi_vs_permutation(mdi_s, perm), "waznosc_mdi_permutacyjna.png")
    save_fig(plot_groups(groups_df), "waznosc_grup.png")
    save_fig(plot_top_k(topk, full_f1, model.n_features_in_, topk_groups), "top_k.png")
    common = sorted(set(mdi_s.index[:10]) & set(perm.index[:10]))
    port_pos = int(list(mdi_s.index).index("Destination Port") + 1)
    summary = {
        "F1_pelny_model": full_f1,
        "liczba_grup": len(groups),
        "grupy_wielocechowe": sum(len(g) > 1 for g in groups),
        "grupa_rozmiaru_odpowiedzi": size_group,
        "cechy_rozmiaru_odpowiedzi": all_size,
        "wspolne_top10": common,
        "pozycja_MDI_Destination_Port": port_pos,
    }
    with open(XAI_DIR / "podsumowanie.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    print(run())

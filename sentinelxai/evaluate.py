"""Testowanie, strojenie hiperparametrow, walidacja krzyzowa i macierze pomylek (Zadanie 6).

Uzycie:  python -m sentinelxai.evaluate    # pelna ewaluacja -> results/evaluation/, models/
"""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from sentinelxai import data as data_mod
from sentinelxai import explain as xai
from sentinelxai import model as rf
from sentinelxai.config import (ATTACK, BENIGN, LABEL_COL, MODELS_DIR, RANDOM_STATE,
                                RESULTS_DIR)

EVAL_DIR = RESULTS_DIR / "evaluation"
TUNED_PATH = MODELS_DIR / "rf_tuned.joblib"
FINAL_PATH = MODELS_DIR / "rf_final.joblib"

BLUE, RED, GREEN, ORANGE = "#2E74B5", "#C0392B", "#548235", "#D97706"

PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5, 10],
}

OTHER_DOS_LABELS = ("DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.titleweight": "bold"})


# ---------- metryki i macierz pomylek ----------

def evaluate_model(model: RandomForestClassifier, X_test: pd.DataFrame,
                   y_test: pd.Series) -> tuple[dict, np.ndarray]:
    """Pelny zestaw metryk klasyfikacji binarnej, czasy i macierz pomylek 2x2."""
    X = X_test[model.feature_names_in_]
    start = time.perf_counter()
    y_pred = model.predict(X)
    pred_s = time.perf_counter() - start
    y_proba = model.predict_proba(X)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "FPR_%": float(100.0 * fp / (fp + tn)),
        "FNR_%": float(100.0 * fn / (fn + tp)),
        "bledy": int(fp + fn),
        "czas_predykcji_s": float(pred_s),
        "przeplywy_na_sekunde": float(len(X) / pred_s),
    }
    return metrics, cm


# ---------- strojenie hiperparametrow i walidacja krzyzowa ----------

def grid_search(X_train: pd.DataFrame, y_train: pd.Series, param_grid: dict | None = None,
                n_splits: int = 5, sample_size: int | None = 50_000) -> tuple[pd.DataFrame, dict]:
    """GridSearchCV (5-krotna stratyfikowana CV, miara F1) wylacznie na zbiorze uczacym.

    Dla przyspieszenia przeszukiwania 27 konfiguracji (135 dopasowan) stosujemy stratyfikowana
    probke ze zbioru uczacego (domyslnie 50 000 przeplywow), a wybrane konfiguracje weryfikujemy
    pelna 5-krotna walidacja krzyzowa na wszystkich 412 108 przeplywach uczacych.
    """
    grid = param_grid or PARAM_GRID
    if sample_size is not None and sample_size < len(X_train):
        X_gs, _, y_gs, _ = train_test_split(
            X_train, y_train, train_size=sample_size, stratify=y_train, random_state=RANDOM_STATE
        )
    else:
        X_gs, y_gs = X_train, y_train

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    base_est = RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        estimator=base_est,
        param_grid=grid,
        scoring="f1",
        cv=cv,
        n_jobs=1,
        refit=False,
        return_train_score=True,
    )
    gs.fit(X_gs, y_gs)

    res = pd.DataFrame(gs.cv_results_)
    out = pd.DataFrame({
        "rank": res["rank_test_score"].astype(int),
        "n_estimators": res["param_n_estimators"].astype(int),
        "max_depth": res["param_max_depth"].apply(lambda v: "None" if v is None else str(int(v))),
        "min_samples_split": res["param_min_samples_split"].astype(int),
        "cv_f1_mean": res["mean_test_score"],
        "cv_f1_std": res["std_test_score"],
        "train_f1_mean": res["mean_train_score"],
        "mean_fit_time_s": res["mean_fit_time"],
    }).sort_values(["rank", "mean_fit_time_s"]).reset_index(drop=True)

    best_params = {
        "n_estimators": int(gs.best_params_["n_estimators"]),
        "max_depth": gs.best_params_["max_depth"],
        "min_samples_split": int(gs.best_params_["min_samples_split"]),
    }
    return out, best_params


def cross_validate_config(X_train: pd.DataFrame, y_train: pd.Series,
                          features: list[str] | None = None,
                          params: dict | None = None,
                          n_splits: int = 5) -> dict:
    """Pelna 5-krotna stratyfikowana walidacja krzyzowa na calym zbiorze uczacym."""
    X = X_train[features] if features is not None else X_train
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    cfg = {"oob_score": False, **(params or {})}

    accs, precs, recs, f1s = [], [], [], []
    start = time.perf_counter()
    for tr_idx, val_idx in cv.split(X, y_train):
        est = rf.build_model(**cfg)
        est.fit(X.iloc[tr_idx], y_train.iloc[tr_idx])
        pred = est.predict(X.iloc[val_idx])
        yv = y_train.iloc[val_idx]
        accs.append(accuracy_score(yv, pred))
        precs.append(precision_score(yv, pred))
        recs.append(recall_score(yv, pred))
        f1s.append(f1_score(yv, pred))
    elapsed = time.perf_counter() - start
    return {
        "cv_accuracy_mean": float(np.mean(accs)),
        "cv_precision_mean": float(np.mean(precs)),
        "cv_recall_mean": float(np.mean(recs)),
        "cv_f1_mean": float(np.mean(f1s)),
        "cv_f1_std": float(np.std(f1s)),
        "cv_czas_s": float(elapsed),
    }


def load_top_features(k: int, X_train: pd.DataFrame | None = None,
                      model: RandomForestClassifier | None = None) -> list[str]:
    """Wczytuje top-k cech (po jednej z grupy) z wynikow XAI lub wylicza je na danych uczacych."""
    csv_path = RESULTS_DIR / "xai" / "top_k_po_jednej_z_grupy.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        row = df.loc[df["k"] == k]
        if not row.empty:
            return [c.strip() for c in str(row.iloc[0]["cechy"]).split(",")]
    if X_train is None or model is None:
        raise FileNotFoundError(f"Brak {csv_path} oraz danych do przeliczenia rankingu.")
    mdi_s = xai.mdi(model)
    groups = xai.correlated_groups(X_train)
    return xai.one_per_group(mdi_s, groups)[:k]


# ---------- test generalizacji na innych wariantach DoS ----------

def load_other_dos(feature_cols: list[str], raw_path: Path | None = None) -> pd.DataFrame:
    """Wczytuje i oczyszcza pozostale ataki DoS z pliku Wednesday (GoldenEye, slowloris, Slowhttptest)."""
    raw = data_mod.load_raw(raw_path)
    df = raw.copy()
    df.columns = df.columns.str.strip()
    df = df[df[LABEL_COL].isin(OTHER_DOS_LABELS)].copy()
    if data_mod.DUPLICATED_COLUMN in df and df[data_mod.DUPLICATED_COLUMN].equals(df["Fwd Header Length"]):
        df = df.drop(columns=[data_mod.DUPLICATED_COLUMN])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    checked = [c for c in feature_cols if c not in data_mod.NEGATIVE_ALLOWED]
    df = df[(df[checked] >= 0).all(axis=1)]
    df = df.astype({c: "float32" for c in feature_cols})
    df = df.drop_duplicates(subset=[*feature_cols, LABEL_COL]).reset_index(drop=True)
    return df[[*feature_cols, LABEL_COL]]


def evaluate_other_dos(models: dict[str, RandomForestClassifier],
                       other_df: pd.DataFrame) -> pd.DataFrame:
    """Jaki odsetek nieznanych wariantow DoS wykrywa model uczony wylacznie na DoS Hulk?"""
    rows = []
    for label in OTHER_DOS_LABELS:
        sub = other_df[other_df[LABEL_COL] == label]
        X_sub = sub.drop(columns=[LABEL_COL])
        for model_name, est in models.items():
            preds = rf.predict(est, X_sub)
            detected = int((preds == 1).sum())
            rows.append({
                "atak": label,
                "model": model_name,
                "przeplywy": len(sub),
                "wykryte": detected,
                "wykrywalnosc_%": round(100.0 * detected / len(sub), 2),
            })
    return pd.DataFrame(rows)


# ---------- wykresy ----------

def save_fig(fig, name: str) -> Path:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    path = EVAL_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return path


def plot_grid_search(grid_df: pd.DataFrame):
    """Heatmapa F1 (5-krotna CV) dla wszystkich 27 konfiguracji GridSearchCV."""
    n_vals = sorted(grid_df["n_estimators"].unique())
    depth_order = ["10", "20", "None"]
    split_order = sorted(grid_df["min_samples_split"].unique())
    vmin = float(grid_df["cv_f1_mean"].min())
    vmax = float(grid_df["cv_f1_mean"].max())

    fig, axes = plt.subplots(1, len(n_vals), figsize=(14, 4.3))
    for idx, (ax, n_est) in enumerate(zip(axes, n_vals)):
        sub = grid_df[grid_df["n_estimators"] == n_est]
        piv = sub.pivot(index="max_depth", columns="min_samples_split", values="cv_f1_mean")
        piv = piv.reindex(index=depth_order, columns=split_order)
        annot = piv.map(lambda v: f"{v:.5f}".replace(".", ","))
        sns.heatmap(
            piv, annot=annot, fmt="", cmap="Blues", vmin=vmin, vmax=vmax,
            yticklabels=(depth_order if idx == 0 else False),
            cbar=(ax is axes[-1]), ax=ax, linewidths=0.8, linecolor="white",
            annot_kws={"fontsize": 9},
            cbar_kws={"label": "średnie F1 (5-krotna CV)"} if ax is axes[-1] else None,
        )
        ax.set_title(f"n_estimators = {n_est}")
        ax.set_xlabel("min_samples_split")
        ax.set_ylabel("max_depth" if idx == 0 else "")
        if idx == 0:
            ax.tick_params(axis="y", labelrotation=0)
    fig.suptitle("Strojenie hiperparametrów Random Forest – wyniki GridSearchCV (5-krotna CV, miara F1)",
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    return fig


def plot_confusion_matrices(cms: dict[str, np.ndarray]):
    """Siatka macierzy pomylek dla wybranych konfiguracji na zbiorze testowym."""
    items = list(cms.items())
    ncols = 2
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 4.4 * nrows))
    axes = np.atleast_1d(axes).ravel()

    labels = ["BENIGN (0)", "DoS Hulk (1)"]
    for ax, (title, cm) in zip(axes, items):
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = 100.0 * cm / row_sums
        annot = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                cnt = f"{cm[i, j]:,}".replace(",", " ")
                p = f"{pct[i, j]:.2f}%".replace(".", ",")
                annot[i, j] = f"{cnt}\n({p})"
        sns.heatmap(
            pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100,
            xticklabels=labels, yticklabels=labels, cbar=False, ax=ax,
            linewidths=1.2, linecolor="#CBD5E1", annot_kws={"fontsize": 10.5, "fontweight": "bold"},
        )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#CBD5E1")
            spine.set_linewidth(1.2)
        errors = int(cm[0, 1] + cm[1, 0])
        ax.set_title(f"{title}\n(FP = {cm[0, 1]}, FN = {cm[1, 0]}, razem {errors} błędów)", fontsize=10.2, pad=10)
        ax.set_xlabel("klasa przewidziana")
        ax.set_ylabel("klasa rzeczywista")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    for ax in axes[len(items):]:
        ax.axis("off")

    fig.suptitle("Macierze pomyłek wybranych konfiguracji modelu (zbiór testowy: 176 618 przepływów)",
                 fontweight="bold", y=1.03 if nrows == 1 else 1.01)
    fig.tight_layout()
    return fig


def plot_config_comparison(df: pd.DataFrame):
    """Porownanie konfiguracji: liczba bledow (FP + FN) na tescie oraz czas uczenia."""
    ordered = df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(ordered))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.5, 4.8), sharey=True)

    # panel 1: FP i FN na zbiorze testowym (skala log lub liniowa – dopasowana do rozpietosci)
    fp = ordered["FP"].to_numpy()
    fn = ordered["FN"].to_numpy()
    tot = ordered["bledy"].to_numpy()
    a1.barh(y, fp, color=ORANGE, label="FP (fałszywe alarmy)")
    a1.barh(y, fn, left=fp, color=RED, label="FN (przepuszczone ataki)")
    max_err = tot.max()
    for yi, t, f1v in zip(y, tot, ordered["f1"]):
        lbl = f" {t:,}".replace(",", " ") + f"  (F1 = {f1v:.4f})".replace(".", ",")
        a1.text(t + max_err * 0.018, yi, lbl, va="center", fontsize=9)
    a1.set_xlim(0, max_err * 1.58)
    a1.set_yticks(y, ordered["konfiguracja"])
    a1.set_xlabel("liczba błędnych decyzji na 176 618 przepływach (mniej = lepiej)")
    a1.set_title("Błędy na zbiorze testowym (FP vs. FN)")
    a1.legend(frameon=False, loc="lower right")
    a1.spines[["top", "right"]].set_visible(False)

    # panel 2: czas uczenia
    times = ordered["czas_uczenia_s"].to_numpy()
    colors = [GREEN if "top" in name.lower() else BLUE for name in ordered["konfiguracja"]]
    a2.barh(y, times, color=colors)
    max_t = times.max()
    for yi, ts, feats in zip(y, times, ordered["cechy"]):
        lbl = f" {ts:.1f} s ({feats} cech)".replace(".", ",")
        a2.text(ts + max_t * 0.02, yi, lbl, va="center", fontsize=9)
    a2.set_xlim(0, max_t * 1.48)
    a2.set_xlabel("czas uczenia na pełnym zbiorze uczącym [s]")
    a2.set_title("Czas uczenia modelu (412 108 przepływów)")
    a2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Porównanie konfiguracji Random Forest – skuteczność i koszt obliczeniowy",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_generalization(gen_df: pd.DataFrame, hulk_recalls: dict[str, float]):
    """Wykrywalnosc innych wariantow DoS z pliku Wednesday (test generalizacji)."""
    hulk_rows = [
        {"atak": f"{ATTACK}\n(test)", "model": m, "wykrywalnosc_%": round(100.0 * r, 2)}
        for m, r in hulk_recalls.items()
    ]
    plot_df = pd.concat([pd.DataFrame(hulk_rows), gen_df[["atak", "model", "wykrywalnosc_%"]]],
                        ignore_index=True)
    attack_order = [f"{ATTACK}\n(test)", *OTHER_DOS_LABELS]
    model_order = list(hulk_recalls.keys())
    palette = [BLUE, GREEN, RED][:len(model_order)]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    sns.barplot(data=plot_df, x="atak", y="wykrywalnosc_%", hue="model",
                order=attack_order, hue_order=model_order, palette=palette, ax=ax)
    for container in ax.containers:
        labels = []
        for bar in container:
            h = bar.get_height()
            fmt = f"{h:.2f}%" if h >= 99.5 else f"{h:.1f}%"
            labels.append(fmt.replace(".", ","))
        ax.bar_label(container, labels=labels, padding=3, fontsize=8.5)
    ax.set_ylim(0, 116)
    ax.set_xlabel("")
    ax.set_ylabel("odsetek wykrytych przepływów ataku [%]")
    ax.set_title("Generalizacja modelu nauczonego na DoS Hulk na inne warianty DoS (plik Wednesday)")
    ax.legend(title="", frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ---------- calosc ----------

def run() -> dict:
    X_train, X_test, y_train, y_test = data_mod.load_processed()
    baseline = rf.load_model() if rf.BASELINE_PATH.exists() else rf.train(X_train, y_train)[0]

    # 1. GridSearchCV (27 konfiguracji, 5-krotna CV na stratyfikowanej probce 50 000 ze zbioru uczacego)
    print("1/4 GridSearchCV (27 konfiguracji, 5-krotna CV)...", flush=True)
    grid_df, best_params = grid_search(X_train, y_train, sample_size=50_000)
    print(f"    Najlepsze parametry: {best_params} (CV F1 = {grid_df.iloc[0]['cv_f1_mean']:.5f})", flush=True)

    # 2. Dobor cech z XAI (wyznaczony wylacznie na danych uczacych)
    top10 = load_top_features(10, X_train, baseline)
    top20 = load_top_features(20, X_train, baseline)

    # 3. Pelna 5-krotna CV (412 108 przeplywow) + pelny trening + ocena na zbiorze testowym (176 618)
    configs = [
        ("RF – bazowy (67 cech)", None, {}),
        ("RF – płytki, max_depth=10 (67 cech)", None, {"max_depth": 10}),
        ("RF – po strojeniu (67 cech)", None, best_params),
        ("RF – top 10 cech (po 1 z grupy)", top10, {}),
        ("RF – top 20 cech (po 1 z grupy)", top20, {}),
        ("RF – top 20 cech + strojenie", top20, best_params),
    ]

    print("2/4 Pelna 5-krotna CV (412 108) i ewaluacja na tescie (176 618)...", flush=True)
    rows = []
    cms = {}
    trained_models = {}
    for name, feats, params in configs:
        print(f"    -> {name}", flush=True)
        cv_res = cross_validate_config(X_train, y_train, features=feats, params=params, n_splits=5)
        X_tr = X_train[feats] if feats is not None else X_train
        est, train_s = rf.train(X_tr, y_train, **params)
        test_res, cm = evaluate_model(est, X_test, y_test)
        tmp_path = MODELS_DIR / "_tmp_size.joblib"
        rf.save_model(est, tmp_path)
        size_mb = tmp_path.stat().st_size / 1e6
        tmp_path.unlink(missing_ok=True)
        if name == "RF – po strojeniu (67 cech)":
            rf.save_model(est, TUNED_PATH)
        elif name == "RF – bazowy (67 cech)":
            rf.save_model(est, rf.BASELINE_PATH)

        trained_models[name] = est
        cms[name] = cm
        rows.append({
            "konfiguracja": name,
            "cechy": int(est.n_features_in_),
            "n_estimators": int(est.n_estimators),
            "max_depth": "None" if est.max_depth is None else str(est.max_depth),
            "min_samples_split": int(est.min_samples_split),
            **cv_res,
            **test_res,
            "czas_uczenia_s": float(train_s),
            "oob_accuracy": float(est.oob_score_),
            "rozmiar_MB": round(size_mb, 2),
        })

    comp_df = pd.DataFrame(rows)
    best_name = str(comp_df.sort_values(["cv_f1_mean", "f1"], ascending=False).iloc[0]["konfiguracja"])
    rf.save_model(trained_models[best_name], FINAL_PATH)

    # Wybor 4 kluczowych macierzy pomylek do wykresu
    cm_plot_keys = [
        "RF – bazowy (67 cech)",
        "RF – płytki, max_depth=10 (67 cech)",
        "RF – po strojeniu (67 cech)",
        best_name if best_name not in ("RF – bazowy (67 cech)", "RF – płytki, max_depth=10 (67 cech)", "RF – po strojeniu (67 cech)") else "RF – top 20 cech + strojenie",
    ]
    cm_rows = [
        {"konfiguracja": k, "TN": int(cms[k][0, 0]), "FP": int(cms[k][0, 1]),
         "FN": int(cms[k][1, 0]), "TP": int(cms[k][1, 1])}
        for k in cms
    ]

    # 4. Generalizacja na pozostale warianty DoS z pliku Wednesday (Jameel i in. [9])
    print("3/4 Test generalizacji na innych wariantach DoS (GoldenEye, slowloris, Slowhttptest)...", flush=True)
    other_df = load_other_dos(list(X_train.columns))
    groups = xai.correlated_groups(X_train)
    strict_drop = ["Destination Port", *xai.response_size_features(groups)]
    m_strict, _ = rf.train(X_train, y_train, drop_features=strict_drop)
    gen_models = {
        "RF bazowy (67 cech)": trained_models["RF – bazowy (67 cech)"],
        "RF finalny (top 20)": trained_models[best_name],
        "RF bez portu i rozm. odp. (54 cechy)": m_strict,
    }
    gen_df = evaluate_other_dos(gen_models, other_df)
    hulk_recalls = {
        "RF bazowy (67 cech)": float(comp_df.loc[comp_df["konfiguracja"] == "RF – bazowy (67 cech)", "recall"].iloc[0]),
        "RF finalny (top 20)": float(comp_df.loc[comp_df["konfiguracja"] == best_name, "recall"].iloc[0]),
        "RF bez portu i rozm. odp. (54 cechy)": float(recall_score(y_test, rf.predict(m_strict, X_test))),
    }

    # 5. Zapis wynikow i wykresow
    print("4/4 Zapis tabel i wykresow do results/evaluation/...", flush=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(EVAL_DIR / "gridsearch_cv.csv", index=False)
    comp_df.to_csv(EVAL_DIR / "porownanie_konfiguracji.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(EVAL_DIR / "macierze_pomylek.csv", index=False)
    gen_df.to_csv(EVAL_DIR / "generalizacja_inne_dos.csv", index=False)

    save_fig(plot_grid_search(grid_df), "strojenie_hiperparametrow.png")
    save_fig(plot_confusion_matrices({k: cms[k] for k in cm_plot_keys}), "macierze_pomylek.png")
    save_fig(plot_config_comparison(comp_df), "porownanie_konfiguracji.png")
    save_fig(plot_generalization(gen_df, hulk_recalls), "generalizacja_inne_dos.png")
    plt.close("all")

    best_row = comp_df.loc[comp_df["konfiguracja"] == best_name].iloc[0]
    summary = {
        "gridsearch_probka_uczaca": 50_000,
        "gridsearch_liczba_konfiguracji": len(grid_df),
        "gridsearch_najlepsze_parametry": best_params,
        "gridsearch_najlepsze_cv_f1": float(grid_df.iloc[0]["cv_f1_mean"]),
        "najlepsza_konfiguracja": best_name,
        "najlepsza_cv_f1": float(best_row["cv_f1_mean"]),
        "najlepsza_cv_f1_std": float(best_row["cv_f1_std"]),
        "najlepsza_test_accuracy": float(best_row["accuracy"]),
        "najlepsza_test_precision": float(best_row["precision"]),
        "najlepsza_test_recall": float(best_row["recall"]),
        "najlepsza_test_f1": float(best_row["f1"]),
        "najlepsza_test_roc_auc": float(best_row["roc_auc"]),
        "najlepsza_test_bledy": int(best_row["bledy"]),
        "najlepsza_test_FP": int(best_row["FP"]),
        "najlepsza_test_FN": int(best_row["FN"]),
        "najlepsza_rozmiar_MB": float(best_row["rozmiar_MB"]),
        "top10_cechy": top10,
        "top20_cechy": top20,
        "inne_dos_liczba_przeplywow": {
            lbl: int((other_df[LABEL_COL] == lbl).sum()) for lbl in OTHER_DOS_LABELS
        },
    }
    with open(EVAL_DIR / "podsumowanie.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))

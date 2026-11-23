# SentinelXAI – wyjaśnialna detekcja ataku DoS Hulk

Projekt z przedmiotu **Metody Sztucznej Inteligencji w Cyberbezpieczeństwie** (Politechnika Krakowska, WIiT, 2026/2027).
Zespół **Cyber Sentinels**: Jan Wojnicki (kierownik), Adrian Sajdak, Wiktor Zmiendak.

Temat alternatywny nr 3 – *Wyjaśnialność modeli (XAI)*, scenariusz 1: wykrywanie ataku DoS Hulk w ruchu
sieciowym (zbiór CIC-IDS2017) lasem losowym i analiza ważności cech.

## Struktura

| Ścieżka | Zawartość |
|---|---|
| `sentinelxai/` | kod aplikacji (pobieranie danych, EDA, przygotowanie danych, …) |
| `notebooks/` | notebooki z kolejnymi etapami (wyniki zapisane w plikach) |
| `results/` | wykresy i tabele używane w sprawozdaniu |
| `Dokumentacja/` | sprawozdanie i prezentacja zespołu |
| `Projekt_Instrukcje/` | wymagania i materiały od prowadzącego |
| `data/` | dane (pobierane skryptem, nie ma ich w repozytorium) |
| `models/` | wytrenowane modele (odtwarzane skryptem, nie ma ich w repozytorium) |

## Uruchomienie

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m sentinelxai.download  # pobiera Wednesday-workingHours.pcap_ISCX.csv (~225 MB) do data/raw/
python -m sentinelxai.data      # czyszczenie + podział 70/30 -> data/processed/train.parquet, test.parquet
python -m sentinelxai.model     # model bazowy (Random Forest) -> models/rf_baseline.joblib, results/model/
python -m sentinelxai.explain   # ważność cech (MDI, permutacyjna, grupy cech), eksperymenty XAI -> results/xai/ (~6 min)
```

Zbiór pochodzi z Kaggle ([chethuhn/network-intrusion-dataset](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset),
licencja CC0) – jest publiczny, więc logowanie do Kaggle nie jest potrzebne.

## Etapy

| Nr | Etap | Notebook / moduł |
|---|---|---|
| 2 | Pobranie danych i analiza eksploracyjna (EDA) | `notebooks/01_eda.ipynb`, `sentinelxai/eda.py` |
| 3 | Przygotowanie danych: czyszczenie, podział train/test | `notebooks/02_preprocessing.ipynb`, `sentinelxai/data.py` |
| 4 | Model bazowy: las losowy (Random Forest) | `notebooks/03_model.ipynb`, `sentinelxai/model.py` |
| 5 | Ważność cech i interpretacja decyzji modelu (XAI) | `notebooks/04_xai.ipynb`, `sentinelxai/explain.py` |

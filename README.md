# SentinelXAI – wyjaśnialna detekcja ataku DoS Hulk

Projekt z przedmiotu **Metody Sztucznej Inteligencji w Cyberbezpieczeństwie** (Politechnika Krakowska, WIiT, 2026/2027).  
Zespół **Cyber Sentinels**: Jan Wojnicki (kierownik), Adrian Sajdak, Wiktor Zmiendak.

Temat alternatywny nr 3 – *Wyjaśnialność modeli (XAI)*, **scenariusz 1**: wykrywanie ataku `DoS Hulk` w ruchu sieciowym TCP/IP (zbiór `CIC-IDS2017`) klasyfikatorem Random Forest wraz z analizą ważności cech (MDI, ważność permutacyjna, grupy skorelowanych cech), strojeniem, 5-krotną walidacją krzyżową oraz testem generalizacji na inne warianty DoS.

## Najważniejsze wyniki

- **Dane po czyszczeniu:** 588 726 przepływów, 67 cech (`float32`, 158 MB zamiast 443 MB), podział 70/30 ze stratyfikacją (`train`: 412 108, `test`: 176 618), **0 wspólnych wierszy** między zbiorami.
- **Model bazowy (67 cech, domyślne parametry):** 5-krotna CV F1 = `0,99921 ± 0,00016`, test F1 = `0,99916` (87 błędów: 36 FP, 51 FN).
- **Model po strojeniu GridSearchCV (67 cech, `min_samples_split=5`):** 5-krotna CV F1 = `0,99934 ± 0,00011`, test F1 = `0,99935` (67 błędów: 32 FP, 35 FN).
- **Model finalny (RF – top 20 niezależnych cech, po 1 z grupy XAI):** 5-krotna CV F1 = **`0,99965 ± 0,00008`**, test Accuracy = **`0,99984`**, Precision = **`0,99969`**, Recall = **`0,99975`**, F1 = **`0,99972`**, ROC-AUC = **`0,99999`** (**29 błędów**: 16 FP, 13 FN – trzykrotnie mniej niż model bazowy; rozmiar `1,30 MB`, przepustowość `> 610 tys. przepływów/s`).
- **Wnioski XAI i generalizacja:** 47 z 67 cech tworzy 13 grup silnie skorelowanych (|r| ≥ 0,9); grupowa permutacja wykazała dominację rozmiaru odpowiedzi serwera (`ΔF1 = 0,54`), lecz model bez portu 80 i wszystkich 12 cech odpowiedzi nadal osiąga F1 = `0,9984` (rytm IAT / Keep-Alive). Na innych wariantach DoS z pliku `Wednesday` wykrywalność wynosi `49,5%` dla `DoS GoldenEye` (`1,1%` bez portu i cech odpowiedzi) oraz `< 0,1%` dla `DoS slowloris` i `DoS Slowhttptest`.

## Struktura repozytorium

| Ścieżka | Zawartość |
|---|---|
| `sentinelxai/` | pakiet aplikacji (`config.py`, `download.py`, `eda.py`, `data.py`, `model.py`, `explain.py`, `evaluate.py`) |
| `notebooks/` | notebooki z kolejnymi etapami (`01_eda.ipynb` – `05_evaluation.ipynb`, z zapisanymi wynikami) |
| `SentinelXAI.ipynb` | zbiorczy notebook demonstracyjny do szybkiego pokazu kodu na żywo |
| `results/` | wykresy i tabele z etapów `eda/`, `preprocessing/`, `model/`, `xai/` i `evaluation/` |
| `Dokumentacja/` | sprawozdanie końcowe (`Sprawozdanie_CyberSentinels.docx`), prezentacja na obronę (`Prezentacja_obrona_CyberSentinels.pptx`) oraz karta zespołu (`Prezentacja_zespolu_CyberSentinels.docx`) |
| `Projekt_Instrukcje/` | wymagania, szablony i materiały od prowadzącego |
| `data/` | dane surowe i przetworzone (pobierane skryptem, poza repozytorium) |
| `models/` | wytrenowane modele `.joblib` (odtwarzane skryptami, poza repozytorium) |

## Uruchomienie od zera

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m sentinelxai.download    # pobiera Wednesday-workingHours.pcap_ISCX.csv (~225 MB) do data/raw/
python -m sentinelxai.data        # czyszczenie + podział 70/30 -> data/processed/train.parquet, test.parquet
python -m sentinelxai.model       # model bazowy (Random Forest) -> models/rf_baseline.joblib, results/model/
python -m sentinelxai.explain     # ważność cech (MDI, permutacyjna, grupy cech), eksperymenty XAI -> results/xai/
python -m sentinelxai.evaluate    # GridSearchCV, 5-krotna CV, macierze pomyłek, inne DoS -> results/evaluation/, models/rf_final.joblib
```

Do demonstracji na żywo wystarczy uruchomić `SentinelXAI.ipynb` (korzysta z przygotowanych plików w `data/processed/`, `models/` i `results/`, wykonuje się w kilka sekund).

Zbiór pochodzi z Kaggle ([chethuhn/network-intrusion-dataset](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset), licencja CC0) – jest publiczny, więc logowanie do Kaggle nie jest potrzebne.

## Etapy projektu

| Nr | Etap | Notebook / moduł | Odpowiedzialny |
|---|---|---|---|
| 2 | Pobranie danych i analiza eksploracyjna (EDA) | `notebooks/01_eda.ipynb`, `sentinelxai/eda.py` | Wiktor Zmiendak |
| 3 | Przygotowanie danych: czyszczenie, podział train/test | `notebooks/02_preprocessing.ipynb`, `sentinelxai/data.py` | Jan Wojnicki |
| 4 | Model bazowy: las losowy (Random Forest) | `notebooks/03_model.ipynb`, `sentinelxai/model.py` | Adrian Sajdak |
| 5 | Ważność cech i interpretacja decyzji modelu (XAI) | `notebooks/04_xai.ipynb`, `sentinelxai/explain.py` | Wiktor Zmiendak |
| 6 | Testy, strojenie hiperparametrów, CV i macierze pomyłek | `notebooks/05_evaluation.ipynb`, `sentinelxai/evaluate.py` | Jan Wojnicki |
| 7 | Sprawozdanie końcowe i prezentacja na obronę | `Dokumentacja/Sprawozdanie_CyberSentinels.docx`, `Dokumentacja/Prezentacja_obrona_CyberSentinels.pptx` | Adrian Sajdak |
| 8 | Demonstracja kodu na żywo i dopracowanie wizualizacji | `SentinelXAI.ipynb` | Wiktor Zmiendak |

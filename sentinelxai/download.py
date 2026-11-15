"""Pobieranie pliku CIC-IDS2017 z Kaggle (kagglehub, bez logowania - zbior jest publiczny).

Uzycie:  python -m sentinelxai.download            # plik Wednesday (DoS Hulk)
         python -m sentinelxai.download --file Tuesday-WorkingHours.pcap_ISCX.csv
"""
import argparse
from pathlib import Path

import kagglehub

from sentinelxai.config import KAGGLE_DATASET, RAW_DIR, WEDNESDAY_FILE


def download(file_name: str = WEDNESDAY_FILE, force: bool = False) -> Path:
    target = RAW_DIR / file_name
    if target.exists() and not force:
        print(f"Plik juz jest: {target}")
        return target
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    kagglehub.dataset_download(KAGGLE_DATASET, path=file_name, force_download=force,
                               output_dir=str(RAW_DIR))
    print(f"Zapisano {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default=WEDNESDAY_FILE, help="nazwa pliku CSV ze zbioru")
    parser.add_argument("--force", action="store_true", help="pobierz ponownie")
    args = parser.parse_args()
    download(args.file, args.force)

"""Wspolne sciezki i stale projektu."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

KAGGLE_DATASET = "chethuhn/network-intrusion-dataset"
WEDNESDAY_FILE = "Wednesday-workingHours.pcap_ISCX.csv"

LABEL_COL = "Label"
BENIGN = "BENIGN"
ATTACK = "DoS Hulk"

RANDOM_STATE = 42

"""Shared paths and settings for the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"          # bronze: data exactly as received
CLEAN = DATA / "clean"      # silver: cleaned, typed, deduplicated
GOLD = DATA / "gold"        # gold: aggregates + ML features
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

USER_AGENT = "UA-JobMarket-StudentProject/0.1 (educational research; low request rate)"
DOU_DELAY = 1.0  # seconds between requests

HF_DATASETS = {
    "djinni_en": "lang-uk/recruitment-dataset-job-descriptions-english",
    "djinni_uk": "lang-uk/recruitment-dataset-job-descriptions-ukrainian",
}

for p in (RAW, CLEAN, GOLD, MODELS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)

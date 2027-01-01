"""Shared paths and settings. Regions live in quantagri/quantagri_commodity_config.py."""
from pathlib import Path

ROOT       = Path(__file__).parent.parent
DATA_DIR   = ROOT / "data"
ENGINE_DIR = ROOT / "quantagri"
SIG_DIR    = DATA_DIR / "signals"
NEWS_DIR   = DATA_DIR / "newsletter"
POD_DIR    = DATA_DIR / "podcast"

for d in (SIG_DIR, NEWS_DIR, POD_DIR):
    d.mkdir(parents=True, exist_ok=True)

OLLAMA_ENDPOINT = "https://ollama.com/api/chat"
DEFAULT_MODEL   = "qwen2.5:7b"

COMMODITIES = ["Soybeans", "Corn", "Wheat", "Sugar", "Cotton"]

# ETFs tracked in the newsletter
ETFS = ["CORN", "SOYB", "WEAT", "CANE", "TAGS", "DBA"]

"""Download and cache the UCI incident event log (dataset 498)."""

import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
CACHE_CSV = RAW_DIR / "incident_event_log.csv"
META_JSON = RAW_DIR / "dataset_metadata.json"

# Official UCI download for dataset 498. ucimlrepo cannot import this one
# (it is an event log, not a features/targets table), so we grab the zip.
ZIP_URL = ("https://archive.ics.uci.edu/static/public/498/"
           "incident+management+process+enriched+event+log.zip")

METADATA = {
    "name": "Incident management process enriched event log",
    "dataset_id": 498,
    "url": "https://archive.ics.uci.edu/dataset/498",
    "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "license_url": "https://creativecommons.org/licenses/by/4.0/legalcode",
    "doi": "10.24432/C57S4H",
    "citation": ("Amaral, C., Fantinato, M., & Peres, S. (2018). Incident "
                 "management process enriched event log [Dataset]. UCI Machine "
                 "Learning Repository. https://doi.org/10.24432/C57S4H"),
    "num_instances": "141712 events (24918 incidents)",
    "note": "Textual-information attributes were left out of the log (all codes).",
}


def load_event_log():
    """Return the full event log as strings. Downloads and caches on first use."""
    if not CACHE_CSV.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        raw = urlopen(ZIP_URL, timeout=120).read()
        zf = zipfile.ZipFile(io.BytesIO(raw))
        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        df = pd.read_csv(zf.open(csv_name))
        df.to_csv(CACHE_CSV, index=False)
        META_JSON.write_text(json.dumps(METADATA, indent=2))
    return pd.read_csv(CACHE_CSV, dtype=str, keep_default_na=True)


def load_metadata():
    if META_JSON.exists():
        return json.loads(META_JSON.read_text())
    return METADATA


if __name__ == "__main__":
    df = load_event_log()
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns")

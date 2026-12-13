"""Project-wide settings. Keep this small and readable."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load a local .env if present (holds GROQ_API_KEY). It is gitignored.
load_dotenv()

# Repo-relative paths. The working-dir path has a space in it, so we always
# build paths from here instead of hard-coding strings.
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
INDEX_DIR = ROOT / "data" / "index"
DB_PATH = OUTPUTS / "runs.db"

for d in (DATA_PROCESSED, OUTPUTS, FIGURES, TABLES, INDEX_DIR):
    d.mkdir(parents=True, exist_ok=True)

# One setting picks the LLM backend: "standin", "groq", "ollama", or "gemini".
# Default to groq (the user's choice); it falls back to the offline stand-in
# automatically if no API key is set, so everything still runs without a key.
LLM_BACKEND = os.getenv("LLM_BACKEND", "groq")

# Model names per backend (free tiers / local).
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# Reproducibility.
SEED = 42

# Retrieval / agent knobs.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 10
# Only show the LLM the top few neighbors to keep the prompt small (retrieval and
# group stats still use all TOP_K internally).
LLM_PROMPT_NEIGHBORS = 5
# Kept low (3) so a throttled free-tier run stays feasible.
MAX_TOOL_STEPS = 3
# A match is "weak" if the best neighbor similarity is below this.
WEAK_MATCH_SIM = 0.45

# Groq free tier for gpt-oss-20b is ~8,000 tokens/minute. When --paced is on we
# keep usage under this headroom in a rolling 60-second window.
TPM_LIMIT = 8000
TPM_HEADROOM = 7000
# Default escalation threshold (tuned on a validation slice later).
DEFAULT_CONFIDENCE_THRESHOLD = 0.5

# Intake feature columns (known at ticket creation). From the Step 0 report.
INTAKE_FEATURES = [
    "category", "subcategory", "u_symptom", "priority", "impact",
    "urgency", "contact_type", "location", "notify",
]
# caller_id is intake-known but very high cardinality, so we keep it only for
# the retrieval string, not for the one-hot sklearn model.
RETRIEVAL_FEATURES = INTAKE_FEATURES + ["caller_id"]

TARGET = "assignment_group"          # final/closing group = ground truth
INTAKE_GROUP = "intake_group"        # group at the first event

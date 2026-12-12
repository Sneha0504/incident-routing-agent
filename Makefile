# Incident Routing Agent
# The repo path has a space in it, so we rely on relative paths (make runs in
# the project directory) and quote anything that could still be split.

PY := ./.venv/bin/python
PIP := ./.venv/bin/pip
STREAMLIT := ./.venv/bin/streamlit

.PHONY: setup prep baseline index tune eval impact test dashboard smoke all clean

setup:
	python3 -m venv .venv
	"$(PIP)" install --upgrade pip
	"$(PIP)" install -r requirements.txt

prep:
	"$(PY)" scripts/prep.py

baseline:
	"$(PY)" scripts/run_baselines.py

index:
	"$(PY)" scripts/build_index.py

tune:
	"$(PY)" scripts/tune_threshold.py

# Headline agent-vs-baseline table. Uses Groq when GROQ_API_KEY is set in .env,
# otherwise the offline stand-in. This is the command to run after adding the key.
eval:
	"$(PY)" scripts/evaluate.py

impact:
	"$(PY)" scripts/impact.py

smoke:
	"$(PY)" scripts/smoke.py

test:
	"$(PY)" -m pytest tests/ -q

dashboard:
	"$(STREAMLIT)" run app/streamlit_app.py

# Everything that does not need an API key, in order.
all: prep baseline index tune eval impact test

clean:
	rm -rf data/processed data/index outputs/runs.db outputs/tables

"""Regression test: the agent's test accuracy must not drop below the recorded
baseline. It runs the offline stand-in backend so it needs no API key.

If the prepared data / index are missing, the test skips with a hint to run
`make all` first.
"""

import json
import os
import pathlib
import sys

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from incident_routing import agent, config, llm_backend, retrieval, tools  # noqa: E402

TOLERANCE = 0.01


def artifacts_ready():
    return ((config.DATA_PROCESSED / "test.parquet").exists()
            and (config.INDEX_DIR / "history.faiss").exists()
            and (config.TABLES / "regression_baseline.json").exists()
            and (config.TABLES / "threshold_tuning.json").exists())


def tuned_threshold():
    return json.load(open(config.TABLES / "threshold_tuning.json"))["chosen_threshold"]


def eval_sample_size():
    return int(os.getenv("EVAL_SAMPLE", "300"))


@pytest.mark.skipif(not artifacts_ready(),
                    reason="run `make all` first to build data/index/baseline")
def test_agent_not_below_recorded_baseline():
    recorded = json.load(open(config.TABLES / "regression_baseline.json"))
    floor = recorded["standin"]["agent_self_accuracy_on_answered"] - TOLERANCE
    threshold = tuned_threshold()

    test = pd.read_parquet(config.DATA_PROCESSED / "test.parquet")
    sample = test.sample(eval_sample_size(), random_state=config.SEED)

    history = pd.read_parquet(config.DATA_PROCESSED / "history.parquet")
    retriever = retrieval.Retriever(name="history")
    toolbox = tools.ToolBox(retriever, history)
    backend = llm_backend.StandinBackend()

    correct = answered = 0
    for _, row in sample.iterrows():
        res = agent.route_incident(row, toolbox, backend, threshold=threshold)
        if not res["escalated"]:
            answered += 1
            if res["chosen_group"] == row[config.TARGET]:
                correct += 1
    acc = correct / answered if answered else 0.0
    assert acc >= floor, f"accuracy {acc:.3f} dropped below floor {floor:.3f}"


@pytest.mark.skipif(not artifacts_ready(), reason="needs built index")
def test_standin_is_deterministic():
    test = pd.read_parquet(config.DATA_PROCESSED / "test.parquet")
    row = test.iloc[0]
    history = pd.read_parquet(config.DATA_PROCESSED / "history.parquet")
    toolbox = tools.ToolBox(retrieval.Retriever(name="history"), history)
    backend = llm_backend.StandinBackend()
    r1 = agent.route_incident(row, toolbox, backend, threshold=0.6)
    r2 = agent.route_incident(row, toolbox, backend, threshold=0.6)
    assert r1["chosen_group"] == r2["chosen_group"]
    assert r1["escalated"] == r2["escalated"]

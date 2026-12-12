"""Exercise the LLM tool-calling path without any network, using a fake backend
that returns scripted tool calls. This checks the agent loop wiring: run a data
tool, feed the result back, then finish with propose_route.
"""

import json
import pathlib
import sys
import types

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from incident_routing import agent, config, retrieval, tools  # noqa: E402


def _tool_call(call_id, name, args):
    fn = types.SimpleNamespace(name=name, arguments=json.dumps(args))
    return types.SimpleNamespace(id=call_id, function=fn)


class FakeMessage:
    def __init__(self, tool_calls=None, content=""):
        self.tool_calls = tool_calls
        self.content = content


class FakeBackend:
    """Returns a scripted message each time chat() is called."""
    name = "fake"
    model = "fake-model"
    supports_tools = True

    def __init__(self, scripted):
        self.scripted = scripted
        self.i = 0

    def chat(self, messages, tools):
        msg = self.scripted[self.i]
        self.i += 1
        return msg


def _artifacts_ready():
    return ((config.DATA_PROCESSED / "test.parquet").exists()
            and (config.INDEX_DIR / "history.faiss").exists())


@pytest.mark.skipif(not _artifacts_ready(), reason="run `make all` first")
def test_llm_path_proposes_route():
    test = pd.read_parquet(config.DATA_PROCESSED / "test.parquet")
    history = pd.read_parquet(config.DATA_PROCESSED / "history.parquet")
    row = test.iloc[0]
    toolbox = tools.ToolBox(retrieval.Retriever(name="history"), history)

    # first find similar incidents, then propose a route with high confidence
    scripted = [
        FakeMessage(tool_calls=[_tool_call("c1", "find_similar_incidents", {"k": 10})]),
        FakeMessage(tool_calls=[_tool_call("c2", "propose_route",
                                           {"group": "Group 70",
                                            "reason": "most neighbors",
                                            "confidence": 0.9})]),
    ]
    backend = FakeBackend(scripted)
    res = agent.route_incident(row, toolbox, backend, prompt_version="v2", threshold=0.6)
    assert res["escalated"] is False
    assert res["chosen_group"] == "Group 70"
    assert any(tc["tool"] == "find_similar_incidents" for tc in res["tool_calls"])


@pytest.mark.skipif(not _artifacts_ready(), reason="run `make all` first")
def test_llm_malformed_then_escalates():
    test = pd.read_parquet(config.DATA_PROCESSED / "test.parquet")
    history = pd.read_parquet(config.DATA_PROCESSED / "history.parquet")
    row = test.iloc[0]
    toolbox = tools.ToolBox(retrieval.Retriever(name="history"), history)

    # a tool call with broken JSON arguments -> retry once -> then broken again
    bad = types.SimpleNamespace(
        id="b1", function=types.SimpleNamespace(name="propose_route",
                                                arguments="{not json"))
    scripted = [FakeMessage(tool_calls=[bad]), FakeMessage(tool_calls=[bad])]
    backend = FakeBackend(scripted)
    res = agent.route_incident(row, toolbox, backend, threshold=0.6)
    assert res["escalated"] is True

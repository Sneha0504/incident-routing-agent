"""Quick end-to-end smoke test: route 5 test tickets with the active backend
(falls back to the stand-in without a key) and print the decisions.

Proves the whole chain works: prepare -> index -> retrieve -> agent -> decision.
"""

import _bootstrap  # noqa: F401
import pandas as pd

from incident_routing import agent, config, llm_backend, retrieval, tools


def main():
    test = pd.read_parquet(config.DATA_PROCESSED / "test.parquet")
    history = pd.read_parquet(config.DATA_PROCESSED / "history.parquet")
    toolbox = tools.ToolBox(retrieval.Retriever(name="history"), history)
    backend = llm_backend.get_backend()
    print(f"backend: {backend.name} ({backend.model})\n")

    for _, row in test.head(5).iterrows():
        res = agent.route_incident(row, toolbox, backend, threshold=0.6)
        decision = "ESCALATE" if res["escalated"] else f"route -> {res['chosen_group']}"
        print(f"{row['number']}: {decision} "
              f"(conf {res['confidence']:.2f}, true {row[config.TARGET]}, "
              f"{res['latency_s']}s)")
        print(f"    reason: {res['reason']}")


if __name__ == "__main__":
    main()

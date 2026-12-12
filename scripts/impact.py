"""Step 8: estimate the agent's net effect on reassignments and SLA misses.

The agent both helps and harms:
- HELP: tickets it self-answers correctly that were misrouted at intake. Routing
  these right on the first try avoids reassignments (and maybe SLA misses).
- HARM: tickets it self-answers WRONG that intake had routed correctly. The agent
  breaks these, which would add reassignments.

A one-sided "look how many we fixed" number is misleading, so we report help, harm,
and the NET. Runs on the full test set with the stand-in decision rule.

Assumptions (so they can be challenged):
- A helped ticket avoids its recorded reassignments; if it originally missed SLA we
  count that as saved (optimistic upper bound -- routing is not the only cause).
- A harmed ticket adds 1 reassignment (it now has to be moved to the right group).
"""

import json

import _bootstrap  # noqa: F401
import pandas as pd

from incident_routing import config, retrieval
from tune_threshold import decide  # same decision rule as the stand-in agent


def main():
    test = pd.read_parquet(config.DATA_PROCESSED / "test.parquet").reset_index(drop=True)
    retriever = retrieval.Retriever(name="history")
    threshold = json.load(open(config.TABLES / "threshold_tuning.json"))["chosen_threshold"]
    neighbors = retriever.query_batch(test)

    self_answered = helped = harmed = 0
    reassigns_avoided = 0
    sla_misses_avoided = 0
    reassigns_added = 0

    for i in range(len(test)):
        row = test.iloc[i]
        group, escalate = decide(neighbors[i], threshold)
        if escalate:
            continue
        self_answered += 1
        true_group = row[config.TARGET]
        intake_group = row[config.INTAKE_GROUP]
        agent_right = group == true_group
        intake_known = pd.notna(intake_group)
        intake_right = intake_known and intake_group == true_group
        intake_wrong = intake_known and intake_group != true_group

        if agent_right and intake_wrong:
            helped += 1
            rc = row["reassignment_count"]
            reassigns_avoided += int(rc) if pd.notna(rc) else 0
            if str(row["made_sla"]) == "False":
                sla_misses_avoided += 1
        elif not agent_right and intake_right:
            harmed += 1
            reassigns_added += 1  # assumption: 1 extra move to fix it

    out = {
        "threshold": threshold,
        "test_incidents": int(len(test)),
        "self_answered": int(self_answered),
        "helped_tickets": int(helped),
        "harmed_tickets": int(harmed),
        "net_tickets_improved": int(helped - harmed),
        "reassignments_avoided": int(reassigns_avoided),
        "reassignments_added": int(reassigns_added),
        "net_reassignments_avoided": int(reassigns_avoided - reassigns_added),
        "sla_misses_avoided_upper_bound": int(sla_misses_avoided),
    }
    with open(config.TABLES / "impact.json", "w") as f:
        json.dump(out, f, indent=2)

    print("Impact estimate (full test set, stand-in decision rule):")
    for k, v in out.items():
        print(f"  {k}: {v}")
    verdict = "NET POSITIVE" if out["net_tickets_improved"] > 0 else "NET NEGATIVE"
    print(f"  --> {verdict} at threshold {threshold}")
    print(f"saved -> {config.TABLES / 'impact.json'}")


if __name__ == "__main__":
    main()

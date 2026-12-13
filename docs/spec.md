# Incident Routing Agent - one-page spec

## Scope
Pick the right support group for an IT incident at the moment it is created, using
similar past incidents. Compare an LLM agent against two baselines (the original
intake routing and a simple scikit-learn model). The goal is fewer reassignments
and fewer SLA misses, with low-confidence cases sent to a human.

Data: UCI "Incident management process enriched event log" (dataset 498), a
ServiceNow log of 141,712 events / 24,918 incidents. All fields are anonymized
codes; there is no free ticket text, so the agent routes on structured fields
only.

## What the agent sees
Only what is known at intake (the first event of an incident): category,
subcategory, symptom, priority, impact, urgency, contact type, location, caller,
notify. It never sees post-intake fields (reassignment_count, resolved_at,
closed_at, incident_state, made_sla, etc.).

## Tools
- `find_similar_incidents` - top-10 most similar past incidents and their final
  resolving groups (sentence-transformers + FAISS).
- `get_group_history` - resolution count and SLA rate for a group / category.
- `propose_route` - commit to a group with a reason and a confidence.
- `escalate_to_human` - hand off when unsure.

## Guardrails
- At most 3 tool steps per ticket (kept low so a throttled free-tier run stays
  feasible).
- A malformed tool call is retried once, then the ticket is escalated.
- Escalate when confidence is below the tuned threshold, the top retrieved groups
  tie, or the best similarity is weak.
- Retrieval only ever uses history incidents (older than the test set); test
  incidents are never used for retrieval or tuning.
- The threshold is tuned on a validation slice of history, never on the test set.

## Success measures
- Top-1 routing accuracy vs the final resolving group.
- Compared with the original intake routing accuracy and the scikit-learn model.
- Share of tickets escalated to a human.
- Accuracy on the tickets the agent routed itself.
- Latency per ticket.
- A pytest regression test fails if accuracy drops below the recorded baseline.

## Shadow-mode rollout plan
1. Run the agent in parallel with human dispatchers. It logs a suggested group
   and confidence for every ticket but does not change routing.
2. Each week, compare the agent's suggestion with where the ticket actually got
   resolved; review the failure page and the escalated queue.
3. Once self-answered accuracy clearly beats intake routing and escalations look
   sensible, auto-apply only high-confidence routes and keep escalating the rest.
4. Keep a human in the loop for low-confidence tickets indefinitely; keep logging
   everything to SQLite for audit.

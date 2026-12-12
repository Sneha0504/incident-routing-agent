# Incident Routing Agent

Build a project called "Incident Routing Agent" in Python and publish it to GitHub with a clear README.

**Background:** In an IT incident log, tickets that get passed between support groups miss their SLA far more often than tickets routed correctly the first time. This project tests whether an LLM agent, using similar past incidents, can pick the right support group at intake, and whether it beats a plain machine learning baseline.

**Cost rule:** the whole project must run at zero cost. Use only free data, free libraries, and a free LLM backend. Report which model and version were used, and note how a stronger model might change the results.

**Data:** the UCI "Incident management process enriched event log" (dataset id 498, 141,712 events, 24,918 incidents, a ServiceNow log). Download it from archive.ics.uci.edu/dataset/498 or load it with ucimlrepo. Check the license on the page and state it in the README.

## Step 0, inspect first and report before building
- Print every column with 5 sample values and the missing rate.
- State clearly whether any column holds real free text (ticket descriptions) or whether all text fields are anonymized codes. If it is all codes, build the agent on structured fields (category, subcategory, priority, impact, urgency, contact type, location, and similar) and say so in the README. Do not pretend the agent reads text it does not have.

## Build
1. **Prepare the data:** collapse the event log into one row per incident. Intake features must come only from the first event of each incident (what is known at ticket creation). Ground truth is the assignment group at the final closing event. Intake group is the group at the first event. Exclude cancelled and incomplete incidents and log the reason for each exclusion. Split by time: oldest 80% of incidents are history, the newest 20% are the test set. Never use test incidents for retrieval or tuning. Guard against leakage (do not use reassignment_count, closed_at, resolved_at, or anything known only after intake).
2. **Define success before building:** top-1 routing accuracy against the final resolving group, compared with the original intake routing accuracy, plus the share of tickets sent to a human and the accuracy on the tickets the agent answered itself.
3. **Baselines:** (a) the original intake routing, (b) a scikit-learn model (logistic regression or gradient boosting) on the same intake features.
4. **Retrieval:** embed each historical incident's intake features as a short text string with sentence-transformers and index with FAISS or Chroma. For a new ticket, retrieve the 10 most similar past incidents and the groups that finally resolved them.
5. **Agent with tool calling.** Use a free, swappable LLM backend: default to a local model through Ollama (Llama 3.1 8B or Qwen 2.5 7B, whichever supports tool calling on my machine), and write a thin wrapper so a free API tier (such as Gemini or Groq) can be switched in through one config setting. Tools: find_similar_incidents, get_group_history (resolution stats for a group and category), propose_route, and escalate_to_human. The agent reasons over retrieved incidents, picks a group, gives a short reason, and reports a confidence. If the model returns malformed tool calls, retry once, then escalate to a human. Limit to 5 tool steps. Add a fallback when retrieval returns weak matches.
6. **Human checkpoint:** if confidence is below a threshold or the top retrieved groups disagree, escalate to a human with the evidence attached. Tune the threshold on a validation slice of the history, never on the test set. Report accuracy at several thresholds.
7. **Evaluation:** run the test set and compare the agent, the scikit-learn baseline, and the original intake routing in one table. Compare at least two prompt versions. Add a pytest regression test that fails if test accuracy drops below the recorded baseline. Report latency per ticket. If the full test set is too slow on a local model, run a fixed random sample of at least 300 test incidents and say so.
8. **Impact estimate:** using the data, estimate how many reassignments and SLA misses would have been avoided if the agent's correct routes had been used at intake. State the assumptions clearly.
9. **Observability:** log every run to SQLite (incident id, retrieved incidents, tool calls, chosen group, confidence, escalated or not, latency). Build a Streamlit app showing a ticket, the agent's route and reasoning, the escalated queue, and a failure review page.
10. **One-page spec** in the repo (scope, tools, guardrails, success measures, and a short plan to run the agent in shadow mode beside human dispatchers before trusting it).

## Rules
- Report only measured results, including cases where the agent loses to the baseline, and explain why.
- Use plain wording in the README.
- Do not mention any employer or job posting.
- Include a short "limitations" section.
- No Claude watermark anywhere; author as the user.

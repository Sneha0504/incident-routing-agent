# Incident Routing Agent

When an IT ticket is sent to the wrong support group at intake, it gets passed
around and is more likely to miss its SLA. This project tests whether an LLM
agent, using similar past incidents, can pick the right group at the moment a
ticket is created, and whether it beats a plain machine-learning baseline.

Everything runs at zero cost: free data, free libraries, and a free LLM backend
(Groq's free tier by default, with a local Ollama / Gemini switch and an offline
stand-in so the whole thing runs without any key).

## Important finding: there is no free text in this data

The dataset is anonymized. Every "descriptive" field is a code, not words:
`category` is `Category 40`, the resolving group is `Group 70`, the caller is
`Caller 2403`, and so on. The UCI page confirms it ("textual-information
attributes were left out of the log"). So **the agent does not read ticket
descriptions, because there are none.** It routes on the structured intake fields
only, and the retrieval step embeds a short joined string of those codes, not real
narrative. We do not pretend otherwise.

## Data

- UCI "Incident management process enriched event log", dataset id 498
  (https://archive.ics.uci.edu/dataset/498). A ServiceNow incident log.
- 141,712 events, 24,918 incidents, 36 columns.
- License: **Creative Commons Attribution 4.0 International (CC BY 4.0)**
  (https://creativecommons.org/licenses/by/4.0/legalcode).
- Citation: Amaral, C., Fantinato, M., & Peres, S. (2018). *Incident management
  process enriched event log* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C57S4H

Note: `ucimlrepo.fetch_ucirepo(id=498)` does not support importing this dataset
(it is an event log), so the loader downloads the official CSV zip from
archive.ics.uci.edu and caches it under `data/raw/`.

## How it works

1. **Prepare** (`scripts/prep.py`) - collapse the event log to one row per
   incident. Intake features come only from the first event. Ground truth is the
   assignment group at the final closing event. We drop incidents with no final
   group and log every exclusion to `outputs/exclusions_log.csv`. We split by open
   time: oldest 80% of incidents are history, newest 20% are the test set.
2. **Baselines** (`scripts/run_baselines.py`) - (a) the original intake routing,
   (b) a scikit-learn logistic-regression model on one-hot intake features.
3. **Retrieval** (`scripts/build_index.py`) - embed each history incident's intake
   code-string with `all-MiniLM-L6-v2` and index with FAISS. For a new ticket,
   retrieve the 10 most similar past incidents and their final groups.
4. **Agent** (`src/incident_routing/agent.py`) - with a real backend the agent
   uses tool calling (`find_similar_incidents`, `get_group_history`,
   `propose_route`, `escalate_to_human`), reasons over the neighbors, picks a
   group, and reports a confidence. Malformed tool call -> retry once -> escalate.
   Max 3 tool steps (kept low so a throttled free-tier run stays feasible). Weak
   retrieval matches fall back to escalation.
5. **Human checkpoint** (`scripts/tune_threshold.py`) - escalate when confidence
   is below a threshold or the top retrieved groups tie. The threshold is tuned on
   a validation slice of history, never on the test set.
6. **Evaluate** (`scripts/evaluate.py`) - compare the agent, the sklearn model,
   and intake routing on the test set, across two prompt versions, with latency.
7. **Impact** (`scripts/impact.py`) - estimate reassignments and SLA misses
   avoided.
8. **Observability** - every decision is logged to SQLite (`outputs/runs.db`); a
   Streamlit app shows tickets, routes, the escalated queue, and a failure page.

## Success metrics (defined before results)

- Top-1 routing accuracy against the final resolving group.
- Compared with the original intake routing accuracy and the sklearn model.
- Share of tickets escalated to a human.
- Accuracy on the tickets the agent routed itself.
- Latency per ticket, and a pytest that fails if accuracy drops below baseline.

## Results

### Data prep
- Usable incidents: **22,761** (excluded **2,157** with no final group).
- History: **18,208** (opened 2016-02-29 .. 2016-05-12).
- Test: **4,553** (opened 2016-05-12 .. 2017-02-16).

### Baselines (full test set)
| Baseline | Accuracy |
|---|---|
| (a) original intake routing | **0.676** |
| (b) scikit-learn logistic regression | **0.656** |

The sklearn model is a touch *below* the original intake routing here. With only
coarse codes and ~75 possible groups, a one-hot logistic model does not add much
over the group the dispatcher already picked.

### Retrieval sanity
Majority group among the top-10 retrieved history neighbors matches the true group
**61.8%** of the time (500 sampled test incidents). Retrieval alone is weaker than
intake routing (67.6%), which is already a warning sign that voting over similar
past tickets does not add much on top of what the dispatcher picked.

### Threshold tuning (validation slice of history, 3,642 incidents)
| Threshold | Escalation rate | Answered share | Self-answered accuracy |
|---|---|---|---|
| 0.3 | 0.10 | 0.90 | 0.589 |
| 0.4 | 0.18 | 0.82 | 0.610 |
| 0.5 | 0.32 | 0.68 | 0.663 |
| **0.6** | **0.46** | **0.54** | **0.707** |
| 0.7 | 0.58 | 0.42 | 0.741 |

Chosen threshold: **0.6** (best self-answered accuracy while still answering at
least half the tickets).

### Headline: the agent does NOT beat the original intake routing

Evaluated on a fixed random sample of **300** test incidents (seed 42), threshold
0.6. These are **STAND-IN** numbers (offline deterministic backend); they prove the
pipeline end to end without an API key. Both prompt versions are identical here
because the stand-in ignores the prompt. The real Groq run (below) tells the same story.

**Primary metric - forced top-1 accuracy over every ticket** (each method must
route all 300, no escalation):

| Method | Forced top-1 (all tickets) |
|---|---|
| intake routing | **0.693** |
| sklearn (logreg) | 0.673 |
| agent (neighbor majority) | **0.637** |

The agent is the *worst* of the three when it has to answer everything.

**Fair comparison on the agent's answered subset.** The agent only self-answers
171 of the 300 tickets (it escalates the other 43%). It is wrong to compare the
agent's accuracy on those 171 against baselines measured on all 300, so here all
three methods are scored on the **same 171 tickets the agent answered**:

| Method | Accuracy on the same 171 answered tickets |
|---|---|
| agent | 0.778 |
| intake routing | **0.789** |
| sklearn (logreg) | 0.778 |

Reading it honestly: on this dataset the agent does **not** beat the original
intake routing. On the tickets the agent is confident about, intake routing is
already slightly better (0.789 vs 0.778), and forcing every method to answer all
tickets puts the agent last (0.637 vs 0.693). Escalation filtering - keeping only
the "easy" tickets - helps the baselines just as much as it helps the agent,
because the easy tickets are easy for everyone.

Why: the fields are coarse anonymized codes with no free text, there are ~75
possible groups, and the original intake routing is already decent (67.6% on the
full test set). With only codes to go on, retrieving similar past tickets and
voting does not add information the dispatcher did not already have; it mostly
re-finds the same group and sometimes overrides a correct one. Real ticket text
would likely change this, but it is not in the data.

### Real Groq numbers (measured) - same story, more clearly

These are the real tool-calling agent numbers from Groq, model
**`openai/gpt-oss-20b`**, on a **reduced paced sample of 120** test incidents
(seed 42), prompt v1, threshold 0.6. The free tier is small (about 8,000
tokens/minute, 1,000 requests/day), so the run is paced to stay under the limit
(rolling 60-second window, honoring Retry-After on any 429). Reproduce with:

```
# add GROQ_API_KEY to .env first
python scripts/evaluate.py --sample 120 --prompt v1 --paced
```

**Forced top-1 accuracy over every ticket** (each method routes all 120, no escalation):

| Method | Forced top-1 (all 120 tickets) |
|---|---|
| intake routing | **0.667** |
| sklearn (logreg) | **0.708** |
| agent (real LLM) | 0.550 |

**Fair comparison on the agent's answered subset.** The agent self-answered 70 of
120 (it escalated the other 42%); all three methods are scored on the **same 70
tickets the agent answered**:

| Method | Accuracy on the same 70 answered tickets |
|---|---|
| agent | 0.671 |
| intake routing | **0.729** |
| sklearn (logreg) | **0.786** |

Same conclusion as the stand-in, only sharper: the real LLM agent is **last** on
forced top-1 (0.550 vs 0.667 vs 0.708) and loses to **both** baselines even on the
tickets it chose to answer (0.671 vs intake 0.729 vs sklearn 0.786). With only
anonymized codes to reason over, the LLM does not add information the dispatcher did
not already have. These numbers were measured, not fabricated; they are a 120-ticket
paced sample, so they carry more sampling noise than the 300-ticket stand-in. Mean
wall-clock latency was ~503s/ticket, but that is almost entirely the deliberate
rate-limit pacing (forced sleeps between calls), not the model's own speed.

**Why the agent escalated.** Of the 50 escalations, only **7** were genuine
low-confidence / neighbor-tie escalations; the other **43** were "reached max tool
steps" - the model kept calling tools and never produced a route within its 3
allowed steps, so it defaulted to escalating. In other words most escalations are
the agent running out of steps, not the agent judging itself unsure. Raising
`MAX_TOOL_STEPS` (currently 3) would likely convert many of these into real routes,
which is a config knob worth trying with a larger token budget.

### Impact estimate (full test set) - net is negative

The agent both helps and harms, so a one-sided "look how many we fixed" number
would be misleading. Of the 4,553 test incidents the agent self-answers 2,404:

| | Tickets |
|---|---|
| Helped (agent right, intake was wrong) | 123 |
| Harmed (agent wrong, intake was right) | 142 |
| **Net tickets improved** | **-19 (negative)** |

So at threshold 0.6 the agent breaks slightly more correctly-routed tickets than it
fixes. On raw reassignment counts it looks less bad - helped tickets avoid about
214 reassignments (they were misrouted and bounced around), harmed tickets add an
assumed 142 (one each), for a net of about +72 fewer reassignments and up to 34 SLA
misses avoided - but the ticket-level net is still negative, so this is not a win.

Assumptions: a helped ticket is self-answered, routed to the final resolving group,
and had a different intake group; we credit it with its recorded reassignments
avoided and (optimistic upper bound) count an originally-missed SLA as saved. A
harmed ticket is self-answered wrong where intake was right; we charge it 1 extra
reassignment. Numbers are in `outputs/tables/impact.json`.

## Which model

Default backend is **Groq free tier**, model **`openai/gpt-oss-20b`** (set in
`.env`; Groq retired the older `llama-3.1-8b-instant`). The headline results table
is the offline stand-in; the real Groq run (a 120-ticket paced pass, see above) has
been measured and agrees. A stronger model (e.g. a 70B-class model or a top API model) would likely
pick better among near-tie neighbors and write better reasons, which could raise
self-answered accuracy and/or let us lower the escalation rate - though it still
only has anonymized codes to work with. The backend is one config setting
(`LLM_BACKEND`), so swapping it in is a one-line change.

## Setup and run

```
make setup        # create .venv and install pinned requirements
make all          # prep -> baseline -> index -> tune -> eval -> impact -> test
make dashboard    # open the Streamlit app
```

Without a key, `make all` runs the offline stand-in. Add a Groq key to `.env`
(copy `.env.example`) and re-run `make eval` for the real agent numbers.

## Dashboard

Every routing decision is logged to SQLite (`outputs/runs.db`), and a small
Streamlit app lets you review them. Launch it with:

```
make dashboard          # or: streamlit run app/streamlit_app.py
```

It opens at `http://localhost:8501`. In the sidebar, set **Backend = `groq`** and
**Prompt = `v1`** to see the real tool-calling run (or leave them on `all` to
include the offline stand-in). The runs database is not committed to the repo, so
after cloning you need to run `make eval` once to populate it - the stand-in
backend works with no API key, so you can see the dashboard without a Groq key.

The screenshots below are from the real Groq run (`openai/gpt-oss-20b`, 120-ticket
paced sample).

**Ticket view** - the agent's route for one incident, its confidence and reasoning,
the tools it called, and the similar past incidents it retrieved:

![Ticket view](docs/images/dashboard-ticket-groq.png)

**Escalated queue** - the tickets the agent was not confident enough to route and
sent to a human:

![Escalated queue](docs/images/dashboard-escalated.png)

**Failure review** - the tickets the agent did route itself but got wrong (the cases
worth studying):

![Failure review](docs/images/dashboard-failures.png)

## Limitations

- **Main one: the agent does not beat intake routing on this data.** On the
  stand-in's fair same-subset comparison it loses to intake routing and ties
  sklearn; on the real Groq run it loses to **both** baselines. On forced top-1
  over all tickets it comes last either way. The net impact at threshold 0.6 is
  negative. We report this because it is what the numbers say.
- No free text: the agent routes on coarse anonymized codes, so there is a hard
  ceiling on how well any method can do. Real ticket descriptions would likely
  help a lot and are the obvious next step if this were run on non-anonymized data.
- Retrieval alone is weak (61.8% neighbor-majority); with ~75 groups and only codes,
  voting over similar tickets mostly re-finds what intake already knew.
- The log has **no cancelled incidents** - every incident ends in `Closed` - so the
  "exclude cancelled" step removes nothing; the only exclusion is missing ground
  truth (2,157 incidents).
- A chunk of incidents are already `Resolved` at their first logged event: **1,819
  across all 24,918 incidents**, or **1,739 among the 22,761 usable incidents** we
  score on. For those usable ones the intake group equals the final group **99.4%**
  of the time. This inflates the intake-routing baseline, which makes it an even
  harder bar to clear.
- The impact SLA figure is a one-sided upper bound (correct routing is not the only
  driver of SLA); the reassignment "net +72" depends on the 1-per-harmed-ticket
  assumption, so we lead with the ticket-level net (-19) instead.
- The headline numbers shown are the deterministic stand-in; the real Groq run
  (120 paced tickets, prompt v1) has been measured and agrees - the agent is last
  on forced top-1 (0.550) and loses to both baselines on its answered subset. A
  stronger model might escalate smarter, but it still only has codes to work with.
- The Groq free tier for `openai/gpt-oss-20b` is small (~8,000 tokens/min, 1,000
  requests/day). The real agent run is therefore a reduced, paced sample (120
  tickets, prompt v1) rather than the full 300 x 2, so its numbers carry more
  sampling noise than the stand-in and baseline numbers. The `--paced` flag spaces
  calls out to stay under the limit.
- Two sample sizes appear on purpose: the **stand-in** headline and the baselines
  use a **300**-incident sample (seed 42) for speed, while the **real Groq** run is
  the smaller **120**-ticket paced sample (free-tier limit). They are different row
  sets, not a conflict; baselines were also checked on the full test set.
- The review dashboard defaults to showing **all** logged runs (Groq + both
  stand-in runs = 720 rows). To see only the real agent, set the sidebar
  **Backend = `groq`** and **Prompt = `v1`**; the combined "all" view mixes the
  stand-in rows in and will not match the README's Groq numbers.

## Repo layout

```
src/incident_routing/   data load, prepare, features, baselines, retrieval,
                        llm_backend, tools, agent, db, config
scripts/                prep, run_baselines, build_index, tune_threshold,
                        evaluate, impact, smoke
app/streamlit_app.py    review dashboard
tests/                  pytest regression test
docs/spec.md            one-page spec + shadow-mode plan
outputs/                profiles, tables, exclusions log, runs.db
```

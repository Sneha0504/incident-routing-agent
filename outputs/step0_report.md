# Step 0 — Data Inspection Report

**Dataset:** UCI "Incident management process enriched event log" (id 498), a ServiceNow IT incident log.
**Loaded via:** static UCI zip (`archive.ics.uci.edu/static/public/498/...zip`). `ucimlrepo.fetch_ucirepo(id=498)` does **not** support programmatic import for this dataset (`DatasetNotFoundError` — it is an event log, not a features/targets table), so the archive CSV fallback is the working loader. Raw CSV cached at `data/raw/incident_event_log.csv`; metadata at `data/raw/dataset_metadata.json`.

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org/licenses/by/4.0/legalcode
**Citation / DOI:** Amaral, C., Fantinato, M., & Peres, S. (2018). *Incident management process enriched event log* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57S4H

## Shape
- **141,712 events** (rows) × **36 columns**
- **24,918 unique incidents** (via `number`)
- Events per incident: min 2, median 5, max 58
- `opened_at` range: **2016-02-29 → 2017-02-16** (good for an 80/20 time split by incident open date)

## Text-vs-codes verdict
**NO real free text exists in this dataset.** Every descriptive/"text" field is an anonymized code or an enumerated category. The UCI page confirms it: *"Textual-information attributes were left out of the log."*

Evidence (actual values):
- `category` = `Category 55`, `Category 40`, ... | `subcategory` = `Subcategory 170`, ...
- `assignment_group` = `Group 56`, `Group 70`, ... | `caller_id` = `Caller 2403`, ...
- `u_symptom` = `Symptom 72`, ... | `location` = `Location 143`, ... | `cmdb_ci` = `cmdb_ci 31`, ...
- `priority`/`impact`/`urgency` are ordinal enums: `1 - Critical`, `2 - High`, `3 - Moderate/Medium`, `4 - Low`.
- `contact_type` is the only genuinely human-readable enum: `Phone`, `Email`, `Self service`, `Direct opening`, `IVR`.

**Implication:** the agent and baseline must be built on **structured fields**. The retrieval step will embed a short synthesized text string from these codes (e.g. "category Category 40, priority 2 - High, contact Phone, location Location 143"), not real ticket narrative. This must be stated plainly in the README; do not claim the agent reads ticket descriptions.

## Key fields confirmed
- Incident id: **`number`** (24,918 distinct)
- Ground-truth routing target: **`assignment_group`** at the final (closing) event
- Intake routing (baseline a): **`assignment_group`** at the first event
- State: **`incident_state`** (values: New, Active, Awaiting User Info/Vendor/Problem/Evidence, Resolved, Closed, plus a `-100` anomaly)

## Intake features (known at first event) — recommended feature set
`category`, `subcategory`, `u_symptom`, `priority`, `impact`, `urgency`, `contact_type`, `location`, `caller_id`, `opened_at`, `notify`, and the intake `assignment_group` (baseline a only, not a model feature for predicting itself). Derived time features from `opened_at` (hour, weekday) are safe.

Caveats on intake columns:
- `sys_created_at` / `sys_created_by` are **37.45% missing** — weak; prefer `opened_at`.
- `u_symptom` 23.26% missing, `cmdb_ci` **99.69% missing** (drop `cmdb_ci`).

## Leakage columns — DO NOT use as features
Known only after intake / encode the outcome:
`incident_state`, `active`, `reassignment_count`, `reopen_count`, `sys_mod_count`, `made_sla`, `knowledge`, `u_priority_confirmation`, `problem_id`, `rfc`, `vendor`, `caused_by`, `closed_code`, `resolved_by`, `resolved_at`, `closed_at`, `assigned_to`, `sys_updated_by`, `sys_updated_at`.

## Exclusions (cancelled / incomplete)
There is **no "Cancelled" incident state** in this log. When events are ordered by `sys_updated_at`, **all 24,918 incidents end in `Closed`** — so the cancelled-exclusion count is **0**. The practical exclusion is **missing ground truth**:

| Reason | Incidents |
|---|---|
| Total incidents | 24,918 |
| Cancelled (final state) | 0 (no such state) |
| **Excluded: final `assignment_group` missing (no ground truth)** | **2,157** |
| **Usable (final group known)** | **22,761** |
| — of usable, intake `assignment_group` also missing | 503 (usable for prediction; excluded only from the intake-baseline comparison) |

Minor data-quality note: `incident_state == -100` appears on 5 events across 2 incidents (transient bad value; those incidents still close normally). `closed_code` has 107 `?` values. None of these force extra exclusions.

## Why the project premise holds (measured)
Among the 22,258 usable incidents where both intake and final group are known:
- **35.4%** have intake group ≠ final resolving group (**misrouted at intake**, i.e. reassigned before resolution).
- **45.6%** of incidents had ≥1 reassignment (mean `reassignment_count` 0.94).
- **36.6%** missed SLA (`made_sla` True = 63.4%).

This confirms a real routing problem to improve on.

## Recommended plan for later steps
- Collapse to one row per incident: first-event intake features + final-event `assignment_group` as target; intake `assignment_group` kept only for baseline (a).
- Exclude the 2,157 no-ground-truth incidents; log the reason.
- Time split by `opened_at`: oldest 80% history, newest 20% test.
- Features = structured intake fields above; drop `cmdb_ci`; impute "unknown" for `?`.
- Retrieval string = concatenated intake codes (no real text available).

## Artifacts produced
- `data/raw/incident_event_log.csv` (cached raw), `data/raw/dataset_metadata.json`
- `outputs/step0_column_profile.csv` (per-column dtype / n_unique / missing% / samples)
- `outputs/step0_summary.json`
- `src/incident_routing/data_load.py`, `scripts/inspect_data.py`

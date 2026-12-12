"""Step 0 profiler for the UCI incident event log (dataset 498).

Loads the cached event log and prints a real profile:
- dataset shape (events) and unique incident count (via `number`)
- per-column dtype, 5 sample values, missing rate (%)  -> outputs/step0_column_profile.csv
- text-vs-codes verdict (are "text" fields real narrative or anonymized codes?)
- intake columns (known at first event) vs leakage columns (known only later)
- how many incidents are cancelled/incomplete and would be excluded
- confirmation that the key fields exist

Run from the project root:
    ./.venv/bin/python -I scripts/inspect_data.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from incident_routing.data_load import CACHE_CSV, load_event_log, load_metadata  # noqa: E402

OUT_DIR = PROJECT_ROOT / "outputs"

# Missing-token handling: the dataset uses "?" for unknown values.
MISSING_TOKENS = {"?", "", "nan", "NaN", "None", "null"}

# Columns known only AFTER intake -> leakage risk if used as features.
LEAKAGE_COLS = [
    "incident_state", "active", "reassignment_count", "reopen_count",
    "sys_mod_count", "made_sla", "knowledge", "u_priority_confirmation",
    "problem_id", "rfc", "vendor", "caused_by", "closed_code",
    "resolved_by", "resolved_at", "closed_at", "assigned_to",
    "sys_updated_by", "sys_updated_at",
]

# Structured fields plausibly known AT INTAKE (first event of an incident).
INTAKE_CANDIDATES = [
    "caller_id", "opened_by", "opened_at", "sys_created_by", "sys_created_at",
    "contact_type", "location", "category", "subcategory", "u_symptom",
    "cmdb_ci", "impact", "urgency", "priority", "notify",
]


def _norm(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def _missing_mask(series: pd.Series) -> pd.Series:
    s = _norm(series)
    return s.isin(MISSING_TOKENS) | series.isna()


def build_column_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        miss = _missing_mask(s)
        nonmiss = s[~miss]
        samples = nonmiss.dropna().astype(str).unique()[:5].tolist()
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "n_unique": int(nonmiss.nunique()),
            "missing_pct": round(100.0 * miss.sum() / n, 2),
            "sample_values": " | ".join(samples),
        })
    return pd.DataFrame(rows)


# Heuristic: a column looks like anonymized codes if nearly every value matches
# "<Word> <number>" (e.g. "Category 26", "Group 70", "Caller 2403").
CODE_RE = re.compile(r"^[A-Za-z][A-Za-z _/-]*\s+\d+$")


def text_vs_codes_report(df: pd.DataFrame) -> tuple[str, list[str]]:
    evidence = []
    object_cols = [c for c in df.columns if df[c].dtype == object]
    code_like = []
    free_text_like = []
    for col in object_cols:
        s = _norm(df[col])
        s = s[~s.isin(MISSING_TOKENS)]
        if s.empty:
            continue
        sample = s.sample(min(2000, len(s)), random_state=0)
        code_share = sample.str.match(CODE_RE).mean()
        # Free text signal: contains spaces AND not the "<Word> <num>" pattern,
        # and has long multi-word values.
        has_space = sample.str.contains(r"\s").mean()
        avg_words = sample.str.split().apply(len).mean()
        max_len = sample.str.len().max()
        if code_share >= 0.8:
            code_like.append(col)
        elif has_space > 0.5 and avg_words > 4 and max_len > 40:
            free_text_like.append(col)
        evidence.append(
            f"{col}: code-pattern share={code_share:.2f}, "
            f"avg_words={avg_words:.2f}, max_len={int(max_len)}, "
            f"examples={s.unique()[:3].tolist()}"
        )
    if not free_text_like:
        verdict = (
            "NO real free text. Every string/categorical field is an anonymized "
            "code (e.g. 'Category 26', 'Group 70', 'Caller 2403') or a "
            "timestamp/boolean. Build on structured fields only."
        )
    else:
        verdict = f"Possible free-text columns found: {free_text_like}"
    return verdict, evidence


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    if CACHE_CSV.exists():
        df = pd.read_csv(CACHE_CSV, dtype=str, keep_default_na=False)
    else:
        df = load_event_log()

    n_events = len(df)
    n_incidents = df["number"].nunique()

    print("=" * 70)
    print("STEP 0: DATA PROFILE - UCI dataset 498 (incident event log)")
    print("=" * 70)
    print(f"License: {meta.get('license')}")
    print(f"Source : {meta.get('url')}  (loaded via {meta.get('source')})")
    print(f"Events (rows)      : {n_events:,}")
    print(f"Unique incidents   : {n_incidents:,}  (via 'number')")
    print(f"Columns            : {df.shape[1]}")
    print()

    # ---- per-column profile ----
    profile = build_column_profile(df)
    profile.to_csv(OUT_DIR / "step0_column_profile.csv", index=False)
    with pd.option_context("display.max_rows", None, "display.width", 200,
                           "display.max_colwidth", 60):
        print("PER-COLUMN PROFILE (saved to outputs/step0_column_profile.csv)")
        print(profile.to_string(index=False))
    print()

    # ---- text vs codes ----
    verdict, evidence = text_vs_codes_report(df)
    print("TEXT-VS-CODES VERDICT:")
    print(" ", verdict)
    print("Evidence (per object column):")
    for line in evidence:
        print("  -", line)
    print()

    # ---- key fields ----
    required = ["number", "assignment_group", "incident_state"]
    print("KEY FIELD CHECK:")
    for c in required:
        print(f"  {c}: {'PRESENT' if c in df.columns else 'MISSING'}")
    print("  Intake structured fields present:",
          [c for c in INTAKE_CANDIDATES if c in df.columns])
    print()

    # ---- intake vs leakage ----
    print("INTAKE (known at first event) candidate feature columns:")
    print("  ", [c for c in INTAKE_CANDIDATES if c in df.columns])
    print("LEAKAGE-RISK columns (known only after intake - DO NOT use as features):")
    print("  ", [c for c in LEAKAGE_COLS if c in df.columns])
    print()

    # ---- exclusions: cancelled / incomplete ----
    print("INCIDENT-STATE DISTRIBUTION (events):")
    print(df["incident_state"].value_counts(dropna=False).to_string())
    print()

    # Final state per incident = state at the chronologically last event.
    df["_opened_at"] = pd.to_datetime(df["opened_at"], format="%d/%m/%Y %H:%M",
                                      errors="coerce")
    df["_created_at"] = pd.to_datetime(df["sys_created_at"], format="%d/%m/%Y %H:%M",
                                       errors="coerce")
    df["_updated_at"] = pd.to_datetime(df["sys_updated_at"], format="%d/%m/%Y %H:%M",
                                       errors="coerce")
    # order events within each incident by update time, then mod count
    df["_mod"] = pd.to_numeric(df["sys_mod_count"], errors="coerce")
    df_sorted = df.sort_values(["number", "_updated_at", "_mod"])
    last = df_sorted.groupby("number").tail(1)
    first = df_sorted.groupby("number").head(1)

    final_state = last.set_index("number")["incident_state"]
    print("FINAL incident_state per incident (end-of-life state):")
    print(final_state.value_counts(dropna=False).to_string())
    print()

    cancelled = final_state.str.strip().str.lower().eq("canceled") | \
        final_state.str.strip().str.lower().eq("cancelled")
    # "incomplete" = never reached Closed/Resolved as final state
    closed_like = final_state.str.strip().str.lower().isin(["closed", "resolved"])
    n_cancelled = int(cancelled.sum())
    n_not_closed = int((~closed_like).sum())
    n_incomplete_noncancel = int((~closed_like & ~cancelled).sum())

    print("EXCLUSION SUMMARY (per incident):")
    print(f"  total incidents                         : {n_incidents:,}")
    print(f"  cancelled (final state)                 : {n_cancelled:,}")
    print(f"  not closed/resolved at final state      : {n_not_closed:,}")
    print(f"    of which non-cancelled (incomplete)   : {n_incomplete_noncancel:,}")
    remaining = int(closed_like.sum())
    print(f"  REMAINING usable (final=Closed/Resolved): {remaining:,}")
    print()

    # missing ground-truth / intake group check on usable set
    usable_numbers = final_state[closed_like].index
    gt_missing = _missing_mask(
        last.set_index("number").loc[usable_numbers, "assignment_group"]).sum()
    intake_missing = _missing_mask(
        first.set_index("number").loc[usable_numbers, "assignment_group"]).sum()
    print(f"  usable incidents w/ missing FINAL assignment_group : {int(gt_missing):,}")
    print(f"  usable incidents w/ missing INTAKE assignment_group: {int(intake_missing):,}")
    print()
    print("Done. CSV profile at outputs/step0_column_profile.csv")

    # stash summary numbers for the report writer
    summary = {
        "n_events": n_events, "n_incidents": n_incidents,
        "n_cancelled": n_cancelled, "n_not_closed": n_not_closed,
        "n_incomplete_noncancel": n_incomplete_noncancel, "remaining": remaining,
        "gt_missing": int(gt_missing), "intake_missing": int(intake_missing),
        "verdict": verdict,
    }
    import json
    (OUT_DIR / "step0_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

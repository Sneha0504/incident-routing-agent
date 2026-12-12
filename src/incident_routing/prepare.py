"""Turn the raw event log into one row per incident, then split by time.

Rules (from the project spec and the Step 0 findings):
- intake features come only from the FIRST event of each incident
- ground truth = assignment_group at the LAST (closing) event
- intake_group = assignment_group at the first event
- drop incidents with no final group (no ground truth) and log why
- oldest 80% of incidents = history, newest 20% = test, split by open time
"""

import pandas as pd

from . import config
from .data_load import load_event_log

MISSING = {"?", "", "nan", "None", "null"}


def _clean(series):
    # Treat the dataset's "?" placeholder and blanks as missing.
    s = series.astype(str).str.strip()
    return s.mask(s.isin(MISSING))


def collapse_to_incidents():
    """Return (incidents_df, exclusions_df)."""
    df = load_event_log()

    # Parse the times we need for ordering and the time split.
    df["opened_dt"] = pd.to_datetime(df["opened_at"], format="%d/%m/%Y %H:%M",
                                     errors="coerce")
    df["updated_dt"] = pd.to_datetime(df["sys_updated_at"], format="%d/%m/%Y %H:%M",
                                      errors="coerce")
    df["mod_count"] = pd.to_numeric(df["sys_mod_count"], errors="coerce")

    # Order events inside each incident: by update time, then modification count.
    df = df.sort_values(["number", "updated_dt", "mod_count"])

    # Take the actual first and last ROW of each incident (keep="first"/"last"
    # on the sorted frame). groupby().first() would instead pick the first
    # non-null value per column, which is not what "the intake event" means.
    first = df.drop_duplicates("number", keep="first").reset_index(drop=True)
    last = df.drop_duplicates("number", keep="last").reset_index(drop=True)

    # Build one row per incident from the first event (intake) + last event (truth).
    rows = pd.DataFrame()
    rows["number"] = first["number"]
    for col in config.RETRIEVAL_FEATURES:
        rows[col] = _clean(first[col])
    rows["opened_dt"] = first["opened_dt"]
    rows[config.INTAKE_GROUP] = _clean(first["assignment_group"])
    rows[config.TARGET] = _clean(last["assignment_group"])

    # Keep a couple of outcome fields for the impact estimate (NOT used as features).
    rows["made_sla"] = last["made_sla"]
    rows["reassignment_count"] = pd.to_numeric(last["reassignment_count"],
                                               errors="coerce")

    # Exclusions: no ground-truth group means we cannot score routing.
    no_truth = rows[config.TARGET].isna()
    bad_time = rows["opened_dt"].isna()

    exclusions = []
    for _, r in rows[no_truth].iterrows():
        exclusions.append({"number": r["number"], "reason": "missing final assignment_group"})
    for _, r in rows[bad_time & ~no_truth].iterrows():
        exclusions.append({"number": r["number"], "reason": "unparseable opened_at"})

    keep = rows[~no_truth & ~bad_time].copy()
    exclusions_df = pd.DataFrame(exclusions)
    return keep.reset_index(drop=True), exclusions_df


def time_split(incidents, test_frac=0.2):
    """Oldest (1-test_frac) by open time = history, newest test_frac = test."""
    ordered = incidents.sort_values("opened_dt").reset_index(drop=True)
    cut = int(len(ordered) * (1 - test_frac))
    history = ordered.iloc[:cut].copy()
    test = ordered.iloc[cut:].copy()
    return history, test


def run():
    incidents, exclusions = collapse_to_incidents()
    history, test = time_split(incidents)

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    history.to_parquet(config.DATA_PROCESSED / "history.parquet")
    test.to_parquet(config.DATA_PROCESSED / "test.parquet")
    exclusions.to_csv(config.OUTPUTS / "exclusions_log.csv", index=False)

    print(f"total usable incidents : {len(incidents):,}")
    print(f"excluded               : {len(exclusions):,} "
          f"(see outputs/exclusions_log.csv)")
    print(f"history (oldest 80%)   : {len(history):,}")
    print(f"test (newest 20%)      : {len(test):,}")
    print(f"history open range     : {history['opened_dt'].min()} -> "
          f"{history['opened_dt'].max()}")
    print(f"test open range        : {test['opened_dt'].min()} -> "
          f"{test['opened_dt'].max()}")
    return history, test, exclusions


if __name__ == "__main__":
    run()

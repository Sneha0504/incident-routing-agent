"""Helpers to turn intake codes into (a) a short text string for retrieval and
(b) a one-hot matrix for the scikit-learn baseline.

Reminder from Step 0: this dataset has NO real ticket text. Everything is an
anonymized code (Category 40, Group 70, ...), so the "text" we embed is just a
readable join of the structured codes -- not a human-written description.
"""

import pandas as pd

from . import config


def make_text(row):
    """Build the short code-string we embed for retrieval."""
    parts = []
    labels = {
        "category": "category", "subcategory": "subcategory",
        "u_symptom": "symptom", "priority": "priority", "impact": "impact",
        "urgency": "urgency", "contact_type": "contact", "location": "location",
        "notify": "notify", "caller_id": "caller",
    }
    for col, label in labels.items():
        val = row.get(col)
        if pd.isna(val) or val is None:
            val = "unknown"
        parts.append(f"{label}: {val}")
    return " | ".join(parts)


def make_text_series(df):
    return df.apply(make_text, axis=1)


def feature_frame(df):
    """Columns used by the one-hot sklearn model (drops high-cardinality caller_id)."""
    cols = config.INTAKE_FEATURES
    out = df[cols].copy()
    # Fill missing codes with an explicit "unknown" category.
    return out.fillna("unknown")

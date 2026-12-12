"""Log every agent decision to SQLite so we can review runs and build the app."""

import json
import sqlite3

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT DEFAULT CURRENT_TIMESTAMP,
    number TEXT,
    backend TEXT,
    model TEXT,
    prompt_version TEXT,
    chosen_group TEXT,
    true_group TEXT,
    intake_group TEXT,
    confidence REAL,
    escalated INTEGER,
    correct INTEGER,
    latency_s REAL,
    retrieved TEXT,
    tool_calls TEXT,
    reason TEXT
);
"""


def connect():
    conn = sqlite3.connect(config.DB_PATH)
    conn.execute(SCHEMA)
    return conn


def log_run(conn, result, true_group=None, intake_group=None):
    correct = None
    if true_group is not None and result["chosen_group"] is not None:
        correct = int(result["chosen_group"] == true_group)
    conn.execute(
        """INSERT INTO runs
           (number, backend, model, prompt_version, chosen_group, true_group,
            intake_group, confidence, escalated, correct, latency_s, retrieved,
            tool_calls, reason)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (result["number"], result["backend"], result["model"],
         result["prompt_version"], result["chosen_group"], true_group,
         intake_group, result["confidence"], int(result["escalated"]), correct,
         result["latency_s"], json.dumps(result.get("neighbors", [])),
         json.dumps(result.get("tool_calls", [])), result.get("reason", "")),
    )
    conn.commit()

"""Step 6: tune the escalation confidence threshold on a validation slice.

The validation slice is the newest 20% of the HISTORY set (never the test set).
We retrieve only from the older part of history, then look at several thresholds
and report escalation rate and self-answered accuracy for each. We pick the
threshold with the best self-answered accuracy among thresholds that still answer
at least half the tickets.

The decision rule here mirrors the stand-in agent path: route to the majority
group among the neighbors, use its share as the confidence, and escalate when the
best similarity is weak, the confidence is below the threshold, or the top two
groups tie.
"""

import json

import _bootstrap  # noqa: F401
import pandas as pd

from incident_routing import config, retrieval

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


def decide(neighbors, threshold):
    counts = {}
    for n in neighbors:
        counts[n["group"]] = counts.get(n["group"], 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    top_group, top_count = ordered[0]
    confidence = top_count / len(neighbors)
    best_sim = max(n["similarity"] for n in neighbors)
    disagree = len(ordered) > 1 and ordered[1][1] == top_count
    escalate = best_sim < config.WEAK_MATCH_SIM or confidence < threshold or disagree
    return (None if escalate else top_group), escalate


def main():
    history = pd.read_parquet(config.DATA_PROCESSED / "history.parquet")
    history = history.sort_values("opened_dt").reset_index(drop=True)
    cut = int(len(history) * 0.8)
    hist_train = history.iloc[:cut].copy()
    hist_val = history.iloc[cut:].copy().reset_index(drop=True)

    # index only on the older part so validation tickets are never retrieved
    retrieval.build_index(hist_train, name="hist_train")
    retriever = retrieval.Retriever(name="hist_train")

    # retrieve once for every validation ticket, then score each threshold
    all_neighbors = retriever.query_batch(hist_val)
    truth = hist_val[config.TARGET].tolist()

    table = []
    for thr in THRESHOLDS:
        answered = correct = escalated = 0
        for neighbors, true_group in zip(all_neighbors, truth):
            group, esc = decide(neighbors, thr)
            if esc:
                escalated += 1
            else:
                answered += 1
                if group == true_group:
                    correct += 1
        n = len(truth)
        table.append({
            "threshold": thr,
            "escalation_rate": round(escalated / n, 3),
            "answered_share": round(answered / n, 3),
            "self_answered_accuracy": round(correct / answered, 3) if answered else 0.0,
        })

    eligible = [r for r in table if r["answered_share"] >= 0.5]
    chosen = max(eligible or table, key=lambda r: r["self_answered_accuracy"])

    out = {"validation_incidents": len(hist_val), "table": table,
           "chosen_threshold": chosen["threshold"]}
    with open(config.TABLES / "threshold_tuning.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"validation incidents: {len(hist_val):,}")
    for r in table:
        print(f"  thr={r['threshold']}: escalate={r['escalation_rate']:.2f} "
              f"answered={r['answered_share']:.2f} "
              f"self_acc={r['self_answered_accuracy']:.3f}")
    print(f"chosen threshold -> {chosen['threshold']}")


if __name__ == "__main__":
    main()

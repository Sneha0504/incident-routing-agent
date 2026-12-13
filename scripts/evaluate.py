"""Step 7: evaluate the agent against the two baselines on the test set.

Honest comparison:
- The agent only answers some tickets (it escalates the rest). So we score the
  agent's self-answered accuracy on its answered subset, AND we score intake
  routing and the sklearn model on the SAME answered subset. Comparing the agent's
  answered-only accuracy against baselines measured on all tickets would be unfair.
- We also report each method's FORCED top-1 accuracy over EVERY ticket (the spec's
  primary metric: the agent answers all tickets, no escalation; for the agent that
  means the majority group among its retrieved neighbors).

Whatever backend config.LLM_BACKEND selects is what runs: with no GROQ_API_KEY it
uses the deterministic stand-in (numbers labelled as such); with a key it uses Groq.

We evaluate on a fixed random sample of the test set (seed 42) because an API/local
LLM is too slow to run on all 4,553 test incidents.
"""

import argparse
import json
import os
import statistics

import _bootstrap  # noqa: F401
import pandas as pd
from joblib import load

from incident_routing import (agent, config, db, features, llm_backend,
                              retrieval, tools)


def load_threshold():
    path = config.TABLES / "threshold_tuning.json"
    if path.exists():
        return json.load(open(path))["chosen_threshold"]
    return config.DEFAULT_CONFIDENCE_THRESHOLD


def run_agent(sample, toolbox, backend, threshold, prompt_version, conn):
    """Route every ticket once; return per-ticket records + latencies."""
    records = []
    latencies = []
    for _, row in sample.iterrows():
        res = agent.route_incident(row, toolbox, backend,
                                   prompt_version=prompt_version, threshold=threshold)
        db.log_run(conn, res, true_group=row[config.TARGET],
                   intake_group=row[config.INTAKE_GROUP])
        latencies.append(res["latency_s"])
        # forced group = what the agent would pick if it had to answer every
        # ticket: its chosen group, or the neighbor majority when it escalated.
        if res["escalated"]:
            forced, _ = retrieval.majority_group(res["neighbors"])
        else:
            forced = res["chosen_group"]
        records.append({
            "number": row["number"],
            "answered": not res["escalated"],
            "chosen": res["chosen_group"],
            "forced": forced,
            "true": row[config.TARGET],
        })
    return records, latencies


def main(sample_n, prompts, paced):
    test = pd.read_parquet(config.DATA_PROCESSED / "test.parquet")
    sample = test.sample(min(sample_n, len(test)), random_state=config.SEED)

    history = pd.read_parquet(config.DATA_PROCESSED / "history.parquet")
    retriever = retrieval.Retriever(name="history")
    toolbox = tools.ToolBox(retriever, history)
    backend = llm_backend.get_backend(paced=paced)
    threshold = load_threshold()
    conn = db.connect()

    # warm up the embedding model so the first ticket's load time does not
    # inflate the mean latency.
    retrieval.get_model().encode(["warmup"])

    # per-ticket sklearn predictions and intake group, keyed by incident number
    model = load(config.DATA_PROCESSED / "sklearn_model.joblib")
    sample = sample.copy()
    sample["skl_pred"] = model.predict(features.feature_frame(sample))
    pred_by_num = dict(zip(sample["number"], sample["skl_pred"]))
    intake_by_num = dict(zip(sample["number"], sample[config.INTAKE_GROUP]))
    true_by_num = dict(zip(sample["number"], sample[config.TARGET]))

    # forced top-1 for the baselines over ALL sampled tickets
    intake_forced = _acc([(intake_by_num[n], true_by_num[n]) for n in true_by_num
                          if pd.notna(intake_by_num[n])])
    sklearn_forced = _acc([(pred_by_num[n], true_by_num[n]) for n in true_by_num])

    print(f"backend={backend.name} model={backend.model} "
          f"sample={len(sample)} threshold={threshold} paced={paced}")
    print(f"forced top-1 (all tickets): intake={intake_forced:.3f} "
          f"sklearn={sklearn_forced:.3f}")

    per_prompt = []
    for pv in prompts:
        records, latencies = run_agent(sample, toolbox, backend, threshold, pv, conn)
        n = len(records)
        answered = [r for r in records if r["answered"]]
        answered_nums = [r["number"] for r in answered]

        self_acc = _acc([(r["chosen"], r["true"]) for r in answered])
        agent_forced = _acc([(r["forced"], r["true"]) for r in records])
        correct_over_all = round(sum(r["chosen"] == r["true"] for r in answered) / n, 3)

        # baselines scored on the SAME tickets the agent answered
        intake_sub = _acc([(intake_by_num[nm], true_by_num[nm]) for nm in answered_nums
                           if pd.notna(intake_by_num[nm])])
        sklearn_sub = _acc([(pred_by_num[nm], true_by_num[nm]) for nm in answered_nums])

        row = {
            "prompt_version": pv,
            "answered": len(answered),
            "escalation_rate": round(1 - len(answered) / n, 3),
            "agent_self_accuracy_on_answered": self_acc,
            "intake_accuracy_on_answered": intake_sub,
            "sklearn_accuracy_on_answered": sklearn_sub,
            "agent_forced_top1_all": agent_forced,
            "correct_over_all": correct_over_all,
            "mean_latency_s": round(statistics.mean(latencies), 3),
            "median_latency_s": round(statistics.median(latencies), 3),
        }
        per_prompt.append(row)
        print(f"  prompt {pv}: answered {len(answered)}/{n} | "
              f"on answered -> agent {self_acc:.3f}, intake {intake_sub:.3f}, "
              f"sklearn {sklearn_sub:.3f} | agent forced {agent_forced:.3f} | "
              f"lat {row['mean_latency_s']:.3f}s")

    results = {
        "backend": backend.name,
        "model": backend.model,
        "is_standin": backend.name == "standin",
        "sample_size": len(sample),
        "seed": config.SEED,
        "threshold": threshold,
        "paced": paced,
        "prompts_run": prompts,
        "forced_top1_all": {"intake_routing": intake_forced,
                            "sklearn": sklearn_forced},
        "per_prompt": per_prompt,
    }
    with open(config.TABLES / "eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    write_markdown(results)
    update_regression_baseline(backend.name, per_prompt, len(sample))
    print(f"saved -> {config.TABLES / 'eval_results.json'}")


def _acc(pairs):
    if not pairs:
        return 0.0
    return round(sum(a == b for a, b in pairs) / len(pairs), 3)


def write_markdown(results):
    label = "STAND-IN (offline, no LLM)" if results["is_standin"] else \
        f"{results['backend']} / {results['model']}"
    forced = results["forced_top1_all"]
    lines = [
        f"# Evaluation ({label})",
        "",
        f"Sample: {results['sample_size']} test incidents (seed {results['seed']}), "
        f"escalation threshold {results['threshold']}.",
        "",
    ]
    if results["paced"] or results["sample_size"] < 300:
        prompts_txt = ", ".join(results["prompts_run"])
        lines += [
            f"> Reduced clean sample ({results['sample_size']} tickets, "
            f"prompt(s) {prompts_txt}), paced to respect the Groq free-tier "
            f"8,000 tokens/min limit - see README limitations.",
            "",
        ]
    lines += [
        "## Forced top-1 accuracy on EVERY ticket (no escalation)",
        "",
        "| Method | Forced top-1 (all tickets) |",
        "|---|---|",
        f"| intake routing | {forced['intake_routing']:.3f} |",
        f"| sklearn (logreg) | {forced['sklearn']:.3f} |",
    ]
    for r in results["per_prompt"]:
        lines.append(f"| agent ({r['prompt_version']}) | "
                     f"{r['agent_forced_top1_all']:.3f} |")

    lines += ["", "## Fair comparison on the agent's answered subset", ""]
    for r in results["per_prompt"]:
        lines += [
            f"### Prompt {r['prompt_version']} "
            f"(agent answered {r['answered']}/{results['sample_size']}, "
            f"escalated {r['escalation_rate']:.0%})",
            "",
            "| Method | Accuracy on the SAME answered tickets |",
            "|---|---|",
            f"| agent | {r['agent_self_accuracy_on_answered']:.3f} |",
            f"| intake routing | {r['intake_accuracy_on_answered']:.3f} |",
            f"| sklearn (logreg) | {r['sklearn_accuracy_on_answered']:.3f} |",
            "",
            f"Mean latency {r['mean_latency_s']:.3f}s "
            f"(median {r['median_latency_s']:.3f}s).",
            "",
        ]
    if results["is_standin"]:
        lines += ["> NOTE: STAND-IN numbers (offline deterministic backend). The two "
                  "prompt versions are identical here because the stand-in ignores "
                  "the prompt. Replace with the real Groq run (see README)."]
    (config.TABLES / "eval_table.md").write_text("\n".join(lines) + "\n")


def update_regression_baseline(backend_name, per_prompt, sample_n):
    path = config.TABLES / "regression_baseline.json"
    data = json.load(open(path)) if path.exists() else {}
    best = max(r["agent_self_accuracy_on_answered"] for r in per_prompt)
    data[backend_name] = {"agent_self_accuracy_on_answered": best,
                          "sample_size": sample_n, "seed": config.SEED}
    json.dump(data, open(path, "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate the agent vs baselines.")
    ap.add_argument("--sample", type=int,
                    default=int(os.getenv("EVAL_SAMPLE", "300")),
                    help="number of test incidents to evaluate (default 300)")
    ap.add_argument("--prompt", choices=["v1", "v2", "both"], default="both",
                    help="which prompt version(s) to run")
    ap.add_argument("--paced", action="store_true",
                    help="pace LLM calls to respect the free-tier tokens/min limit")
    args = ap.parse_args()
    prompts = ["v1", "v2"] if args.prompt == "both" else [args.prompt]
    main(args.sample, prompts, args.paced)

"""The routing agent.

For a real LLM backend (Groq / Ollama / Gemini) the agent uses tool calling:
it can call find_similar_incidents, get_group_history, and then either
propose_route or escalate_to_human. It reasons over the retrieved incidents,
picks a group, gives a short reason and a confidence. Malformed tool call ->
retry once -> escalate. At most 5 tool steps.

For the offline stand-in backend there is a deterministic path: take the
majority final group among the retrieved neighbors, use its share as the
confidence, and escalate when the match is weak, confidence is low, or the top
groups disagree. This proves the whole pipeline without an API key.
"""

import json
import time

from . import config, features
from .tools import TOOL_SCHEMAS


def _neighbor_counts(neighbors):
    counts = {}
    for n in neighbors:
        counts[n["group"]] = counts.get(n["group"], 0) + 1
    return counts


def _is_rate_limit(err):
    text = str(err).lower()
    return "429" in text or "rate limit" in text or "ratelimit" in text


# Two prompt versions we compare in the evaluation.
PROMPTS = {
    "v1": (
        "You are an IT incident routing assistant. The ticket fields are "
        "anonymized codes (e.g. 'Category 40', 'Group 70'); there is no free "
        "text. Use the tools to look at similar past incidents and the groups "
        "that resolved them, then choose one assignment group. If the evidence "
        "is weak or conflicting, escalate to a human. Always finish by calling "
        "propose_route or escalate_to_human."
    ),
    "v2": (
        "You route IT incidents to the correct support group. Work step by step: "
        "(1) call find_similar_incidents to see the 10 closest past tickets and "
        "their final groups; (2) if one group clearly dominates, check it with "
        "get_group_history; (3) call propose_route with that group, a one-line "
        "reason, and a confidence between 0 and 1 equal to the share of neighbors "
        "in that group. If no group has a clear majority or the top similarity is "
        "low, call escalate_to_human instead. Never invent a group that is not "
        "among the neighbors. Finish with exactly one of propose_route or "
        "escalate_to_human."
    ),
}


def route_incident(row, toolbox, backend, prompt_version="v2",
                   threshold=config.DEFAULT_CONFIDENCE_THRESHOLD):
    """Route one incident. Returns a result dict with the decision and a log."""
    start = time.time()
    if not backend.supports_tools:
        result = _route_standin(row, toolbox, threshold)
    else:
        result = _route_llm(row, toolbox, backend, prompt_version, threshold)
    result["latency_s"] = round(time.time() - start, 3)
    result["backend"] = backend.name
    result["model"] = backend.model
    result["prompt_version"] = prompt_version
    result["number"] = row["number"]
    return result


# ---------- deterministic stand-in path ----------

def _route_standin(row, toolbox, threshold):
    tool_calls = []

    neighbors = toolbox.find_similar_incidents(row)
    tool_calls.append({"tool": "find_similar_incidents", "args": {"k": len(neighbors)}})

    # majority group + its share among neighbors
    counts = _neighbor_counts(neighbors)
    ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    top_group, top_count = ordered[0]
    confidence = top_count / len(neighbors)
    best_sim = max(n["similarity"] for n in neighbors)

    toolbox.get_group_history(top_group, row.get("category"))
    tool_calls.append({"tool": "get_group_history",
                       "args": {"group": top_group, "category": row.get("category")}})

    # top groups "disagree" if the two best groups are tied
    disagree = len(ordered) > 1 and ordered[1][1] == top_count

    if best_sim < config.WEAK_MATCH_SIM or confidence < threshold or disagree:
        reason = ("weak or conflicting matches "
                  f"(best_sim={best_sim:.2f}, confidence={confidence:.2f})")
        tool_calls.append({"tool": "escalate_to_human", "args": {"reason": reason}})
        return {"chosen_group": None, "reason": reason, "confidence": confidence,
                "escalated": True, "neighbors": neighbors, "tool_calls": tool_calls}

    reason = f"{top_count}/{len(neighbors)} similar incidents resolved by {top_group}"
    tool_calls.append({"tool": "propose_route",
                       "args": {"group": top_group, "confidence": confidence}})
    return {"chosen_group": top_group, "reason": reason, "confidence": confidence,
            "escalated": False, "neighbors": neighbors, "tool_calls": tool_calls}


# ---------- LLM tool-calling path ----------

def _run_tool(name, args, row, toolbox):
    if name == "find_similar_incidents":
        k = int(args.get("k", config.TOP_K))
        neighbors = toolbox.find_similar_incidents(row, k=k)
        # hand back a compact view
        return neighbors, [{"group": n["group"],
                            "similarity": round(n["similarity"], 3)}
                           for n in neighbors]
    if name == "get_group_history":
        return None, toolbox.get_group_history(args["group"], args.get("category"))
    raise ValueError(f"unknown tool {name}")


def _route_llm(row, toolbox, backend, prompt_version, threshold):
    messages = [
        {"role": "system", "content": PROMPTS[prompt_version]},
        {"role": "user",
         "content": "Route this incident to one support group.\n"
                    f"Ticket (anonymized codes): {features.make_text(row)}"},
    ]
    tool_calls_log = []
    neighbors_seen = []
    retried = False
    rate_retries = 0

    for _ in range(config.MAX_TOOL_STEPS):
        # The API can fail (bad tool call -> HTTP 400 tool_use_failed, or a 429
        # rate limit). Treat a failure like a malformed call: retry once, then
        # escalate. Back off and retry a few times on rate limits. Note: each
        # retry uses up one of the MAX_TOOL_STEPS iterations.
        try:
            msg = backend.chat(messages, TOOL_SCHEMAS)
        except Exception as err:
            if _is_rate_limit(err) and rate_retries < 3:
                rate_retries += 1
                time.sleep(5 * rate_retries)
                continue
            if not retried:
                retried = True
                continue
            return _escalate(f"llm call failed: {str(err)[:100]}",
                             neighbors_seen, tool_calls_log)

        if not getattr(msg, "tool_calls", None):
            # model answered with plain text and no tool call -> give it one retry
            if not retried:
                retried = True
                messages.append({"role": "user",
                                 "content": "Please finish by calling propose_route "
                                            "or escalate_to_human."})
                continue
            return _escalate("model did not call a finishing tool", neighbors_seen,
                             tool_calls_log)

        # record the assistant turn so the tool replies attach to it
        messages.append(_assistant_dict(msg))

        finish = None
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                # malformed tool call -> one retry, then escalate
                if not retried:
                    retried = True
                    messages.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": "error: arguments were not valid JSON, "
                                                "please try again"})
                    continue
                return _escalate("malformed tool call", neighbors_seen, tool_calls_log)

            tool_calls_log.append({"tool": name, "args": args})

            if name == "propose_route":
                group = args.get("group")
                try:
                    conf = float(args.get("confidence", 0.0))
                except (TypeError, ValueError):
                    # model sent something like "high" instead of a number
                    finish = _escalate("confidence was not a number",
                                       neighbors_seen, tool_calls_log)
                    break

                best_sim = max((n["similarity"] for n in neighbors_seen), default=0.0)
                counts = _neighbor_counts(neighbors_seen)
                top_counts = sorted(counts.values(), reverse=True)
                disagree = len(top_counts) > 1 and top_counts[0] == top_counts[1]

                # guardrails: escalate on weak matches, low confidence, a tie
                # between the top neighbor groups, or a group that was not even
                # among the retrieved neighbors.
                if group not in counts:
                    finish = _escalate("proposed group not among retrieved neighbors",
                                       neighbors_seen, tool_calls_log)
                elif best_sim < config.WEAK_MATCH_SIM or conf < threshold or disagree:
                    finish = _escalate(
                        f"weak/low-confidence/tie (conf={conf:.2f}, "
                        f"best_sim={best_sim:.2f}, tie={disagree})",
                        neighbors_seen, tool_calls_log)
                else:
                    finish = {"chosen_group": group,
                              "reason": args.get("reason", ""), "confidence": conf,
                              "escalated": False, "neighbors": neighbors_seen,
                              "tool_calls": tool_calls_log}
                break
            if name == "escalate_to_human":
                finish = _escalate(args.get("reason", "agent escalated"),
                                   neighbors_seen, tool_calls_log)
                break

            # data tool -> run it and feed the result back
            try:
                neighbors, payload = _run_tool(name, args, row, toolbox)
            except Exception as exc:  # unknown tool / bad group
                payload = {"error": str(exc)}
                neighbors = None
            if neighbors:
                neighbors_seen = neighbors
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(payload)})

        if finish is not None:
            return finish

    # ran out of tool steps
    return _escalate("reached max tool steps", neighbors_seen, tool_calls_log)


def _escalate(reason, neighbors, log):
    log = list(log) + [{"tool": "escalate_to_human", "args": {"reason": reason}}]
    return {"chosen_group": None, "reason": reason, "confidence": 0.0,
            "escalated": True, "neighbors": neighbors, "tool_calls": log}


def _assistant_dict(msg):
    calls = []
    for tc in msg.tool_calls:
        calls.append({"id": tc.id, "type": "function",
                      "function": {"name": tc.function.name,
                                   "arguments": tc.function.arguments}})
    return {"role": "assistant", "content": msg.content or "", "tool_calls": calls}

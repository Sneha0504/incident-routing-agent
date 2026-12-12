"""The tools the agent can call.

Each tool is a plain Python function plus a JSON schema so an LLM can call it.
The schemas are passed to the OpenAI-compatible backends; the functions are what
we actually run when the model (or the stand-in path) asks for a tool.
"""

from . import config


class ToolBox:
    """Bundles the data the tools need (retriever + history for group stats)."""

    def __init__(self, retriever, history):
        self.retriever = retriever
        self.history = history
        # Pre-compute simple per-group stats once.
        self._group_stats = self._build_group_stats(history)

    def _build_group_stats(self, history):
        stats = {}
        made_sla = history["made_sla"] == "True"
        for group, sub in history.groupby(config.TARGET):
            stats[group] = {
                "resolved_count": len(sub),
                "sla_rate": round(float(made_sla[sub.index].mean()), 3),
            }
        return stats

    # ---- the four tools ----

    def find_similar_incidents(self, row, k=config.TOP_K):
        neighbors = self.retriever.query(row, k=k)
        return neighbors

    def get_group_history(self, group, category=None):
        base = self._group_stats.get(group, {"resolved_count": 0, "sla_rate": None})
        result = dict(base)
        result["group"] = group
        if category is not None:
            # how often this group resolved tickets of this category
            mask = (self.history[config.TARGET] == group) & \
                   (self.history["category"] == category)
            result["resolved_in_category"] = int(mask.sum())
        return result

    def propose_route(self, group, reason, confidence):
        return {"action": "route", "group": group, "reason": reason,
                "confidence": float(confidence)}

    def escalate_to_human(self, reason):
        return {"action": "escalate", "group": None, "reason": reason,
                "confidence": 0.0}


# JSON schemas handed to the LLM backends.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "find_similar_incidents",
            "description": "Find the most similar past incidents and the groups "
                           "that finally resolved them.",
            "parameters": {
                "type": "object",
                "properties": {
                    "k": {"type": "integer",
                          "description": "how many neighbors to return"}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_group_history",
            "description": "Get resolution stats (count, SLA rate) for a support "
                           "group, optionally within a category.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group": {"type": "string"},
                    "category": {"type": "string"},
                },
                "required": ["group"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_route",
            "description": "Pick the support group to route this ticket to.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group": {"type": "string"},
                    "reason": {"type": "string"},
                    "confidence": {"type": "number",
                                   "description": "0..1 confidence in the group"},
                },
                "required": ["group", "reason", "confidence"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Send the ticket to a human dispatcher when unsure.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]

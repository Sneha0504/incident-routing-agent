# Evaluation (STAND-IN (offline, no LLM))

Sample: 300 test incidents (seed 42), escalation threshold 0.6.

## Forced top-1 accuracy on EVERY ticket (no escalation)

| Method | Forced top-1 (all tickets) |
|---|---|
| intake routing | 0.693 |
| sklearn (logreg) | 0.673 |
| agent (v1) | 0.637 |
| agent (v2) | 0.637 |

## Fair comparison on the agent's answered subset

### Prompt v1 (agent answered 171/300, escalated 43%)

| Method | Accuracy on the SAME answered tickets |
|---|---|
| agent | 0.778 |
| intake routing | 0.789 |
| sklearn (logreg) | 0.778 |

Mean latency 0.012s (median 0.011s).

### Prompt v2 (agent answered 171/300, escalated 43%)

| Method | Accuracy on the SAME answered tickets |
|---|---|
| agent | 0.778 |
| intake routing | 0.789 |
| sklearn (logreg) | 0.778 |

Mean latency 0.011s (median 0.011s).

> NOTE: STAND-IN numbers (offline deterministic backend). The two prompt versions are identical here because the stand-in ignores the prompt. Replace with the real Groq run (see README).

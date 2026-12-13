# Evaluation (groq / openai/gpt-oss-20b)

Sample: 120 test incidents (seed 42), escalation threshold 0.6.

> Reduced clean sample (120 tickets, prompt(s) v1), paced to respect the Groq free-tier 8,000 tokens/min limit - see README limitations.

## Forced top-1 accuracy on EVERY ticket (no escalation)

| Method | Forced top-1 (all tickets) |
|---|---|
| intake routing | 0.667 |
| sklearn (logreg) | 0.708 |
| agent (v1) | 0.550 |

## Fair comparison on the agent's answered subset

### Prompt v1 (agent answered 70/120, escalated 42%)

| Method | Accuracy on the SAME answered tickets |
|---|---|
| agent | 0.671 |
| intake routing | 0.729 |
| sklearn (logreg) | 0.786 |

Mean latency 503.262s (median 559.250s).


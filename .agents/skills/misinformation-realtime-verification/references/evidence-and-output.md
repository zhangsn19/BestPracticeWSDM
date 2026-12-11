# Evidence And Output Reference

## Claim record

Use one record per atomic claim:

| Field | Required content |
|---|---|
| `claim_id` | Stable identifier |
| `claim_text` | Original wording, then normalized wording |
| `time_scope` | Event time, publication time, and verification cutoff |
| `jurisdiction` | Country, platform, institution, or population |
| `verdict` | Supported, partly supported, unverifiable, misleading, false, or outdated |
| `confidence` | High/medium/low with a reason, not a naked score |
| `evidence` | URL/document ID, publisher, timestamp, quoted passage or data location |
| `conflicts` | Contradictory sources and how they were weighed |
| `next_check` | Trigger or time for re-verification when the event is evolving |

## Evidence hierarchy

This is a default, not a substitute for source-specific judgment:

1. Direct primary records or measurements that answer the claim.
2. Transparent analyses that reproduce or directly inspect primary evidence.
3. Attributable contemporaneous reporting with named sources and corrections policy.
4. Expert commentary or aggregated databases whose methods can be inspected.
5. Anonymous posts, screenshots, unsourced summaries, and engagement signals.

Lower-tier material can be useful for leads or documenting what circulated, but should rarely support a high-confidence verdict alone.

## Verdict rules

- `支持`: the precise claim is directly supported within the stated time and scope; material counterevidence is absent or resolved.
- `部分支持`: a meaningful component is supported, but a qualifier, magnitude, causal interpretation, or scope is wrong or missing.
- `无法证实`: relevant evidence is insufficient, inaccessible, or too conflicting to decide.
- `误导`: uses a true fact, image, statistic, or quote in a way that creates a materially false impression.
- `错误`: the central factual proposition conflicts with reliable evidence.
- `已过时`: once accurate or plausible, but no longer accurate for the specified current context.

Confidence reflects evidence quality, agreement, directness, and temporal stability. It is not the probability that the speaker intended to deceive.

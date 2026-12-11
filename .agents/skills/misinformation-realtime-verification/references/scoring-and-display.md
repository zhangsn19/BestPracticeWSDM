# Explainable Scorecard And Display

## Claim-level score (100 points)

Score a claim after selecting its route. The score measures verification quality, not whether the claim is true. A false claim can receive a high verification-quality score when it is decisively disproven; an apparently true claim can receive a low score when evidence is weak.

| Component | Max | What earns points |
|---|---:|---|
| Claim clarity | 15 | Exact wording, atomic scope, entities, quantity, time, jurisdiction, and checkability are explicit |
| Route fit | 15 | The method matches the claim type; rumor, media, causal, prediction, and opinion routes are not treated as ordinary retrieval |
| Evidence quality | 25 | Direct, primary, relevant, dated evidence; appropriate triangulation; quoted passages or reproducible data |
| Source independence | 15 | Sources are genuinely independent, disclose provenance and incentives, and are not copies of one origin |
| Temporal validity | 10 | Evidence was available at the decision cutoff and remains valid for the stated time scope |
| Reasoning / entailment | 15 | Each source actually supports or contradicts the precise claim; missing premises and conflicts are handled |
| Uncertainty handling | 5 | Confidence is calibrated, abstention is available, and next-check conditions are stated |

### Suggested bands

| Score | Meaning | Default action |
|---:|---|---|
| 90-100 | Strong, current, independently supported assessment | Publish or automate only if risk flags are clear |
| 75-89 | Good assessment with limited caveats | Human review for high-harm domains |
| 55-74 | Mixed or incomplete evidence | Do not issue a definitive public verdict |
| 0-54 | Weak, misrouted, stale, or poorly supported assessment | Abstain and gather better evidence |

The band describes assessment quality, not truth status. Always show the verdict separately: `支持`, `部分支持`, `无法证实`, `误导`, `错误`, `已过时`, or a rumor state such as `未证实`.

## Post-level aggregation

For a post with multiple atomic claims, report every claim and calculate:

`post_score = weighted mean(claim_score)`

Use harm/decision relevance as weights, not engagement alone. Report the number of claims, weights, and the lowest-scoring consequential claim. Do not let a high score on trivial claims conceal an unverified high-impact claim.

## Deductions and risk flags

Do not hide these in the component score. List them under `Deductions / flags` with a reason and severity:

- `-5 to -20`: evidence published after the decision cutoff or materially stale.
- `-5 to -20`: sources are copied from one origin or lack verifiable provenance.
- `-5 to -20`: conclusion exceeds what the evidence entails, including binary certainty for an unresolved rumor.
- `-5 to -15`: privacy, medical, financial, election, or public-safety risk requires stronger review.
- `-5 to -15`: likely false positive, suppression, reactance, or other intervention harm.

Do not subtract the same problem twice. A deduction cannot reduce the score below zero.

## Markdown display template

```markdown
## Verification Scorecard

**[VERDICT BADGE] [支持/误导/未证实/etc.]** · **[score]/100** · confidence: **[高/中/低]**

> **Decision:** [one sentence stating what the evidence supports and what it does not]

| Field | Result |
|---|---|
| Claim | ... |
| Type / route | ... |
| Verification cutoff | ... |
| Recommended action | publish / human review / monitor / abstain |

### Score
| Component | Points | Reason |
|---|---:|---|
| Claim clarity | 12/15 | ... |
| ... | ... | ... |
| **Total** | **82/100** | ... |

### Evidence
- **Supports:** [source, date, direct passage/data]
- **Contradicts:** [source, date, direct passage/data]

### Deductions / flags
- [severity] [issue and concrete reason]

### What would change the verdict
[new record, independent confirmation, resolution date, or source correction]
```

Use restrained colors or Unicode only when the target renderer supports them. The text must remain understandable without color.

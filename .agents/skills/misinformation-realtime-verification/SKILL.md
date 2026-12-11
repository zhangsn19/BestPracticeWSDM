---
name: misinformation-realtime-verification
description: Verify time-sensitive misinformation claims with type-specific evidence routes, an explainable 100-point scorecard, and polished Markdown reports; evaluate whether a fact-checking system or intervention is accurate, timely, useful, and resistant to unintended effects.
---

# 虚假信息实时核查与有效性评估

Use this skill when the task involves checking a circulating claim, monitoring evolving misinformation, designing a real-time fact-checking workflow, or evaluating the effectiveness of a fact-checking model, interface, intervention, or deployment.

## Operating principles

- Treat the claim, not the surrounding narrative, as the unit of analysis. Split compound statements into atomic, testable claims.
- Classify each atomic claim before choosing a verification method. Retrieval is an evidence-acquisition tactic, not a universal fact-checking method.
- Separate what was true at the stated time from what is true now. Record publication time, event time, update time, and the verification cutoff.
- Prefer primary, attributable, dated evidence: official records, original datasets, direct statements, filings, full studies, and contemporaneous reporting. Use secondary sources to discover evidence, not as the sole basis for a high-confidence conclusion.
- Never infer truth from repetition, engagement, search rank, writing quality, or source prestige alone. Preserve contradictory evidence and explain unresolved uncertainty.
- Calibrate the verdict to the evidence. Use labels such as `支持`, `部分支持`, `无法证实`, `误导`, `错误`, or `已过时`, with a one-sentence rationale. Do not force a binary verdict when the claim is underspecified or evidence is time-dependent.
- Distinguish factual validity from harmfulness, intent, legality, and policy violation. Assess those dimensions separately.
- Treat personal data, medical/financial advice, elections, public safety, and breaking events as high-risk domains: use stronger source requirements, conservative language, and explicit limits.

## Workflow

1. **Normalize the request.** Capture the exact claim, language, jurisdiction, entities, quantities, date range, and what decision the result will support. Preserve the original wording and URL/screenshot when available.
2. **Decompose, classify, and prioritize.** Make a claim table with atomic claim IDs, claim type, checkability, expected harm, virality/urgency, and required evidence. A single post may contain several claim types and must be routed claim by claim.
3. **Choose the verification route.** Use direct retrieval for stable, externally documented facts. Use provenance and confirmation tracking for rumors; source-chain reconstruction for quotations; forensic/contextual analysis for media; data or method reproduction for numerical claims; evidence synthesis for causal claims; and horizon-based tracking for predictions. Read [references/claim-routing.md](references/claim-routing.md) before handling mixed or non-factual posts.
4. **Acquire evidence.** Search with distinctive phrases, entities, dates, and document types only when retrieval fits the route. Time-stamp every source. Look for the strongest disconfirming evidence as well as confirming evidence. For live events, mark results as provisional and schedule re-checks when facts are changing.
5. **Assess sources.** For each source record provenance, independence, directness, date, methods, possible incentives, and whether it actually supports the precise claim. Read the relevant passage or data rather than relying on snippets.
6. **Reason explicitly.** Map each claim to evidence, identify missing premises, reconcile conflicts, and distinguish observation from inference. Use quantitative calculations or reproducible code when the claim contains numbers.
7. **Report.** Return a compact verdict table, the claim type and chosen method, evidence links with dates and quoted support, uncertainty/conflicts, and a “what would change this verdict” note. Include a freshness timestamp and state whether the result is suitable for automated action.

For detailed evidence grading and output fields, read [references/evidence-and-output.md](references/evidence-and-output.md).

## Scoring and presentation

For a complete assessment, use the scorecard in [references/scoring-and-display.md](references/scoring-and-display.md). Score each atomic claim separately before calculating a post-level result. Never turn missing evidence into zero-quality evidence without explaining the missingness.

The default score is out of 100 and must include component points, deductions, and written reasons for every non-zero or deducted point. At minimum report: claim clarity (15), route fit (15), evidence quality (25), source independence (15), temporal validity (10), reasoning/entailment (15), and uncertainty handling (5). Add explicit risk flags for high-harm domains, privacy, unsupported certainty, source conflict, and possible intervention harm; risk flags are not silently folded into the factual score.

Display results as a compact scorecard: verdict badge, score and confidence, route, a one-line decision, component bars or a table, strongest evidence, counterevidence, deductions, unresolved questions, and recommended action. Use Markdown that renders cleanly in terminals, Codex, GitHub, and common document systems. For repeatable rendering from structured JSON, run `scripts/render_scorecard.py`.

## Effectiveness evaluation

When evaluating a checker, classifier, warning, community-note workflow, or other intervention, define the target before choosing metrics:

- **System validity:** claim-level precision/recall, macro-F1 or calibrated probability quality, abstention/deferral quality, citation entailment, source freshness, and time-to-verdict.
- **Routing validity:** claim-type classification accuracy, method-selection accuracy, mixed-post decomposition quality, and performance reported separately for each route. Do not let easy retrievable facts hide poor rumor or media verification.
- **Operational usefulness:** coverage of high-risk claims, latency, reviewer workload, correction/retraction rate, reproducibility, and cost per verified claim.
- **Human outcomes:** change in belief accuracy, discrimination between true and false claims, sharing or search behavior, trust calibration, and recall of corrections. Measure delayed outcomes when possible, not only immediate clicks.
- **Robustness and harms:** performance under paraphrase, multilingual content, adversarial evidence, source outages, and evolving events; false positives, censorship or reactance, unequal error rates, privacy leakage, and overreliance on the tool.

Prefer a time-split or prospective evaluation for real-time systems. Prevent leakage from future articles, post hoc labels, duplicated claims, and sources published after the decision cutoff. Report confidence intervals, class balance, abstentions, missing-data handling, and subgroup results. For causal claims about an intervention, use randomized or quasi-experimental designs where feasible; otherwise label the result associational. Read [references/effectiveness-evaluation.md](references/effectiveness-evaluation.md) for design and metric details.

## Output contract

Unless the user asks for another format, produce:

1. **Verdict:** label, confidence, and verification cutoff.
2. **Claim scope and route:** the exact atomic claim, claim type, verification method, and relevant time/jurisdiction.
3. **Evidence:** strongest supporting and contradicting sources, with dates and direct passages or data.
4. **Reasoning:** how the evidence entails, weakens, or fails to establish the claim.
5. **Caveats:** conflicts, missing evidence, freshness risk, and what would change the verdict.
6. **Actionability:** whether the result is safe for publication, human review, automated warning, or no action yet.

Never invent a source, quote, timestamp, metric, or confidence value. If live browsing or source access is unavailable, say so and downgrade the conclusion rather than presenting an unverified answer as current.

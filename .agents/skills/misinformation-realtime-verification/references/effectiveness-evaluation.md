# Effectiveness Evaluation Reference

## Evaluation matrix

| Question | Recommended measures | Common failure |
|---|---|---|
| Is the system right? | Claim-level precision/recall, macro-F1, Brier/ECE, abstention risk-coverage, citation entailment | Measuring only article-level accuracy or only easy claims |
| Does routing work? | Per-type and per-route metrics, confusion matrix for claim types, rumor-state transition accuracy, media provenance accuracy | Reporting one pooled score that is dominated by searchable factual claims |
| Is it timely? | Median and tail latency, time-to-correction, freshness at decision time | Using sources published after the system decision |
| Does it cover what matters? | High-risk claim recall, weighted utility, workload-adjusted coverage | Optimizing aggregate accuracy while missing consequential claims |
| Can people use it? | Comprehension, calibrated trust, correction recall, decision accuracy, sharing/search intent | Treating clicks or self-reported trust as truth acceptance |
| Does it cause harm? | False-positive exposure, reactance, suppression of true information, subgroup gaps, privacy incidents | Ignoring harms because average accuracy improved |
| Does it generalize? | Time-split, prospective, cross-domain/language, paraphrase and adversarial tests | Random splits with near-duplicate claims or future leakage |

## Study design

- Define the estimand: factual accuracy, belief change, sharing change, correction persistence, or operational efficiency.
- Freeze the information available at each decision time. Log retrieval results, model version, prompts, reviewer actions, and later corrections.
- Deduplicate by underlying event/claim, not only URL. Keep train, tuning, and test periods and events separate for evolving topics.
- Evaluate routes separately: stable facts can use retrospective labeled sets, while rumors require prospective snapshots, source-chain annotations, and time-to-confirmation or time-to-correction. Predictions require horizon-based resolution scoring; media claims require provenance/context and manipulation-error measures.
- For user interventions, randomize at the level that prevents spillover (user, session, community, or content) and predefine primary outcomes. Measure baseline belief and delayed follow-up when feasible.
- Report denominators, class prevalence, confidence intervals, exclusions, abstentions, and missing outcomes. Break out high-risk and language/population subgroups.
- Treat a no-action/abstain option as a valid outcome. A fast unsupported verdict is not better than a transparent deferral.

## Minimum reporting

State the data collection window, verification cutoff, annotation protocol, adjudication rules, source access limits, model/system version, evaluation split, and whether any label or source became available only after the evaluated decision.

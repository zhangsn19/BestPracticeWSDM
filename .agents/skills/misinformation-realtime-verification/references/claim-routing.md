# Claim-Type Routing

Classify at the atomic-claim level. The same post may need several routes. Record both the selected route and why competing routes were rejected.

| Claim type | Primary method | What retrieval can do | Main caution |
|---|---|---|---|
| Stable factual claim | Direct documentary verification against primary records and independent corroboration | Often provides decisive records | A search result or repeated report is not itself proof |
| Breaking-event rumor or unconfirmed report | Trace the earliest source, reconstruct the propagation chain, assess firsthand access, seek independent confirmation, and monitor over time | Finds variants, prior confirmations, and official updates | Absence from search or official silence does not prove falsehood |
| Quote or attribution | Locate the original recording/document, inspect full context, verify speaker, date, translation, and edits | Finds candidate originals and transcripts | Quote aggregators and clipped excerpts can preserve words while changing meaning |
| Image/video/audio claim | Establish provenance; reverse-search key frames; inspect metadata when reliable; geolocate/chronolocate; compare landmarks, weather, shadows, and prior uploads; check editing or synthesis evidence | Finds earlier instances and contextual matches | AI-detector scores alone are insufficient; metadata may be absent or manipulated |
| Numerical/statistical claim | Locate the originating dataset, define numerator/denominator and population, reproduce the calculation, and compare like-for-like periods | Finds reports and datasets | Correct numbers can mislead through denominator, baseline, or selection changes |
| Scientific/medical claim | Inspect the original study and methods, evidence hierarchy, replication, effect size, uncertainty, and applicability | Finds studies and reviews | One study, preprint, or mechanistic explanation rarely settles a broad claim |
| Causal/explanatory claim | Specify treatment, outcome, counterfactual, confounders, and causal design; synthesize converging evidence | Finds relevant studies and natural experiments | Correlation and temporal order alone do not establish causation |
| Prediction or future claim | Record forecast, target, horizon, conditions, and probability; assess base rates and track until resolution | Finds prior forecasts and base-rate evidence | Do not label true/false before the resolution horizon unless the claim is already impossible |
| Personal experience or local observation | Assess internal consistency, available artifacts, proximity, and independent local corroboration with privacy safeguards | May find matching events or context | Lack of a public record does not refute a private experience |
| Opinion, value judgment, or advice | Do not truth-rate the normative conclusion; extract and verify embedded factual premises | Verifies supporting factual premises | Disagreement is not misinformation |
| Satire, parody, or rhetorical content | Establish communicative context and likely literal interpretation before checking embedded assertions | Finds original account and context | Do not label obvious non-literal speech as a false factual assertion |

## Rumor-specific states

Rumor is a circulation and verification state, not necessarily a unique subject matter. Use states that preserve uncertainty:

- `未证实`: no sufficiently independent confirmation yet.
- `正在核查`: material evidence is being gathered or the event is still developing.
- `已证实`: reliable independent or primary evidence establishes the central claim.
- `已否证`: reliable evidence directly contradicts the central claim.
- `无法判定`: evidence remains inaccessible, conflicting, or inherently private after reasonable checks.
- `由真事实引发的误导叙事`: the seed fact is real but the circulating interpretation materially overstates it.

Do not convert `未证实` into `错误`. Official denial is evidence, not automatic resolution; assess whether the denying party has direct knowledge and whether independent evidence agrees.

## Routing sequence

1. Determine whether the content makes a literal, externally checkable assertion.
2. Split factual premises from opinion, prediction, humor, or exhortation.
3. Assign each factual unit one primary route and optional secondary routes.
4. Set an evidence threshold based on harm and reversibility of the intended action.
5. Reclassify when new evidence changes the epistemic state, especially for breaking rumors.

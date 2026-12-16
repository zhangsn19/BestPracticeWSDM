"""Smooth pre-write ranking. Signals prioritize effort and never establish facts."""
from math import exp


def logistic(x):
    if x >= 0:
        return 1 / (1 + exp(-x))
    y = exp(x)
    return y / (1 + y)


def priority(*, age_hours, has_source_lead, has_reader_hint, context_complete,
             early_growth=False):
    """Return 0..1 priority from continuous, inspectable, non-exclusion signals."""
    freshness = logistic((72 - max(0.0, age_hours)) / 30)
    score = (.45 * freshness + .18 * bool(has_source_lead) + .12 * bool(has_reader_hint)
             + .15 * bool(context_complete) + .10 * bool(early_growth))
    return round(score, 6)


def draft_priority(model_score, source_count, opened_count, evidence_supported,
                   context_complete, citation_match):
    """Combine writer score and review signals for ordering; never bypass send checks."""
    quality = logistic(float(model_score) / 20)
    coverage = min(1.0, max(0, opened_count) / max(1, source_count))
    return round(.35 * quality + .20 * coverage + .20 * bool(evidence_supported)
                 + .15 * bool(context_complete) + .10 * bool(citation_match), 6)

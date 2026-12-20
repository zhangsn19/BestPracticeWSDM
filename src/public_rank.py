"""Smooth ranking signals for research and verified drafts. They never establish facts."""
from math import exp, isfinite
from urllib.parse import urlsplit


def evidence_scores(record, opened):
    """Only credit opened pages with supporting text. One publisher counts once."""
    def unit(name):
        value = record.get(name)
        if type(value) not in (int, float) or not 0 <= value <= 100:
            return 0.
        return value / 100

    publishers, passages = set(), set()
    opened = set(opened)
    for source in record.get("sources") or ():
        if not isinstance(source, dict):
            continue
        url, quote = source.get("url"), source.get("support")
        if not isinstance(url, str) or url not in opened or not isinstance(quote, str):
            continue
        try:
            host = (urlsplit(url).hostname or "").removeprefix("www.")
        except ValueError:
            continue
        excerpt = " ".join(quote.casefold().split())
        if host and excerpt and excerpt not in passages:
            publishers.add(host)
            passages.add(excerpt)
    count = len(publishers)
    quantity = 1 - .45 ** count
    relevance = unit("relevance") if count else 0.
    reliability = unit("reliability") if count else 0.
    coverage = unit("coverage") if count else 0.
    strength = (.20 * quantity + .30 * relevance + .20 * reliability + .30 * coverage)
    return {"sources": count, "quantity": round(quantity, 4), "relevance": relevance,
            "reliability": reliability, "coverage": coverage, "strength": round(strength, 4)}


def _with_reader(value, reader_score):
    if type(reader_score) in (float, int) and 0 <= reader_score <= 1:
        # Utility is a weak historical signal, not a calibrated probability.
        return .95 * value + .05 * reader_score
    return value


def combined_priority(review, evidence, relevance=1., claim_verdict=None, *, reader_score=None):
    """Apply claim relevance to the entire score, including source quality."""
    combined = .7 * review + .3 * evidence["strength"] if evidence else review
    support = 1. if claim_verdict in (None, "supported") else .4
    return round(_with_reader(combined, reader_score) * relevance * support, 6)


def logistic(x):
    x = max(-60.0, min(60.0, float(x)))
    if x >= 0:
        return 1 / (1 + exp(-x))
    y = exp(x)
    return y / (1 + y)


def _freshness(age_hours):
    """A six-hour half-life plus a slower tail for older, well-sourced posts."""
    age = float(age_hours)
    if not isfinite(age):
        return 0.
    age = max(0.0, age)
    return .8 * 2 ** (-age / 6) + .2 / (1 + age / 48)


def _unit(value):
    return min(1., max(0., value)) if isfinite(value) else 0.


def growth_signal(velocity):
    """Weight recent measured growth most, reserving part for a five-minute sample."""
    if velocity is None:
        return 0.

    def rate_signal(rate):
        # Diminishing returns around 1,000 impressions per hour.
        return rate / (rate + 1000) if isfinite(rate) and rate > 0 else 0.

    # Before five minutes, per_hour estimates lifetime reach from a single
    # reading. Only recent_rate reflects independent observations then.
    sustained = rate_signal(velocity.per_hour) if velocity.state == "rising" else 0.
    recent = sustained if velocity.recent_rate is None else rate_signal(velocity.recent_rate)
    return (.7 * recent + .3 * sustained) * (.75 + .25 * _unit(velocity.acceleration))


def priority(*, age_hours, has_source_lead, has_reader_hint, context_complete,
             early_growth=False):
    """Return 0..1 priority from continuous, inspectable, non-exclusion signals."""
    growth = _unit(float(early_growth))
    score = (.45 * _freshness(age_hours) + .14 * bool(has_source_lead) + .09 * bool(has_reader_hint)
             + .14 * bool(context_complete) + .18 * growth)
    return round(score, 6)


def evaluation_signal(score):
    # The X evaluate response is a signed score on the order of units. Keep
    # the influence bounded and continuous, including for negative scores.
    return logistic(score / 2) if isfinite(score) else 0.0


def comparison_fraction(model_score, early_growth):
    """Reserve more comparison time for weaker drafts. Always allow a second contender."""
    confidence = logistic(model_score) if isfinite(model_score) else 0.
    return 1. - confidence * (.60 + .15 * _unit(early_growth))


def draft_priority(model_score, source_count, opened_count, evidence_supported,
                   context_complete, citation_match):
    """Combine writer score and review signals for ordering; never bypass send checks."""
    quality = evaluation_signal(float(model_score))
    coverage = min(1.0, max(0, opened_count) / max(1, source_count))
    return round(.35 * quality + .20 * coverage + .20 * bool(evidence_supported)
                 + .15 * bool(context_complete) + .10 * bool(citation_match), 6)


def publication_priority(review_priority, model_score, *, age_hours, early_growth, reader_score=None):
    """Order verified drafts without changing the signed X score or eligibility."""
    # Multiply the review so reach cannot erase a weak claim match. The
    # constant keeps older drafts and negative evaluations in contention.
    factor = (.37 + .40 * evaluation_signal(model_score)
              + .14 * _freshness(age_hours) + .09 * _unit(early_growth))
    return round(_unit(review_priority) * _with_reader(factor, reader_score), 6)


def research_priority(initial, outcome, evidence, model_score=None):
    """Local queue score even without a Note. Never substitute it for X's evaluation."""
    strength = (evidence or {}).get("strength", 0.)
    if type(strength) not in (int, float) or not 0 <= strength <= 1:
        strength = 0.
    # Retain some discovery value even when no page opened. Favor partial
    # corrections over a search that found no material dispute.
    progress = {"NO NOTE NEEDED": .05, "NOT ENOUGH EVIDENCE": .25,
                "error": .30, "DRAFT FAILED EVIDENCE CHECK": .45}.get(outcome, .35)
    if type(model_score) in (int, float) and isfinite(model_score):
        progress = .6 + .4 * evaluation_signal(model_score)
    value = .30 * initial + .45 * strength + .25 * progress
    return round(value * (.35 if outcome == "NO NOTE NEEDED" else 1.), 6)

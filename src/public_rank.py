"""Smooth pre-write ranking. Signals prioritize effort and never establish facts."""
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
    return dict(sources=count, quantity=round(quantity, 4), relevance=relevance,
                reliability=reliability, coverage=coverage, strength=round(strength, 4))


def combined_priority(review, evidence, relevance=1., claim_verdict=None, *, reader_score=None):
    """Apply claim relevance to the entire score, including source quality."""
    combined = .7 * review + .3 * evidence["strength"] if evidence else review
    if type(reader_score) in (float, int) and 0 <= reader_score <= 1:
        # Utility is a weak historical signal, not a calibrated probability.
        combined = .95 * combined + .05 * reader_score
    support = 1. if claim_verdict in (None, "supported") else .4
    return round(combined * relevance * support, 6)


def logistic(x):
    x = max(-60.0, min(60.0, float(x)))
    if x >= 0:
        return 1 / (1 + exp(-x))
    y = exp(x)
    return y / (1 + y)


def priority(*, age_hours, has_source_lead, has_reader_hint, context_complete,
             early_growth=False):
    """Return 0..1 priority from continuous, inspectable, non-exclusion signals."""
    age = float(age_hours)
    if not isfinite(age):
        age = 1e9
    # Distinguish the first few hours while retaining a long tail for older
    # posts with good sources. No age cutoff in the ranking function.
    age = max(0.0, age)
    freshness = .70 * logistic((72 - age) / 30) + .30 * logistic((8 - age) / 4)
    growth_value = float(early_growth)
    growth = max(0.0, min(1.0, growth_value)) if isfinite(growth_value) else 0.0
    score = (.45 * freshness + .18 * bool(has_source_lead) + .12 * bool(has_reader_hint)
             + .15 * bool(context_complete) + .10 * growth)
    return round(score, 6)


def evaluation_signal(score):
    # The X evaluate response is a signed score on the order of units. Keep
    # the influence bounded and continuous, including for negative scores.
    return logistic(score / 2) if isfinite(score) else 0.0


def draft_priority(model_score, source_count, opened_count, evidence_supported,
                   context_complete, citation_match):
    """Combine writer score and review signals for ordering; never bypass send checks."""
    quality = evaluation_signal(float(model_score))
    coverage = min(1.0, max(0, opened_count) / max(1, source_count))
    return round(.35 * quality + .20 * coverage + .20 * bool(evidence_supported)
                 + .15 * bool(context_complete) + .10 * bool(citation_match), 6)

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

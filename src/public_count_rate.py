"""Report observed Helpful Note volume and yield together, keeping missing labels visible."""

from collections import Counter


def count_and_rate(hits, total):
    return {
        "count": hits,
        "denominator": total,
        "rate": hits / total if total else None,
    }


def note_yield(statuses):
    counts = Counter(statuses)
    total = sum(counts.values())
    known = total - counts["unknown"]
    hits = counts["CRH"]
    return {
        "crh_per_published": count_and_rate(hits, total),
        "crh_per_known_status": count_and_rate(hits, known),
        "crnh": counts["CRNH"],
        "missing_status": counts["unknown"],
        "upper_rate_if_all_missing_helpful": (hits + counts["unknown"]) / total
        if total
        else None,
    }

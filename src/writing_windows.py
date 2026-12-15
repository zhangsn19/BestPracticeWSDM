"""Diagnostic only. X /2/notes/quota remains authoritative for live sends."""

from datetime import datetime, timedelta
from fractions import Fraction
from math import floor


def penalty(labels):
    decided = [s for s in labels if s in ("CRH", "CRNH")]
    five = decided[:5].count("CRNH")
    ten = decided[:10].count("CRNH")
    twenty = labels[:20].count("CRNH")
    cap = None
    if twenty > 2:
        if ten >= 8:
            cap = 2
        elif five >= 3:
            cap = 5
    return dict(nh_5_status=five, nh_10_status=ten, nh_20_all=twenty,
                resolved_in_10=min(10, len(decided)), penalty_limit=cap)


def net(labels):
    return Fraction(labels.count("CRH") - labels.count("CRNH"), len(labels)) if labels else None


def limit(recent, long, count_7d):
    if long < Fraction(5, 100):
        internal = 300 * max(recent, long)
    elif long < Fraction(10, 100):
        internal = 15 + 700 * (long - Fraction(5, 100))
    elif long < Fraction(15, 100):
        internal = 50 + 3000 * (long - Fraction(10, 100))
    elif long < Fraction(20, 100):
        internal = 200 + 6000 * (long - Fraction(15, 100))
    else:
        internal = 500
    return max(10, floor(min(Fraction(5 * count_7d, 7), internal)))


def ten_ratings(row):
    # Do not sum across overlapping rating models.
    counts = list(row["reported_recent_ratings_per_model"].values())
    if row["scoring_access"] is False or not counts or None in counts:
        return None
    if min(counts) >= 10:
        return True
    return False if max(counts) < 10 else None


def windows(rows, now):
    ordered = sorted(rows, key=lambda r: int(r["note_id"]), reverse=True)
    labels = [r["status"] for r in ordered]
    if not labels or any(s not in ("CRH", "CRNH", "NMR") for s in labels):
        return {"available": False, "reason": "empty_or_unknown_status"}
    resolved, unknown, count7 = [], 0, 0
    for row in ordered:
        age = now - datetime.fromisoformat(row["created_utc"])
        if age < timedelta(0):
            return {"available": False, "reason": "future_receipt"}
        count7 += age < timedelta(days=7)
        if age >= timedelta(days=14):
            continue
        if row["status"] != "NMR":
            resolved.append(row["status"])
        else:
            enough = ten_ratings(row)
            if enough:
                resolved.append("NMR")
            elif enough is None:
                unknown += 1
    recent, hundred = net(labels[:20]), net(labels[:100])
    # Extra qualifying NMR change the denominator only. An empty window
    # contributes no rate, so fall back to HR_100 in that scenario.
    # The low-rate branch also uses HR_R, so the extrema of the limit can
    # occur inside the range when HR_L crosses 5%. Check every denominator.
    numerator = resolved.count("CRH") - resolved.count("CRNH")
    rates = [Fraction(numerator, n) if n else None
             for n in range(len(resolved), len(resolved) + unknown + 1)]
    bounds = [max(hundred, r) if r is not None else hundred for r in rates]
    risk = penalty(labels)
    fixed = risk["penalty_limit"] or (10 if len(labels) < 50 else None)
    limits = [fixed or limit(recent, long, count7) for long in bounds]
    return dict(available=True, **risk, total=len(labels), count_7d=count7,
                hr_recent=float(recent), hr_100=float(hundred),
                hr_14d=float(rates[0]) if rates[0] is not None and not unknown else None,
                eligible_14d_known=len(resolved), nmr_14d_unknown=unknown,
                hr_long_range=[float(min(bounds)), float(max(bounds))],
                estimated_limit_range=[min(limits), max(limits)],
                if_next_submission_crnh=penalty(["CRNH", *labels]),
                scope="Guide estimate assuming full history. Use GET /2/notes/quota for the actual limit.")

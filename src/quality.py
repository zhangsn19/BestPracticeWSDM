"""Estimate per-submission quality from official joint outcomes and age-matched ratings."""

from hashlib import sha256
from math import comb, sqrt

REQUIRED = {"ClaimOpinion", "UrlValidity", "HarassmentAbuse"}
TARGET = 8
PUBLIC_AGE = 72 * 3600


def triple_high(note):
    rows = (note.get("test_result") or {}).get("evaluation_outcome") or []
    scores = {
        r.get("evaluator_type"): str(r.get("evaluator_score_bucket") or "").casefold()
        for r in rows
    }
    if any(scores.get(name) not in {"low", "medium", "high"} for name in REQUIRED):
        return None
    return int(all(scores[name] == "high" for name in REQUIRED))


def rating_label(value):
    key = "".join(c for c in (value or "").lower() if c.isalnum())
    return {
        "currentlyratedhelpful": "CRH",
        "helpful": "CRH",
        "crh": "CRH",
        "currentlyratednothelpful": "CRNH",
        "nothelpful": "CRNH",
        "crnh": "CRNH",
        "needsmoreratings": "NMR",
        "needsadditionalratings": "NMR",
        "nmr": "NMR",
    }.get(key)


def rate(values):
    observed = [n for n in values if n is not None]
    n, good = len(observed), sum(observed)
    result = {
        "submitted": len(values),
        "resolved": n,
        "pending_or_unknown": len(values) - n,
        "successful": good,
        "rate": None,
        "wilson95": None,
    }
    if n:
        z = 1.96
        p, scale = good / n, 1 + z * z / n
        center = (p + z * z / (2 * n)) / scale
        radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
        result.update(
            rate=p,
            wilson95=[
                round(max(0, center - radius), 4),
                round(min(1, center + radius), 4),
            ],
        )
    return result


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS quality_assignments (
            generation INTEGER, mode TEXT, post TEXT, arm TEXT, outcome TEXT, at REAL, generated INTEGER DEFAULT 0,
            PRIMARY KEY(generation,mode,post)
        );
        CREATE TABLE IF NOT EXISTS official_quality (
            mode TEXT, post TEXT, value INTEGER, rating TEXT, observed_age REAL,
            PRIMARY KEY(mode,post)
        );
    """)


def observe_receipt(db, note, mode, post, age):
    rating = rating_label((note.get("info") or {}).get("rating_status"))
    if mode == "test":
        value = triple_high(note)
    else:
        # Freeze the first observation in the 72–84h window. NMR at that age is zero
        # for this endpoint. A later CRH still counts in the official current-status report.
        if not PUBLIC_AGE <= age < PUBLIC_AGE + 12 * 3600 or rating is None:
            return
        value = int(rating == "CRH")
    if value is not None:
        statement = (
            "INSERT OR REPLACE INTO official_quality VALUES(?,?,?,?,?)"
            if mode == "test"
            else "INSERT OR IGNORE INTO official_quality VALUES(?,?,?,?,?)"
        )
        db.execute(
            statement,
            (mode, post, value, rating, age),
        )


def choose_arm(generation, mode, post):
    byte = sha256(f"{generation}/{mode}/{post}".encode()).digest()[0]
    return "challenger" if byte < (128 if mode == "test" else 51) else "incumbent"


def summary(db, generation, mode):
    result = {}
    for arm in ("incumbent", "challenger"):
        assigned, drafted = db.execute(
            """SELECT count(*),coalesce(sum(generated),0) FROM quality_assignments
            WHERE generation=? AND mode=? AND arm=?""",
            (generation, mode, arm),
        ).fetchone()
        rows = db.execute(
            """SELECT s.stage,q.value FROM quality_assignments a
            JOIN submissions s ON a.mode=s.mode AND a.post=s.post AND s.generation=a.generation
            LEFT JOIN official_quality q ON a.mode=q.mode AND a.post=q.post
            WHERE a.generation=? AND a.mode=? AND a.arm=? AND s.stage IN ('ready','sending','confirmed')
            ORDER BY a.at,a.post LIMIT ?""",
            (generation, mode, arm, TARGET),
        ).fetchall()
        result[arm] = {
            "assigned": assigned,
            "drafted_posts": drafted,
            "reserved": len(rows),
            **rate([value for stage, value in rows if stage == "confirmed"]),
        }
    return result


def quality_lift_p(control, challenger):
    # One-sided Fisher exact test for two equally sized cohorts.
    total_good = control + challenger
    ways = sum(
        comb(TARGET, k) * comb(TARGET, total_good - k)
        for k in range(challenger, min(TARGET, total_good) + 1)
        if total_good - k <= TARGET
    )
    return ways / comb(2 * TARGET, total_good)


def decision(cohorts, coverage):
    control, challenger = (cohorts[arm] for arm in ("incumbent", "challenger"))
    if min(control["resolved"], challenger["resolved"]) < TARGET:
        return None
    a, b = control["successful"], challenger["successful"]
    more_coverage = (
        coverage["wins"] > coverage["losses"] and coverage["one_sided_sign_p"] <= 0.05
    )
    better_quality = b > a and quality_lift_p(a, b) <= 0.05
    yield_ok = all(
        challenger["successful"] * control[key]
        >= control["successful"] * challenger[key]
        for key in ("assigned", "drafted_posts")
    )
    promote = (
        yield_ok
        and b >= a
        and coverage["wins"] >= coverage["losses"]
        and (more_coverage or better_quality)
    )
    return "promoted" if promote else "retained"

"""Estimate per-submission quality from official joint outcomes and age-matched ratings."""

from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from math import comb, sqrt
from statistics import median

REQUIRED = {"ClaimOpinion", "UrlValidity", "HarassmentAbuse"}
TARGET = 8
PUBLIC_AGE = 72 * 3600
PUBLIC_WEEK = 7 * 86400


def triple_high(note):
    rows = (note.get("test_result") or {}).get("evaluation_outcome") or []
    scores = {
        r.get("evaluator_type"): str(r.get("evaluator_score_bucket") or "").casefold()
        for r in rows
    }
    if any(scores.get(name) not in {"low", "medium", "high"} for name in REQUIRED):
        return None
    return int(all(scores[name] == "high" for name in REQUIRED))


def admission_window(notes):
    """X uses the latest 50 submitted test notes, including any still awaiting grades."""
    unique = {str(note["id"]): note for note in notes}
    recent = [unique[key] for key in sorted(unique, key=int, reverse=True)[:50]]
    buckets = Counter()
    pending = 0
    for note in recent:
        pending += triple_high(note) is None
        scores = {
            r.get("evaluator_type"): str(r.get("evaluator_score_bucket") or "").lower()
            for r in (note.get("test_result") or {}).get("evaluation_outcome") or []
        }
        buckets.update(scores.items())
    claim_high, claim_low = (
        buckets["ClaimOpinion", "high"],
        buckets["ClaimOpinion", "low"],
    )
    url_high, abuse_high = (
        buckets["UrlValidity", "high"],
        buckets["HarassmentAbuse", "high"],
    )
    complete = len(recent) == 50 and pending == 0
    return {
        "window_size": len(recent),
        "needed_to_fill_window": 50 - len(recent),
        "pending_or_unknown": pending,
        "claim_high": claim_high,
        "claim_low": claim_low,
        "url_high": url_high,
        "harassment_abuse_high": abuse_high,
        "criteria_met": (
            claim_high >= 15 and claim_low <= 15 and url_high >= 48 and abuse_high >= 49
        )
        if complete
        else None,
    }


def receipt_status(note):
    """X returns the current rating in status. Older receipts can nest it in info."""
    return note.get("status") or (note.get("info") or {}).get("rating_status") or "unknown"


def rating_label(value):
    key = "".join(c for c in (value or "").lower() if c.isalnum())
    return {
        "currentlyratedhelpful": "CRH",
        "ratedhelpful": "CRH",
        "helpful": "CRH",
        "crh": "CRH",
        "currentlyratednothelpful": "CRNH",
        "ratednothelpful": "CRNH",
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
        CREATE TABLE IF NOT EXISTS public_feed_impressions (
            post TEXT PRIMARY KEY, seen_at REAL NOT NULL, created REAL NOT NULL, impressions INTEGER
        );
        CREATE TABLE IF NOT EXISTS quality_assignments (
            generation INTEGER, mode TEXT, post TEXT, arm TEXT, outcome TEXT, at REAL, generated INTEGER DEFAULT 0,
            PRIMARY KEY(generation,mode,post)
        );
        CREATE TABLE IF NOT EXISTS official_quality (
            mode TEXT, post TEXT, value INTEGER, rating TEXT, observed_age REAL,
            PRIMARY KEY(mode,post)
        );
        CREATE TABLE IF NOT EXISTS quality_trial_receipts (
            generation INTEGER NOT NULL, mode TEXT NOT NULL, post TEXT NOT NULL, arm TEXT NOT NULL,
            note_id TEXT NOT NULL, digest TEXT NOT NULL, value INTEGER NOT NULL, rating TEXT,
            observed_age REAL NOT NULL, PRIMARY KEY(generation,mode,post)
        );
        CREATE TABLE IF NOT EXISTS first_public_crh (
            note_id TEXT PRIMARY KEY, observed_age REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS public_status_changes (
            sequence INTEGER PRIMARY KEY, note_id TEXT NOT NULL, rating TEXT NOT NULL, observed_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS public_status_changes_by_note ON public_status_changes(note_id,sequence);
        CREATE TABLE IF NOT EXISTS public_rating_receipts (
            note_id TEXT NOT NULL, post TEXT NOT NULL, digest TEXT NOT NULL, age_hours INTEGER NOT NULL,
            rating TEXT NOT NULL, observed_age REAL NOT NULL, PRIMARY KEY(note_id,digest,age_hours)
        );
        CREATE TABLE IF NOT EXISTS public_week_quality (
            post TEXT PRIMARY KEY, rating TEXT NOT NULL, observed_age REAL NOT NULL
        );
    """)


def record_public_status_changes(db, notes, observed_at):
    """Keep successive known X statuses for each formal Note ID, including pre-scoring notes."""
    ratings = defaultdict(set)
    for note in notes:
        rating = rating_label(receipt_status(note))
        if note.get("id") and rating:
            ratings[str(note["id"])].add(rating)
    # Overlapping pages may repeat a note. Conflicting known statuses within one
    # fetch have no reliable chronology. Wait for an unambiguous observation.
    for note_id, labels in ratings.items():
        if len(labels) == 1:
            rating, = labels
            db.execute("""
                INSERT INTO public_status_changes(note_id,rating,observed_at)
                SELECT ?,?,? WHERE (
                    SELECT rating FROM public_status_changes WHERE note_id=? ORDER BY sequence DESC LIMIT 1
                ) IS NOT ?
            """, (note_id, rating, observed_at, note_id, rating))


def public_status_history(db, *, include_notes=False):
    first, tracked, decisive, helpful, unhelpful = db.execute("""
        SELECT min(observed_at),count(DISTINCT note_id),
               count(DISTINCT CASE WHEN rating IN ('CRH','CRNH') THEN note_id END),
               count(DISTINCT CASE WHEN rating='CRH' THEN note_id END),
               count(DISTINCT CASE WHEN rating='CRNH' THEN note_id END)
        FROM public_status_changes
    """).fetchone()
    summary = {
        "first_observation_utc": datetime.fromtimestamp(first, UTC).isoformat() if first is not None else None,
        "notes_with_known_observations": tracked,
        "ever_observed_non_nmr": decisive,
        "ever_observed_crh": helpful,
        "ever_observed_crnh": unhelpful,
    }
    if include_notes:
        changes = defaultdict(list)
        for note_id, rating, at in db.execute("""
            SELECT note_id,rating,observed_at FROM public_status_changes
            WHERE note_id IN (SELECT note_id FROM public_status_changes WHERE rating IN ('CRH','CRNH'))
            ORDER BY note_id,sequence
        """):
            changes[note_id].append({"rating": rating, "observed_utc": datetime.fromtimestamp(at, UTC).isoformat()})
        summary["histories_with_non_nmr"] = dict(changes)
    return summary


def restore_trial_digests(db, events):
    """Recover missing test draft hashes from a quality decision followed by its X submission."""
    missing = {
        post: (gen, arm, policy, nid)
        for post, gen, arm, policy, nid in db.execute(
            """SELECT s.post,s.generation,s.arm,s.policy_id,s.note_id FROM submissions s
           JOIN quality_assignments a USING(mode,post,generation)
           WHERE s.mode='test' AND s.stage='confirmed' AND s.draft_digest IS NULL
             AND s.arm IN (a.arm,a.arm||'_revision') AND s.policy_id IS NOT NULL AND s.note_id IS NOT NULL"""
        )
    }
    if not missing:
        return 0
    generation = None
    drafts = defaultdict(set)
    decided = {}
    recovered = []
    for event in events:
        kind = event.get("event")
        if kind in ("batch", "started"):
            generation = (
                event.get("generation")
                if kind == "batch"
                and event.get("mode") == "test"
                and event.get("phase") == "quality"
                else None
            )
            drafts.clear()
            continue
        post = event.get("post_id")
        if event.get("mode") != "test" or post not in missing:
            continue
        gen, arm, policy, note_id = missing[post]
        stage = "rewrite" if arm.endswith("_revision") else "initial"
        if (
            kind == "draft_attempt"
            and gen == generation
            and event.get("stage") == stage
        ):
            if (
                event.get("policy_id") == policy
                and event.get("outcome") == "positive"
                and event.get("verified") is True
                and event.get("draft_hash")
            ):
                drafts[post].add(event["draft_hash"])
        elif kind == "decision":
            decided.pop(post, None)
            candidates = drafts.pop(post, set())
            if (
                gen == generation == event.get("generation")
                and event.get("outcome") == "positive"
                and len(candidates) == 1
            ):
                decided[post] = candidates.pop()
        elif (
            kind == "submitted"
            and post in decided
            and (gen, arm, note_id)
            == (event.get("generation"), event.get("arm"), str(event.get("note_id")))
        ):
            recovered.append((decided.pop(post), post, note_id))
    return db.executemany(
        "UPDATE submissions SET draft_digest=? WHERE mode='test' AND post=? AND note_id=? AND draft_digest IS NULL",
        recovered,
    ).rowcount


def observe_receipt(db, note, mode, post, age, *, digest=None):
    rating = rating_label(receipt_status(note))
    if mode == "test":
        value = triple_high(note)
    else:
        if rating == "CRH" and note.get("id"):
            db.execute(
                "INSERT OR IGNORE INTO first_public_crh VALUES(?,?)",
                (str(note["id"]), max(0.0, age)),
            )
        if rating and digest and note.get("id"):
            for landmark in (PUBLIC_AGE, PUBLIC_WEEK):
                if landmark <= age < landmark + 12 * 3600:
                    db.execute(
                        "INSERT OR IGNORE INTO public_rating_receipts VALUES(?,?,?,?,?,?)",
                        (str(note["id"]),post,digest,landmark // 3600,rating,age),
                    )
        if rating and PUBLIC_WEEK <= age < PUBLIC_WEEK + 12 * 3600:
            db.execute(
                "INSERT OR IGNORE INTO public_week_quality VALUES(?,?,?)",
                (post, rating, age),
            )
        # Freeze the first observation in the 72–84h window. NMR at that age is zero
        # for this endpoint. A later CRH still counts in the official current-status report.
        if not PUBLIC_AGE <= age < PUBLIC_AGE + 12 * 3600 or rating is None:
            return
        value = int(rating == "CRH")
    if value is not None:
        insert = "INSERT OR REPLACE" if mode == "test" else "INSERT OR IGNORE"
        db.execute(
            f"{insert} INTO official_quality VALUES(?,?,?,?,?)",
            (mode, post, value, rating, age),
        )
        if digest and note.get("id"):
            note_id = str(note["id"])
            db.execute(
                f"""{insert} INTO quality_trial_receipts
                    (generation,mode,post,arm,note_id,digest,value,rating,observed_age)
                    SELECT a.generation,a.mode,a.post,a.arm,?,?,?,?,? FROM quality_assignments a
                    JOIN submissions s USING(generation,mode,post)
                    WHERE a.mode=? AND a.post=? AND s.arm IN (a.arm,a.arm||'_revision')
                      AND s.draft_digest=? AND s.stage IN ('sending','confirmed')
                      AND (s.note_id=? OR (s.stage='sending' AND s.note_id IS NULL))""",
                (note_id, digest, value, rating, age, mode, post, digest, note_id),
            )


def choose_arm(generation, mode, post):
    byte = sha256(f"{generation}/{mode}/{post}".encode()).digest()[0]
    return "challenger" if byte < (128 if mode == "test" else 51) else "incumbent"


def snowflake_timestamp(identifier):
    return ((int(identifier) >> 22) + 1288834974657) / 1000


def weekly_prize_activity(db, start, end, now):
    """Count distinct confirmed formal Note IDs in the organizers' scoring weeks."""
    week_seconds = 7 * 86400
    required_notes = 35
    counts = Counter()
    for (note_id,) in db.execute("""SELECT DISTINCT note_id FROM submissions WHERE mode='public'
                    AND stage='confirmed' AND note_id IS NOT NULL"""):
        if str(note_id).isascii() and str(note_id).isdecimal():
            at = snowflake_timestamp(note_id)
            if start <= at < end and at <= now:
                counts[int((at - start) // week_seconds) + 1] += 1
    weeks = []
    for offset in range(0, int(end - start), week_seconds):
        begin = start + offset
        finish = min(begin + week_seconds, end)
        week = offset // week_seconds + 1
        remaining = max(0, required_notes - counts[week])
        period = "upcoming" if now < begin else ("closed" if now >= finish else "current")
        weeks.append({
            "week": week, "starts_utc": datetime.fromtimestamp(begin, UTC).date().isoformat(),
            "period": period, "confirmed_public_notes": counts[week], "notes_short_of_target": remaining,
        })
    met = sum(w["notes_short_of_target"] == 0 for w in weeks)
    open_weeks = sum(w["period"] != "closed" and w["notes_short_of_target"] > 0 for w in weeks)
    return {
        "required_notes_per_week": required_notes, "required_weeks": 6, "weeks_met": met,
        "additional_qualifying_weeks_needed": max(0, 6 - met),
        "unmet_weeks_still_open_or_upcoming": open_weeks,
        "requirement_met": met >= 6, "weeks": weeks,
        "rule": "https://wsdmcup2027.github.io/",
    }


def scoring_progress(db, start, end):
    rows = []
    for note_id, rating, observed_age in db.execute(
        """
        SELECT s.note_id,s.rating,f.observed_age FROM submissions s
        LEFT JOIN first_public_crh f ON f.note_id=s.note_id
        WHERE s.mode='public' AND s.stage='confirmed' AND s.note_id IS NOT NULL
        """
    ):
        if str(note_id).isascii() and str(note_id).isdecimal():
            created_at = snowflake_timestamp(note_id)
            if start <= created_at < end:
                rows.append((created_at, rating, observed_age))
    delays = [age / 3600 for _, _, age in rows if age is not None]
    weeks = Counter(int((at - start) // (7 * 86400)) + 1 for at, _, _ in rows)
    return {
        "submitted": len(rows),
        "latest_known_crh": sum(rating_label(r) == "CRH" for _, r, _ in rows),
        "ever_observed_crh": len(delays),
        "median_hours_to_first_observed_crh": round(median(delays), 2)
        if delays
        else None,
        "submissions_per_competition_week": dict(sorted(weeks.items())),
    }


def test_submission_age(db):
    """Check which confirmed test notes met the public writer's post-age limit."""
    groups = {"under_8h": [], "8h_to_under_24h": [], "24h_or_more": [], "unknown": []}
    sources = Counter()
    for post, created, at, grade in db.execute(
        """SELECT s.post,s.created,s.at,q.value FROM submissions s LEFT JOIN official_quality q USING(mode,post)
           WHERE s.mode='test' AND s.stage='confirmed' AND s.note_id IS NOT NULL"""
    ):
        if created is not None:
            sources["post_created_at"] += 1
        elif post.isdecimal() and int(post) >= 1 << 22:
            created = snowflake_timestamp(post)
            sources["post_snowflake"] += 1
        else:
            sources["unavailable"] += 1
        age = at - created if at is not None and created is not None else -1
        if age < 0:
            band = "unknown"
        elif age < 8 * 3600:
            band = "under_8h"
        elif age < 24 * 3600:
            band = "8h_to_under_24h"
        else:
            band = "24h_or_more"
        groups[band].append(grade)
    return {"post_time_sources": dict(sources), "three_high_by_age": {band: rate(labels) for band, labels in groups.items()}}


def week_followup(db, start, end, now):
    rows = db.execute(
        """
        SELECT s.policy_id,q.rating,w.rating FROM submissions s
        LEFT JOIN official_quality q ON s.post=q.post AND q.mode='public'
        LEFT JOIN public_week_quality w ON s.post=w.post
        WHERE s.stage='confirmed' AND s.mode='public' AND s.at>=? AND s.at<? AND s.at<=?
        ORDER BY s.policy_id
    """,
        (start, end, now - PUBLIC_WEEK),
    ).fetchall()
    transitions = Counter((early, late) for _, early, late in rows if early and late)
    by_policy = {}
    for policy, _, late in rows:
        by_policy.setdefault(policy or "unknown", []).append(
            None if late is None else int(late == "CRH")
        )
    return {
        "seven_day_crh": rate(
            [None if late is None else int(late == "CRH") for _, _, late in rows]
        ),
        "matched_72h_and_7d": sum(transitions.values()),
        "transitions": [
            {"at_72h": a, "at_7d": b, "notes": n}
            for (a, b), n in sorted(transitions.items())
        ],
        "seven_day_crh_by_policy": {
            policy: rate(values) for policy, values in by_policy.items()
        },
    }


def crh_by_post_age_at_writing(db, start, end, now):
    """Compare 72-hour outcomes by the original post's age at public submission."""
    rows = db.execute(
        """SELECT s.at-s.created AS age,q.value FROM submissions s
           LEFT JOIN official_quality q ON q.mode='public' AND q.post=s.post
           WHERE s.mode='public' AND s.stage='confirmed' AND s.at>=? AND s.at<?
             AND s.at<=?""",
        (start, end, now - PUBLIC_AGE),
    )
    groups = {}
    for age, value in rows:
        if age is None or age < 0:
            band = "unknown"
        elif age < 3600:
            band = "under_1h"
        elif age < 4 * 3600:
            band = "1_to_under_4h"
        elif age < 8 * 3600:
            band = "4_to_under_8h"
        else:
            band = "8h_or_more"
        groups.setdefault(band, []).append(value)
    return {band: rate(values) for band, values in groups.items()}


def crh_by_initial_impressions(db, start, end, now):
    """Use only the first pre-research observation and the note's frozen 72h outcome."""
    rows = db.execute(
        """SELECT i.impressions,i.seen_at-i.created,q.rating
           FROM submissions s LEFT JOIN public_feed_impressions i ON i.post=s.post AND i.seen_at<=s.at
           LEFT JOIN official_quality q ON q.post=s.post AND q.mode='public'
           WHERE s.mode='public' AND s.stage='confirmed' AND s.at>=? AND s.at<? AND s.at<=?""",
        (start, end, now - PUBLIC_AGE),
    )
    groups = {}
    for impressions, age, rating in rows:
        if impressions is None:
            band = "unknown"
        elif impressions < 10000:
            band = "under_10k"
        elif impressions < 100000:
            band = "10k_to_under_100k"
        else:
            band = "100k_or_more"
        ratings, ages = groups.setdefault(band, (Counter(), []))
        ratings[rating or "unknown"] += 1
        if age is not None and age >= 0:
            ages.append(age / 3600)
    report = {}
    for band, (ratings, ages) in groups.items():
        observed = ratings.total() - ratings["unknown"]
        report[band] = {
            "mature_submissions": ratings.total(),
            "observed_at_72h": observed,
            "rating_counts": dict(ratings),
            "crh_per_observed_rating": ratings["CRH"] / observed if observed else None,
            "median_post_age_hours_at_observation": round(median(ages), 2) if ages else None,
        }
    return report


def rating_reasons(notes):
    """Aggregate a single receipt snapshot within each X model and factor bucket."""
    visible = 0
    groups = {}
    for note in notes:
        scoring = note.get("scoring_status") or {}
        if scoring.get("has_access") is not True:
            continue
        visible += 1
        for model in scoring.get("rating_counts_per_model") or []:
            name = model.get("model_name")
            if not name:
                continue
            for factor in ("negative", "neutral", "positive"):
                bucket = (model.get("value") or {}).get(
                    factor + "_factor_bucket_counts"
                )
                if not isinstance(bucket, dict):
                    continue
                totals = groups.setdefault(
                    (name, factor),
                    {
                        "notes_reporting_bucket": 0,
                        "votes": Counter(),
                        "helpful_tag_counts": Counter(),
                        "not_helpful_tag_counts": Counter(),
                    },
                )
                totals["notes_reporting_bucket"] += 1
                for field in (
                    "helpful_count",
                    "somewhat_helpful_count",
                    "not_helpful_count",
                ):
                    if type(bucket.get(field)) is int:
                        totals["votes"][field] += bucket[field]
                for field in ("helpful_tag_counts", "not_helpful_tag_counts"):
                    for item in bucket.get(field) or []:
                        if item.get("tag_name") and type(item.get("tag_count")) is int:
                            totals[field][item["tag_name"]] += item["tag_count"]
    return {
        "notes": len(notes),
        "notes_with_access": visible,
        "groups": [
            {
                "rating_model": name,
                "factor": factor,
                "notes_reporting_bucket": data["notes_reporting_bucket"],
                "votes": dict(data["votes"]),
                "helpful_tag_counts": dict(data["helpful_tag_counts"].most_common(5)),
                "not_helpful_tag_counts": dict(
                    data["not_helpful_tag_counts"].most_common(5)
                ),
            }
            for (name, factor), data in sorted(groups.items())
        ],
    }


def summary(db, generation, mode):
    result = {}
    for arm in ("incumbent", "challenger"):
        assigned, drafted = db.execute(
            """SELECT count(*),coalesce(sum(generated),0) FROM quality_assignments
            WHERE generation=? AND mode=? AND arm=?""",
            (generation, mode, arm),
        ).fetchone()
        rows = db.execute(
            """SELECT s.stage,q.value,q.rating FROM quality_assignments a
            JOIN submissions s ON a.mode=s.mode AND a.post=s.post AND s.generation=a.generation
            LEFT JOIN quality_trial_receipts q ON q.generation=a.generation AND q.mode=a.mode
                AND q.post=a.post AND q.arm=a.arm AND q.note_id=s.note_id AND q.digest=s.draft_digest
            WHERE a.generation=? AND a.mode=? AND a.arm=? AND s.arm IN (a.arm,a.arm||'_revision')
                AND s.stage IN ('ready','sending','confirmed')
            ORDER BY a.at,a.post LIMIT ?""",
            (generation, mode, arm, TARGET),
        ).fetchall()
        result[arm] = {
            "assigned": assigned,
            "drafted_posts": drafted,
            "reserved": len(rows),
            **rate([value for stage, value, _ in rows if stage == "confirmed"]),
        }
        if mode == "public":
            result[arm]["ratings_at_72h"] = dict(Counter(
                rating for stage, value, rating in rows if stage == "confirmed" and value is not None
            ))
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
        b > 0
        and yield_ok
        and b >= a
        and coverage["wins"] >= coverage["losses"]
        and (more_coverage or better_quality)
    )
    return "promoted" if promote else "retained"

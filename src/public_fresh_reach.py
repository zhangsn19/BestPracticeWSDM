"""Measure early reach on eligible posts and test an extra search on unresolved high-reach posts."""

from collections import Counter, defaultdict
from hashlib import sha256

from public_evidence_retry import OUTCOMES
from quality import PUBLIC_AGE, PUBLIC_WEEK, snowflake_timestamp

FRESH = 4 * 3600
HIGH = 100_000
PHASE = "fresh_reach_extra_v1"


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS public_early_reach(
            post TEXT PRIMARY KEY, observed REAL NOT NULL, impressions INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS public_reach_trials(
            post TEXT PRIMARY KEY, model TEXT NOT NULL, generation INTEGER NOT NULL,
            policy TEXT NOT NULL, at REAL NOT NULL, arm TEXT NOT NULL,
            outcome TEXT, drafted INTEGER NOT NULL DEFAULT 0);
    """)


def fresh_high(post, at):
    return (
        0 <= at - post.created_at.timestamp() < FRESH
        and post.impression_count is not None
        and post.impression_count >= HIGH
    )


def observe(db, posts, at):
    # Only count competition arrivals. A row is the first *observed* threshold crossing.
    rows = [
        (at, p.post.impression_count, p.post.post_id, at)
        for p in posts
        if fresh_high(p.post, at)
    ]
    with db:
        db.execute(
            "INSERT OR IGNORE INTO state VALUES('fresh_reach_polling_since',?)",
            (str(at),),
        )
        db.executemany(
            """INSERT OR IGNORE INTO public_early_reach
            SELECT post,?,? FROM public_feed_impressions WHERE post=? AND seen_at<=?""",
            rows,
        )


def extra_trial(db, model, visible, now, start, generation, policy):
    """Assign a fresh high-reach post once. A control continues receiving ordinary service."""
    active = {pid for pid, context in visible.items() if fresh_high(context.post, now)}
    if not active:
        return None
    rows = db.execute(
        """SELECT t.post,t.generation,t.policy FROM public_reach_trials t
        WHERE t.model=? AND t.arm='search' AND t.outcome IS NULL
        AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=t.post)
        ORDER BY t.at,t.post""",
        (model,),
    )
    for pid, gen, saved in rows:
        if pid in active:
            return pid, "search", gen, saved
    candidates = db.execute(
        """SELECT p.post FROM public_post_priority p
        JOIN public_early_reach h USING(post)
        JOIN work w ON w.post=p.post AND w.mode='public/'||p.model AND w.retry_at IS NULL
        LEFT JOIN public_evidence_retry e ON e.post=p.post
        WHERE p.model=? AND p.trial_id IS NULL AND p.level>=1 AND h.observed<=?
          AND p.first_outcome IN (?,?, 'nonpositive')
          AND (e.post IS NULL OR e.outcome IN (?,?,'nonpositive'))
          AND NOT EXISTS(SELECT 1 FROM public_shadow_rechecks c WHERE c.post=p.post AND
                         (c.outcome IS NULL OR c.outcome NOT IN (?,?,'nonpositive')))
          AND NOT EXISTS(SELECT 1 FROM quality_assignments q WHERE q.post=p.post AND q.mode='public')
          AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.post=p.post AND s.mode='public')
          AND NOT EXISTS(SELECT 1 FROM public_reach_trials t WHERE t.post=p.post)
        ORDER BY h.observed,p.seq""",
        (model, now, *OUTCOMES, *OUTCOMES, *OUTCOMES),
    )
    pid = next((row[0] for row in candidates if row[0] in active), None)
    if pid is None:
        return None
    with db:
        n = db.execute(
            "SELECT count(*) FROM public_reach_trials WHERE model=? AND (at>=?)=?",
            (model, start, now >= start),
        ).fetchone()[0]
        seed = f"{PHASE}/{model}/{now >= start}/{n // 2}"
        arm = ("usual", "search")[(sha256(seed.encode()).digest()[0] + n) % 2]
        db.execute(
            "INSERT INTO public_reach_trials(post,model,generation,policy,at,arm) VALUES(?,?,?,?,?,?)",
            (pid, model, generation, policy, now, arm),
        )
    return pid, arm, generation, policy


def finish(db, post, draft):
    db.execute(
        """UPDATE public_reach_trials SET outcome=?,drafted=?
               WHERE post=? AND arm='search' AND outcome IS NULL""",
        (draft.outcome, bool(draft.note or draft.generated), post),
    )


def metrics(db, start, end, now):
    first_poll = db.execute(
        "SELECT value FROM state WHERE key='fresh_reach_polling_since'"
    ).fetchone()
    since = float(first_poll[0]) if first_poll else None
    intake = defaultdict(lambda: defaultdict(Counter))
    for (
        seen,
        created,
        impressions,
        crossed,
        drafted,
        stage,
        note_id,
        early,
        week,
    ) in db.execute(
        """
        SELECT i.seen_at,i.created,i.impressions,h.observed,a.drafted,s.stage,s.note_id,r.rating,w.rating
        FROM public_feed_impressions i LEFT JOIN public_early_reach h USING(post)
        LEFT JOIN (SELECT post,max(drafted) drafted FROM public_attempts GROUP BY post) a USING(post)
        LEFT JOIN submissions s ON s.post=i.post AND s.mode='public'
        LEFT JOIN public_rating_receipts r ON r.note_id=s.note_id AND r.post=s.post AND r.digest=s.draft_digest AND r.age_hours=72
        LEFT JOIN public_rating_receipts w ON w.note_id=s.note_id AND w.post=s.post AND w.digest=s.draft_digest AND w.age_hours=168
        WHERE i.seen_at<?""",
        (end,),
    ):
        period = "before_scoring" if seen < start else "scoring_window"
        age = seen - created
        age_band = (
            "under_4h"
            if 0 <= age < FRESH
            else "4_to_8h"
            if FRESH <= age < 8 * 3600
            else "unknown_age"
        )
        reach = (
            "missing"
            if impressions is None
            else "100k_plus"
            if impressions >= HIGH
            else "under_100k"
        )
        c = intake[period][age_band + "/" + reach]
        published = None
        if stage == "confirmed" and str(note_id).isascii() and str(note_id).isdecimal():
            published = snowflake_timestamp(note_id)
        published_early = published is not None and 0 <= published - created < FRESH
        c.update(
            arrivals=1,
            arrivals_since_monitoring=int(since is not None and seen >= since),
            attempted=int(drafted is not None),
            drafted=int(bool(drafted)),
            confirmed=int(stage == "confirmed"),
            confirmed_missing_publication_age=int(
                stage == "confirmed" and published is None
            ),
            confirmed_before_4h=int(published_early),
            confirmed_before_4h_with_observed_100k=int(
                published_early
                and (
                    (
                        seen <= published
                        and impressions is not None
                        and impressions >= HIGH
                    )
                    or (crossed is not None and crossed <= published)
                )
            ),
            observed_later_at_100k_before_4h=int(
                crossed is not None
                and crossed > seen
                and impressions is not None
                and impressions < HIGH
            ),
            rated_72h=int(early is not None),
            crh_72h=int(early == "CRH"),
            rated_168h=int(week is not None),
            crh_168h=int(week == "CRH"),
        )
    arms = defaultdict(Counter)
    for (
        model,
        at,
        arm,
        result,
        drafted,
        created,
        stage,
        source,
        submitted,
        early,
        week,
    ) in db.execute("""
        SELECT t.model,t.at,t.arm,t.outcome,t.drafted,i.created,s.stage,s.arm,s.at,r.rating,w.rating
        FROM public_reach_trials t JOIN public_feed_impressions i USING(post)
        LEFT JOIN submissions s ON s.post=t.post AND s.mode='public'
        LEFT JOIN public_rating_receipts r ON r.note_id=s.note_id AND r.post=s.post AND r.digest=s.draft_digest AND r.age_hours=72
        LEFT JOIN public_rating_receipts w ON w.note_id=s.note_id AND w.post=s.post AND w.digest=s.draft_digest AND w.age_hours=168"""):
        c = arms[model, "before_scoring" if at < start else "scoring_window", arm]
        confirmed = stage == "confirmed" and submitted is not None and submitted >= at
        c.update(
            assigned=1,
            extra_searches=int(result not in (None, "expired_before_search")),
            extra_drafts=drafted,
            search_reserved_unfinished=int(
                arm == "search" and result is None and now < created + FRESH
            ),
            search_window_elapsed_without_result=int(
                arm == "search" and result is None and now >= created + FRESH
            ),
            confirmed=int(confirmed),
            confirmed_from_extra=int(confirmed and source == PHASE + "/search"),
        )
        for hours, horizon, rating in (
            (72, PUBLIC_AGE, early),
            (168, PUBLIC_WEEK, week),
        ):
            if now < min(end, created + 8 * 3600) + horizon + 12 * 3600:
                c[f"pending_{hours}h"] += 1
                continue
            c[f"mature_{hours}h"] += 1
            c[f"confirmed_{hours}h"] += int(confirmed)
            if confirmed and rating:
                c[f"{rating}_{hours}h"] += 1
            elif stage in ("ready", "sending", "confirmed"):
                c[f"missing_{hours}h"] += 1
            else:
                c[f"no_submission_{hours}h"] += 1
    return {
        "early_reach_polling_since": since,
        "by_first_observation": dict(intake),
        "trial": [
            {"model": m, "period": p, "arm": a, **c}
            for (m, p, a), c in sorted(arms.items())
        ],
    }

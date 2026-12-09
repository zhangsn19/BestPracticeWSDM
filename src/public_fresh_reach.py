"""Measure early reach on eligible posts and test an extra search on unresolved high-reach posts."""

from collections import Counter, defaultdict
from hashlib import sha256
from statistics import median

from public_evidence_retry import OUTCOMES
from quality import PUBLIC_AGE, PUBLIC_WEEK, snowflake_timestamp

FRESH = 4 * 3600
HIGH = 100_000
PHASE = "fresh_reach_extra_v1"
READING_WINDOW = 600


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS public_early_reach(
            post TEXT PRIMARY KEY, observed REAL NOT NULL, impressions INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS published_post_impressions(
            note_id TEXT NOT NULL, hours INTEGER NOT NULL, observed REAL NOT NULL,
            impressions INTEGER NOT NULL, PRIMARY KEY(note_id,hours));
        CREATE TABLE IF NOT EXISTS published_reach_lookups(
            note_id TEXT NOT NULL, hours INTEGER NOT NULL, requested REAL NOT NULL,
            completed REAL NOT NULL, outcome TEXT NOT NULL, PRIMARY KEY(note_id,hours,requested));
        CREATE TABLE IF NOT EXISTS public_reach_trials(
            post TEXT PRIMARY KEY, model TEXT NOT NULL, generation INTEGER NOT NULL,
            policy TEXT NOT NULL, at REAL NOT NULL, arm TEXT NOT NULL,
            outcome TEXT, drafted INTEGER NOT NULL DEFAULT 0);
    """)
    columns = {row[1] for row in db.execute("PRAGMA table_info(published_post_impressions)")}
    if "requested" not in columns:
        db.execute("ALTER TABLE published_post_impressions ADD COLUMN requested REAL")
    if "source" not in columns:
        db.execute("ALTER TABLE published_post_impressions ADD COLUMN source TEXT NOT NULL DEFAULT 'feed'")
    if "entry" not in {
        r[1] for r in db.execute("PRAGMA table_info(public_reach_trials)")
    }:
        db.execute(
            "ALTER TABLE public_reach_trials ADD COLUMN entry TEXT NOT NULL DEFAULT 'ordinary'"
        )


def fresh_high(post, at):
    return (
        0 <= at - post.created_at.timestamp() < FRESH
        and post.impression_count is not None
        and post.impression_count >= HIGH
    )


def intake_signal(impressions, age):
    pace = impressions * FRESH >= HIGH * age
    volume = impressions >= HIGH / 2
    return {
        (True, True): "both", (True, False): "pace_only",
        (False, True): "volume_only", (False, False): "neither",
    }[pace, volume]


def observe(db, posts, at, *, requested=None):
    # Only count competition arrivals. A row is the first *observed* threshold crossing.
    rows = [
        (at, p.post.impression_count, p.post.post_id, at)
        for p in posts
        if fresh_high(p.post, at)
    ]
    with db:
        observe_published(db, posts, at, requested)
        db.execute(
            "INSERT OR IGNORE INTO state VALUES('fresh_reach_polling_since',?)",
            (str(at),),
        )
        db.executemany(
            """INSERT OR IGNORE INTO public_early_reach
            SELECT post,?,? FROM public_feed_impressions WHERE post=? AND seen_at<=?""",
            rows,
        )


def observe_published(db, posts, at, requested=None):
    since = db.execute("SELECT value FROM state WHERE key='published_reach_since'").fetchone()
    if since is None:
        db.execute("INSERT INTO state VALUES('published_reach_since',?)", (str(at),))
    monitoring_since = float(since[0]) if since else at
    counts = {p.post.post_id: p.post.impression_count for p in posts
              if p.post.impression_count is not None}
    if not counts:
        return
    marks = ",".join("?" for _ in counts)
    readings = []
    for post, nid in db.execute(
        f"""SELECT post,note_id FROM submissions WHERE mode='public' AND stage='confirmed'
            AND post IN ({marks})""", tuple(counts)
    ):
        if not str(nid).isascii() or not str(nid).isdecimal():
            continue
        published = snowflake_timestamp(nid)
        if published < monitoring_since:
            continue
        request_time = at if requested is None else requested
        for hours in (0, 4):
            window_start = published + hours * 3600
            if window_start <= request_time <= at < window_start + READING_WINDOW:
                readings.append((nid, hours, at, counts[post], requested))
    db.executemany("""INSERT OR IGNORE INTO published_post_impressions
                   (note_id,hours,observed,impressions,requested) VALUES(?,?,?,?,?)""", readings)


def after_publication(db, start, end, now):
    since = db.execute("SELECT value FROM state WHERE key='published_reach_since'").fetchone()
    if since is None:
        return {"monitoring_since": None, "periods": {}}
    since = float(since[0])
    periods = defaultdict(Counter)
    deltas = defaultdict(list)
    grades = defaultdict(lambda: defaultdict(Counter))
    previous = invalid_id = 0
    for nid, first, last, rating, rating_age in db.execute(
        """SELECT s.note_id,b.impressions,f.impressions,r.rating,r.observed_age FROM submissions s
           LEFT JOIN published_post_impressions b ON b.note_id=s.note_id AND b.hours=0 AND b.observed<=?
           LEFT JOIN published_post_impressions f ON f.note_id=s.note_id AND f.hours=4 AND f.observed<=?
           LEFT JOIN public_rating_receipts r ON r.note_id=s.note_id AND r.post=s.post
                  AND r.digest=s.draft_digest AND r.age_hours=72
           WHERE s.mode='public' AND s.stage='confirmed'""", (now, now)
    ):
        if not str(nid).isascii() or not str(nid).isdecimal():
            invalid_id += 1
            continue
        published = snowflake_timestamp(nid)
        if published > now or published >= end:
            continue
        if published < since:
            previous += 1
            continue
        period = "before_scoring" if published < start else "scoring_window"
        c = periods[period]
        c["confirmed"] += 1
        age = now - published
        if first is None:
            c["awaiting_baseline" if age < READING_WINDOW else "missing_baseline"] += 1
        elif last is None:
            c["awaiting_followup" if age < 4*3600 + READING_WINDOW else "missing_followup"] += 1
        elif last < first:
            c["counter_decreased"] += 1
        else:
            gain = last - first
            deltas[period].append(gain)
            c["paired"] += 1
            band = "gained_100k" if gain >= HIGH else "gained_under_100k"
            status = "awaiting_72h_receipt" if age < PUBLIC_AGE + 12*3600 else "missing_72h_receipt"
            if rating_age is not None and rating_age <= age:
                status = rating
            grades[period][band][status] += 1
    lookups = {}
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='published_reach_lookups'").fetchone():
        for hours, outcome, attempts, notes in db.execute(
            """SELECT hours,outcome,count(*),count(DISTINCT note_id) FROM published_reach_lookups
               WHERE completed<=? GROUP BY hours,outcome""", (now,)
        ):
            lookups.setdefault(str(hours), {})[outcome] = {"attempts": attempts, "notes": notes}
    return {
        "monitoring_since": since, "published_before_monitoring": previous,
        "missing_publication_time": invalid_id, "direct_lookups_by_note_age_hours": lookups,
        "periods": {p: {"coverage": c, "median_impression_gain": median(deltas[p]) if deltas[p] else None,
                        "ratings_by_gain": dict(grades[p])} for p, c in periods.items()},
    }


def pending_searches(db, model, now):
    return db.execute(
        """SELECT t.post,t.generation,t.policy FROM public_reach_trials t
        JOIN public_feed_impressions i USING(post)
        WHERE t.model=? AND t.arm='search' AND t.outcome IS NULL
        AND i.created>? AND i.created<=?
        AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=t.post)
        ORDER BY t.at,t.post""",
        (model, now - FRESH, now),
    )


def candidates(db, model, now):
    """A completed comparison can release a post that did not receive its research slot."""
    return db.execute(
        """SELECT p.post,CASE WHEN t.id IS NOT NULL THEN 'unchosen_in_completed_pair'
                  WHEN EXISTS(SELECT 1 FROM quality_assignments q WHERE q.mode='public' AND q.post=p.post)
                  THEN 'skipped_quality' ELSE 'ordinary' END AS entry
        FROM public_post_priority p
        JOIN public_feed_impressions i USING(post)
        JOIN public_early_reach h USING(post)
        JOIN work w ON w.post=p.post AND w.mode='public/'||p.model AND w.retry_at IS NULL
        LEFT JOIN public_evidence_retry e ON e.post=p.post
        LEFT JOIN public_priority_trials t ON t.id=p.trial_id AND t.model=p.model
        WHERE p.model=? AND i.created>? AND i.created<=? AND p.level>=1 AND h.observed<=?
          AND (p.trial_id IS NULL OR (t.pick!=p.post AND t.outcome IS NOT NULL))
          AND p.first_outcome IN (?,?, 'nonpositive')
          AND (e.post IS NULL OR e.outcome IN (?,?,'nonpositive'))
          AND NOT EXISTS(SELECT 1 FROM public_shadow_rechecks c WHERE c.post=p.post AND
                         (c.outcome IS NULL OR c.outcome NOT IN (?,?,'nonpositive')))
          AND NOT EXISTS(SELECT 1 FROM public_revision_cases c WHERE c.post=p.post
                         AND c.original IS NOT NULL AND (c.outcome IS NULL OR c.outcome='error'))
          AND NOT EXISTS(SELECT 1 FROM quality_assignments q WHERE q.post=p.post
                         AND q.mode='public' AND q.outcome IS NOT 'skipped')
          AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.post=p.post AND s.mode='public')
          AND NOT EXISTS(SELECT 1 FROM public_reach_trials t WHERE t.post=p.post)
        ORDER BY h.observed,p.seq""",
        (model, now - FRESH, now, now, *OUTCOMES, *OUTCOMES, *OUTCOMES),
    )


def extra_trial(db, model, visible, now, start, generation, policy):
    """Assign a fresh high-reach post once. A control continues receiving ordinary service."""
    active = {pid for pid, context in visible.items() if fresh_high(context.post, now)}
    if not active:
        return None
    for pid, gen, saved in pending_searches(db, model, now):
        if pid in active:
            return pid, "search", gen, saved
    candidate = next((r for r in candidates(db, model, now) if r[0] in active), None)
    if candidate is None:
        return None
    pid, entry = candidate
    with db:
        n = db.execute(
            "SELECT count(*) FROM public_reach_trials WHERE model=? AND (at>=?)=? AND entry=?",
            (model, start, now >= start, entry),
        ).fetchone()[0]
        seed = f"{PHASE}/{model}/{now >= start}/{n // 2}"
        if entry != "ordinary":
            seed += "/" + entry
        arm = ("usual", "search")[(sha256(seed.encode()).digest()[0] + n) % 2]
        db.execute(
            "INSERT INTO public_reach_trials(post,model,generation,policy,at,arm,entry) VALUES(?,?,?,?,?,?,?)",
            (pid, model, generation, policy, now, arm, entry),
        )
    return pid, arm, generation, policy


def finish(db, post, draft):
    db.execute(
        """UPDATE public_reach_trials SET outcome=?,drafted=?
               WHERE post=? AND arm='search' AND outcome IS NULL""",
        (draft.outcome, bool(draft.note or draft.generated), post),
    )


def intake_metrics(db, start, end, now):
    first_poll = db.execute(
        "SELECT value FROM state WHERE key='fresh_reach_polling_since'"
    ).fetchone()
    since = float(first_poll[0]) if first_poll else None
    intake = defaultdict(lambda: defaultdict(Counter))
    by_signal = defaultdict(lambda: defaultdict(Counter))
    hot_posts = defaultdict(lambda: defaultdict(Counter))
    minutes_left = defaultdict(list)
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
        FROM public_feed_impressions i LEFT JOIN public_early_reach h ON h.post=i.post AND h.observed<=?
        LEFT JOIN (SELECT post,max(drafted) drafted FROM public_attempts GROUP BY post) a USING(post)
        LEFT JOIN submissions s ON s.post=i.post AND s.mode='public'
        LEFT JOIN public_rating_receipts r ON r.note_id=s.note_id AND r.post=s.post AND r.digest=s.draft_digest AND r.age_hours=72 AND s.at+r.observed_age<=?
        LEFT JOIN public_rating_receipts w ON w.note_id=s.note_id AND w.post=s.post AND w.digest=s.draft_digest AND w.age_hours=168 AND s.at+w.observed_age<=?
        WHERE i.seen_at<? AND i.seen_at<=?""",
        (now, now, now, end, now),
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
        published = None
        if stage == "confirmed" and str(note_id).isascii() and str(note_id).isdecimal():
            published = snowflake_timestamp(note_id)
        published_early = published is not None and 0 <= published - created < FRESH
        counts = {
            "arrivals": 1,
            "arrivals_since_monitoring": int(since is not None and seen >= since),
            "attempted": int(drafted is not None),
            "drafted": int(bool(drafted)),
            "confirmed": int(stage == "confirmed"),
            "confirmed_missing_publication_age": int(
                stage == "confirmed" and published is None
            ),
            "confirmed_before_4h": int(published_early),
            "confirmed_before_4h_with_observed_100k": int(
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
            "observed_later_at_100k_before_4h": int(
                crossed is not None
                and crossed > seen
                and impressions is not None
                and impressions < HIGH
            ),
            "rated_72h": int(early is not None),
            "crh_72h": int(early == "CRH"),
            "rated_168h": int(week is not None),
            "crh_168h": int(week == "CRH"),
        }
        intake[period][age_band + "/" + reach].update(counts)
        if age_band == "under_4h":
            if reach == "100k_plus":
                signal, observed = "already_high", seen
            elif crossed is not None and seen <= crossed < created + FRESH:
                signal = "grew_to_high" if impressions is not None else "unknown_initial_count"
                observed = crossed
            else:
                signal = None
            if signal is not None:
                cell = hot_posts[period][signal]
                cell.update({k: counts[k] for k in (
                    "arrivals", "attempted", "drafted", "confirmed",
                    "confirmed_before_4h_with_observed_100k", "rated_72h", "crh_72h", "rated_168h", "crh_168h",
                )})
                minutes_left[period, signal].append((created + FRESH - observed) / 60)
        if 0 < age < FRESH and impressions is not None and 0 <= impressions < HIGH:
            by_signal[period][intake_signal(impressions, age)].update(counts)
    return {
        "early_reach_polling_since": since,
        "by_first_observation": dict(intake),
        "by_first_observation_signal": dict(by_signal),
        "observed_high_before_4h": {
            period: {signal: {**c, "median_minutes_until_4h": median(minutes_left[period, signal])}
                     for signal, c in cells.items()} for period, cells in hot_posts.items()
        },
    }


def metrics(db, start, end, now):
    arms = defaultdict(Counter)
    # Read-only reports can use archives taken before the new entry groups existed.
    columns = {r[1] for r in db.execute("PRAGMA table_info(public_reach_trials)")}
    entry_column = "t.entry" if "entry" in columns else "'ordinary'"
    for (
        model,
        at,
        arm,
        entry,
        result,
        drafted,
        created,
        stage,
        source,
        submitted,
        early,
        week,
    ) in db.execute(f"""
        SELECT t.model,t.at,t.arm,{entry_column},t.outcome,t.drafted,i.created,s.stage,s.arm,s.at,r.rating,w.rating
        FROM public_reach_trials t JOIN public_feed_impressions i USING(post)
        LEFT JOIN submissions s ON s.post=t.post AND s.mode='public'
        LEFT JOIN public_rating_receipts r ON r.note_id=s.note_id AND r.post=s.post AND r.digest=s.draft_digest AND r.age_hours=72
        LEFT JOIN public_rating_receipts w ON w.note_id=s.note_id AND w.post=s.post AND w.digest=s.draft_digest AND w.age_hours=168"""):
        c = arms[
            model, "before_scoring" if at < start else "scoring_window", arm, entry
        ]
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
    totals = defaultdict(Counter)
    by_entry = defaultdict(dict)
    for (model, period, arm, entry), counts in arms.items():
        key = (model, period, arm)
        totals[key].update(counts)
        by_entry[key][entry] = counts
    return {
        **intake_metrics(db, start, end, now),
        "after_publication": after_publication(db, start, end, now),
        "trial": [
            {"model": m, "period": p, "arm": a, **c, "by_entry": by_entry[m, p, a]}
            for (m, p, a), c in sorted(totals.items())
        ],
    }

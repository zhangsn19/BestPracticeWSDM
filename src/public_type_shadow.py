"""Freeze a claim-type forecast on arrival and follow the team's actual Note outcomes."""

import json
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from typing import NamedTuple

from iterate import record
from public_post_priority import context_input
from public_priority_types import ERRORS, RULE, TYPES, classify
from quality import PUBLIC_AGE

RETRY_DELAY = 60
RETRY_BATCH = 3


def load_fit(path, model):
    data = json.loads(path.read_text())
    if data["rule"] != RULE or data["model"] != model:
        raise ValueError("Forecast rule or model differs from the archive fit")
    cells = data["frozen_type_scores"]
    if not isinstance(cells, dict):
        raise TypeError("Invalid claim-type fit")
    scores = {k: v["score"] for k, v in cells.items()}
    if set(scores) != set(TYPES) or any(
        type(s) not in (float, int) or not 0 <= s <= 1 for s in scores.values()
    ):
        raise ValueError("Invalid claim-type scores")
    weights = json.dumps(scores, sort_keys=True, allow_nan=False)
    fit = sha256(
        json.dumps([RULE, model, data["snapshot"], data["offset"], weights]).encode()
    ).hexdigest()
    return fit, model, weights


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS public_type_shadow(
        seq INTEGER PRIMARY KEY, post TEXT NOT NULL UNIQUE, fit TEXT NOT NULL,
        model TEXT NOT NULL, weights TEXT NOT NULL, original TEXT,
        status TEXT NOT NULL DEFAULT 'pending', tag TEXT, score REAL, judged REAL, retry_at REAL)""")
    if "retry_at" not in {
        row[1] for row in db.execute("PRAGMA table_info(public_type_shadow)")
    }:
        db.execute("ALTER TABLE public_type_shadow ADD COLUMN retry_at REAL")


def capture(db, context, fit):
    db.execute(
        """INSERT OR IGNORE INTO public_type_shadow(post,fit,model,weights,original)
                  VALUES(?,?,?,?,?)""",
        (
            context.post.post_id,
            *fit,
            json.dumps(context_input(context), ensure_ascii=False),
        ),
    )


def pending(db):
    return (
        db.execute(
            """SELECT 1 FROM public_type_shadow WHERE status='pending'
           OR (status='retry_pending' AND retry_at<=?) LIMIT 1""",
            (time.time(),),
        ).fetchone()
        is not None
    )


def score_one(path, log):
    with closing(sqlite3.connect(path, timeout=10)) as db:
        now = time.time()
        with db:
            db.execute(
                """UPDATE public_type_shadow SET original=NULL,status='expired'
                WHERE status IN ('pending','retry_pending') AND post IN
                (SELECT post FROM public_feed_impressions WHERE created<=?)""",
                (now - 8 * 3600,),
            )
        first = db.execute(
            """SELECT fit,model,weights,status FROM public_type_shadow WHERE status='pending'
               OR (status='retry_pending' AND retry_at<=?) ORDER BY seq LIMIT 1""",
            (now,),
        ).fetchone()
        if first is None:
            return
        fit, model, weights, phase = first
        retry = phase == "retry_pending"
        rows = db.execute(
            """SELECT s.post,s.original,i.created FROM public_type_shadow s
            JOIN public_feed_impressions i USING(post) WHERE fit=? AND status=? AND (retry_at IS NULL OR retry_at<=?)
            ORDER BY s.seq LIMIT ?""",
            (fit, phase, now, RETRY_BATCH if retry else 12),
        ).fetchall()
        diagnostic = {}
        try:
            tags = classify([json.loads(raw) for _, raw, _ in rows], model)
        except ERRORS as exc:
            tags = [None] * len(rows)
            diagnostic["error"] = type(exc).__name__
        at = time.time()
        scores = json.loads(weights)
        results = []
        for (pid, _, created), tag in zip(rows, tags, strict=True):
            deadline = created + 8 * 3600
            if at >= deadline:
                status = "expired"
            elif tag is not None:
                status = "scored"
            elif not retry and at + RETRY_DELAY < deadline:
                status = "retry_pending"
            else:
                status = "unavailable"
            results.append(
                (
                    status,
                    tag,
                    scores[tag] if status == "scored" else None,
                    at,
                    status == "retry_pending",
                    at + RETRY_DELAY if status == "retry_pending" else None,
                    pid,
                    phase,
                )
            )
        with db:
            db.executemany(
                """UPDATE public_type_shadow SET status=?,tag=?,score=?,judged=?,
                   original=CASE WHEN ? THEN original ELSE NULL END,
                   retry_at=coalesce(?,retry_at)
                   WHERE post=? AND status=?""",
                results,
            )
        record(
            log,
            event="public_type_shadow_scores",
            fit=fit,
            pass_number=2 if retry else 1,
            results=dict(Counter(r[0] for r in results)),
            **diagnostic,
        )


class Arrival(NamedTuple):
    seen: float
    created: float
    status: str
    score: float | None
    judged: float | None
    stage: str | None
    rating: str | None
    drafted: int | None
    submitted_at: float | None


def metrics(db, start, end, now):
    groups = defaultdict(list)
    retry_states = defaultdict(Counter)
    if "retry_at" in {
        r[1] for r in db.execute("PRAGMA table_info(public_type_shadow)")
    }:
        for fit, scoring, status, n in db.execute(
            """SELECT t.fit,i.seen_at>=?,t.status,count(*) FROM public_type_shadow t
               JOIN public_feed_impressions i USING(post) WHERE t.retry_at IS NOT NULL
               GROUP BY 1,2,3""",
            (start,),
        ):
            retry_states[fit, bool(scoring)][status] = n
    for fit, *values in db.execute("""
        SELECT t.fit,i.seen_at,i.created,t.status,t.score,t.judged,s.stage,q.rating,a.drafted,s.at
        FROM public_type_shadow t JOIN public_feed_impressions i USING(post)
        LEFT JOIN submissions s ON s.mode='public' AND s.post=t.post
        LEFT JOIN official_quality q ON q.mode='public' AND q.post=t.post
        LEFT JOIN (SELECT post,max(drafted) drafted FROM public_attempts GROUP BY post) a USING(post)
        ORDER BY t.seq"""):
        arrival = Arrival(*values)
        groups[fit, arrival.seen >= start].append(arrival)
    output = []
    for (fit, scoring), rows in groups.items():
        counts = Counter(
            arrivals=len(rows), pairs=len(rows) // 2, unpaired=len(rows) % 2
        )
        picks = {"fifo": Counter(), "ranked": Counter()}
        for a, b in zip(rows[::2], rows[1::2]):
            pick = a
            deadline = min(end, min(a.created, b.created) + 8 * 3600)
            if max(a.seen, b.seen) < deadline:
                counts["overlapping_age_windows"] += 1
                if (
                    a.status == b.status == "scored"
                    and max(a.judged, b.judged) < deadline
                ):
                    counts["both_scored_in_time"] += 1
                    comparison_at = max(a.judged, b.judged)
                    if any(
                        r.stage is not None
                        and (r.submitted_at is None or r.submitted_at <= comparison_at)
                        for r in (a, b)
                    ):
                        counts["previous_submission_or_unknown_time"] += 1
                    elif b.score > a.score:
                        pick = b
                        counts["switched"] += 1
            if (
                now
                < min(end, max(a.created, b.created) + 8 * 3600)
                + PUBLIC_AGE
                + 12 * 3600
            ):
                continue
            counts["mature_pairs"] += 1
            for arm, row in (("fifo", a), ("ranked", pick)):
                stage, rating, drafted = row.stage, row.rating, row.drafted
                confirmed = stage == "confirmed"
                picks[arm].update(
                    slots=1,
                    attempted=int(drafted is not None),
                    drafted=int(bool(drafted)),
                    confirmed=int(confirmed),
                    crh=int(confirmed and rating == "CRH"),
                    crnh=int(confirmed and rating == "CRNH"),
                    nmr=int(confirmed and rating == "NMR"),
                    unknown=int(
                        stage in ("ready", "sending") or confirmed and rating is None
                    ),
                )
        output.append(
            {
                "fit": fit,
                "period": "scoring_window" if scoring else "before_scoring",
                "status": dict(Counter(row.status for row in rows)),
                **counts,
                "scheduled_retries_by_current_status": dict(retry_states[fit, scoring]),
                "mature_selections": picks,
            }
        )
    return output

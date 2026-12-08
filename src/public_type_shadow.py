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
        status TEXT NOT NULL DEFAULT 'pending', tag TEXT, score REAL, judged REAL)""")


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
            "SELECT 1 FROM public_type_shadow WHERE status='pending' LIMIT 1"
        ).fetchone()
        is not None
    )


def score_one(path, log):
    with closing(sqlite3.connect(path, timeout=10)) as db:
        cutoff = time.time() - 8 * 3600
        with db:
            db.execute(
                """UPDATE public_type_shadow SET original=NULL,status='expired' WHERE status='pending'
                AND post IN (SELECT post FROM public_feed_impressions WHERE created<=?)""",
                (cutoff,),
            )
        first = db.execute("""SELECT fit,model,weights FROM public_type_shadow WHERE status='pending'
                              ORDER BY seq LIMIT 1""").fetchone()
        if first is None:
            return
        fit, model, weights = first
        rows = db.execute(
            """SELECT s.post,s.original,i.created FROM public_type_shadow s
            JOIN public_feed_impressions i USING(post) WHERE fit=? AND status='pending'
            ORDER BY s.seq LIMIT 12""",
            (fit,),
        ).fetchall()
        try:
            tags = classify([json.loads(raw) for _, raw, _ in rows], model)
        except ERRORS:
            tags = [None] * len(rows)
        at = time.time()
        scores = json.loads(weights)
        results = []
        for (pid, _, created), tag in zip(rows, tags, strict=True):
            status = "scored" if tag is not None else "unavailable"
            if at >= created + 8 * 3600:
                status = "expired"
            results.append(
                (status, tag, scores[tag] if status == "scored" else None, at, pid)
            )
        with db:
            db.executemany(
                """UPDATE public_type_shadow SET status=?,tag=?,score=?,judged=?,original=NULL
                WHERE post=? AND status='pending'""",
                results,
            )
        record(
            log,
            event="public_type_shadow_scores",
            fit=fit,
            results=dict(Counter(r[0] for r in results)),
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
                "mature_selections": picks,
            }
        )
    return output

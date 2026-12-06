"""Prospective equal-budget qualification retries in two historical X-score strata."""

import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256

from quality import rate
from retry_yield import read_events, scored_versions

PHASE = "score_retry_v1"
PER_STRATUM = 12
INSTRUCTION = (
    "Research the original claim afresh. Look for a directly attributable record that tests the "
    "specific claim, including evidence that could confirm it. Only draft a neutral note when the "
    "evidence materially changes how a reader would interpret this post."
)


@dataclass
class Pilot:
    threshold: float
    inputs: dict


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS score_retry_setup(model TEXT PRIMARY KEY,threshold REAL NOT NULL,frozen_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS score_retry_cases(model TEXT,post TEXT,band TEXT,first_score REAL,
            prior_hashes TEXT NOT NULL,outcome TEXT,drafted INTEGER DEFAULT 0,PRIMARY KEY(model,post));
    """)


def load(db, model, audit_path, log):
    cfg = db.execute(
        "SELECT threshold,frozen_at FROM score_retry_setup WHERE model=?", (model,)
    ).fetchone()
    if cfg is None:
        report = json.loads(audit_path.read_text())
        threshold = report["first_score_threshold"]
        stamp = datetime.fromisoformat(report["checked_at_utc"])
        if (
            type(threshold) not in (int, float)
            or not math.isfinite(threshold)
            or threshold > 0
            or stamp.tzinfo is None
        ):
            raise ValueError("Invalid second-draft audit threshold or timestamp")
        with db:
            db.execute(
                "INSERT INTO score_retry_setup VALUES(?,?,?)",
                (model, threshold, stamp.isoformat()),
            )
    else:
        threshold, frozen_at = cfg
        stamp = datetime.fromisoformat(frozen_at)
    inputs = {}
    for post, versions in scored_versions(read_events(log)).items():
        at, first, _ = versions[0]
        if at <= stamp and max(score for _, score, _ in versions) <= 0:
            inputs[post] = (first, [digest for _, _, digest in versions])
    return Pilot(threshold, inputs)


def targets(db, pilot, model, generation, posts, limit):
    used = Counter(
        dict(
            db.execute(
                "SELECT band,count(*) FROM score_retry_cases WHERE model=? GROUP BY band",
                (model,),
            )
        )
    )
    found = {}
    work_key = f"test/{model}/{PHASE}"
    # Reserve before generation. The research model does not see the score or stratum.
    with db:
        for post in sorted(
            posts,
            key=lambda p: sha256(
                ("score-retry-v1/" + p.post.post_id).encode()
            ).digest(),
        ):
            pid = post.post.post_id
            eligible = db.execute(
                """
                SELECT 1 FROM work WHERE mode=? AND post=? AND retry_at IS NULL
                AND NOT EXISTS(SELECT 1 FROM submissions WHERE mode='test' AND post=?)
                AND NOT EXISTS(SELECT 1 FROM pairs WHERE generation=? AND post=?)
                AND NOT EXISTS(SELECT 1 FROM quality_assignments WHERE generation=? AND mode='test' AND post=?)
                AND NOT EXISTS(SELECT 1 FROM author_context_trials WHERE model=? AND post=?)
                AND NOT EXISTS(SELECT 1 FROM revision_pilot WHERE model=? AND post=?)
                AND NOT EXISTS(SELECT 1 FROM revision_pilot_inputs WHERE model=? AND post=?)
                AND NOT EXISTS(SELECT 1 FROM work WHERE mode=? AND post=? AND (retry_at IS NULL OR retry_at>?))
            """,
                (
                    "test/" + model,
                    pid,
                    pid,
                    generation,
                    pid,
                    generation,
                    pid,
                    model,
                    pid,
                    model,
                    pid,
                    model,
                    pid,
                    work_key,
                    pid,
                    time.time(),
                ),
            ).fetchone()
            if not eligible:
                continue
            saved = db.execute(
                "SELECT 1 FROM score_retry_cases WHERE model=? AND post=?", (model, pid)
            ).fetchone()
            if not saved:
                if pid not in pilot.inputs:
                    continue
                score, hashes = pilot.inputs[pid]
                band = "nearer" if score >= pilot.threshold else "lower"
                if used[band] >= PER_STRATUM:
                    continue
                db.execute(
                    "INSERT INTO score_retry_cases(model,post,band,first_score,prior_hashes) VALUES(?,?,?,?,?)",
                    (model, pid, band, score, json.dumps(hashes)),
                )
                used[band] += 1
            found[pid] = post
            if len(found) >= limit:
                break
    return found


def results(db, model):
    groups = {}
    for band, outcome, drafted, post, grade in db.execute(
        """
        SELECT c.band,c.outcome,c.drafted,s.post,q.value FROM score_retry_cases c
        LEFT JOIN submissions s ON s.post=c.post AND s.mode='test' AND s.stage='confirmed' AND s.arm=(?||'/'||c.band)
        LEFT JOIN official_quality q ON q.post=s.post AND q.mode=s.mode WHERE c.model=?
    """,
        (PHASE, model),
    ):
        counts, grades = groups.setdefault(band, (Counter(), []))
        counts.update(
            assigned=1,
            attempted=int(outcome is not None),
            drafted=drafted,
            errors=int(outcome == "error"),
            unchanged=int(outcome == "PREVIOUSLY SCORED DRAFT"),
            x_positive=int(outcome == "positive"),
        )
        if post:
            grades.append(grade)
    return {
        band: {**counts, "official_three_high": rate(grades)}
        for band, (counts, grades) in groups.items()
    }

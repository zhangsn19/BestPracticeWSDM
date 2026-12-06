"""Compare citation scope on archived, independently verified, nonpositive test drafts."""

import json
import math
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256

import revision_pilot
import rsi
from note_writer.write_note import URL_PATTERN
from quality import rate
from replay_rewrites import rejected_drafts
from retry_yield import read_events, scored_versions

PHASE = "revision_sources_v1"


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS revision_source_runs(model TEXT PRIMARY KEY,generation INTEGER,frozen_at TEXT);
        CREATE TABLE IF NOT EXISTS revision_source_inputs(model TEXT,post TEXT,old_score REAL,
            known_hashes TEXT,previous_pilot INTEGER,used_new_url INTEGER,PRIMARY KEY(model,post));
    """)


def pending(db, model):
    return {
        p
        for (p,) in db.execute(
            """
        SELECT p.post FROM revision_pilot p WHERE p.model=? AND p.trait=?
        AND (p.outcome IS NULL OR p.outcome='error')
        AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='test' AND s.post=p.post)
    """,
            (model, PHASE),
        )
    }


def freeze(db, model, log, legacy, previous_pilot=None):
    if db.execute(
        "SELECT 1 FROM revision_source_runs WHERE model=?", (model,)
    ).fetchone():
        return
    trial = rsi.latest_trial(db, model)
    if not trial:
        return
    versions = scored_versions(read_events(log) if log.is_file() else ())
    inputs = defaultdict(list)
    for post, (draft, score) in rejected_drafts(legacy).items():
        inputs[post].append((score, draft))
    for post, draft, score in db.execute(
        """
        SELECT post,draft,score FROM learning_examples WHERE model=? AND mode='test' AND positive=0
        UNION ALL SELECT i.post,i.draft,i.score FROM revision_pilot_inputs i WHERE i.model=?
          AND (SELECT count(*) FROM revision_pilot p WHERE p.model=i.model AND p.trait=i.trait)>=?
        UNION ALL SELECT post,draft,score FROM revision_pilot_released_inputs WHERE model=?
    """,
        (model, model, revision_pilot.LIMIT, model),
    ):
        inputs[post].append((score, draft))
    eligible = {
        p
        for (p,) in db.execute(
            """
        SELECT post FROM work WHERE mode='test/'||:model AND retry_at IS NULL
        EXCEPT SELECT post FROM submissions WHERE mode='test'
        EXCEPT SELECT post FROM quality_assignments WHERE mode='test' AND generation=:generation
        EXCEPT SELECT post FROM pairs WHERE generation=:generation
        EXCEPT SELECT post FROM research_trait_cases WHERE model=:model AND (outcome IS NULL OR outcome='error')
        EXCEPT SELECT post FROM revision_pilot WHERE model=:model AND (outcome IS NULL OR outcome='error')
        EXCEPT SELECT post FROM revision_pilot_inputs i WHERE model=:model
           AND (SELECT count(*) FROM revision_pilot p WHERE p.model=i.model AND p.trait=i.trait)<:limit
        EXCEPT SELECT post FROM author_context_trials WHERE model=:model AND (served_outcome IS NULL OR served_outcome='error')
        EXCEPT SELECT post FROM score_retry_cases WHERE model=:model AND (outcome IS NULL OR outcome='error')
        EXCEPT SELECT post FROM evidence_retries WHERE draft IS NOT NULL
        EXCEPT SELECT post FROM replay_rechecks WHERE model=:model AND (outcome IS NULL OR outcome='error')
    """,
            {
                "model": model,
                "generation": trial.generation,
                "limit": revision_pilot.LIMIT,
            },
        )
    }
    previous = {
        p
        for (p,) in db.execute(
            "SELECT post FROM revision_pilot WHERE model=?", (model,)
        )
    }
    by_exposure = defaultdict(list)
    for post in eligible & inputs.keys():
        history = versions.get(post, [])
        if any(score > 0 for _, score, _ in history):
            continue
        originals = [
            (s, d)
            for s, d in inputs[post]
            if type(s) in (int, float)
            and math.isfinite(s)
            and s <= 0
            and d
            and URL_PATTERN.search(d)
        ]
        if not originals:
            continue
        score, draft = max(originals)
        hashes = {digest for _, _, digest in history} | {
            sha256(d.encode()).hexdigest() for _, d in originals
        }
        by_exposure[post in previous].append((score, post, draft, sorted(hashes)))
    if not any(len(rows) >= 2 for rows in by_exposure.values()):
        return
    with db:
        db.execute(
            "INSERT INTO revision_source_runs VALUES(?,?,?)",
            (model, trial.generation, datetime.now(UTC).isoformat()),
        )
        for exposed, candidates in by_exposure.items():
            candidates.sort(key=lambda row: (-row[0], row[1]))
            # Adjacent earlier scores in each exposure stratum form randomized blocks.
            for left, right in zip(candidates[::2], candidates[1::2]):
                flip = sha256(f"{PHASE}/{left[1]}/{right[1]}".encode()).digest()[0] % 2
                arms = ("expand", "original") if flip else ("original", "expand")
                for (score, post, draft, hashes), arm in zip(
                    (left, right), arms, strict=True
                ):
                    replayed = (
                        previous_pilot is not None and post in previous_pilot.replayed
                    )
                    db.execute(
                        """INSERT INTO revision_pilot(model,trait,post,arm,replayed,draft)
                                  VALUES(?,?,?,?,?,?)""",
                        (model, PHASE, post, arm, int(replayed), draft),
                    )
                    db.execute(
                        "INSERT INTO revision_source_inputs VALUES(?,?,?,?,?,NULL)",
                        (model, post, score, json.dumps(hashes), int(exposed)),
                    )


def select(db, model, posts, limit):
    setup = db.execute(
        "SELECT generation FROM revision_source_runs WHERE model=?", (model,)
    ).fetchone()
    if not setup:
        return None
    key = f"test/{model}/{PHASE}"
    deferred = {
        p
        for (p,) in db.execute(
            "SELECT post FROM work WHERE mode=? AND (retry_at IS NULL OR retry_at>?)",
            (key, time.time()),
        )
    }
    allowed = pending(db, model) - deferred
    selected = {}
    for post in posts:
        if post.post.post_id in allowed:
            selected[post.post.post_id] = post
            if len(selected) == limit:
                break
    if selected:
        return selected, key, rsi.Trial(setup[0], model, PHASE, "", PHASE)
    return None


def finish(db, model, post, decision):
    if decision.note:
        old = db.execute(
            "SELECT draft FROM revision_pilot WHERE model=? AND trait=? AND post=?",
            (model, PHASE, post),
        ).fetchone()[0]
        changed = set(URL_PATTERN.findall(decision.note.note_text)) - set(
            URL_PATTERN.findall(old)
        )
        db.execute(
            "UPDATE revision_source_inputs SET used_new_url=? WHERE model=? AND post=?",
            (int(bool(changed)), model, post),
        )
    revision_pilot.finish(db, model, PHASE, post, decision)


def results(db, model):
    groups = {}
    for arm, outcome, drafted, changed, past, submitted, grade in db.execute(
        """
        SELECT p.arm,p.outcome,p.generated,i.used_new_url,i.previous_pilot,s.note_id,
          CASE WHEN s.receipt_digest=s.draft_digest THEN q.value END
        FROM revision_pilot p JOIN revision_source_inputs i USING(model,post)
        LEFT JOIN submissions s ON s.mode='test' AND s.stage='confirmed' AND s.post=p.post
          AND s.arm='revision_pilot/'||p.trait||'/'||p.arm AND p.outcome='positive'
        LEFT JOIN official_quality q ON q.mode=s.mode AND s.post=q.post
        WHERE p.model=? AND p.trait=?
    """,
        (model, PHASE),
    ):
        counts, grades = groups.setdefault(arm, (Counter(), []))
        counts.update(
            assigned=1,
            attempted=int(outcome is not None),
            drafted=drafted,
            verified=int(changed is not None),
            verified_with_new_url=int(changed == 1),
            x_positive=int(outcome == "positive"),
            errors=int(outcome == "error"),
            previous_pilot_posts=past,
        )
        if submitted:
            grades.append(grade)
    return {
        arm: {**counts, "official_three_high": rate(grades)}
        for arm, (counts, grades) in groups.items()
    }

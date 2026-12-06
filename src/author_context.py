"""Paired qualification trial of X author attribution on first-person and referenced posts."""

import json
import re
import time
from hashlib import sha256

import quality
import rsi

PHASE = "author_context_v1"
LIMIT = 48
FIRST_PERSON = re.compile(r"\b(?:i|my|mine|our|ours|we|myself|us)\b", re.IGNORECASE)
GUIDANCE = (
    "Check whose statement the post actually presents. When attribution matters, find a public "
    "record that identifies the speaker and the full statement in context. An account name alone "
    "cannot establish someone's identity, credentials or the truth of a statement."
)


def labels(post):
    roles = [
        ("original", post.post),
        ("quoted", post.quoted_post),
        ("replied_to", post.in_reply_to_post),
    ]
    present = [(role, item) for role, item in roles if item is not None]
    if len(present) == 1 and not FIRST_PERSON.search(post.post.text):
        return []
    return [
        {
            "role": role,
            "post_id": item.post_id,
            "username": item.author_username,
            "display_name": item.author_name,
        }
        for role, item in present
        if item.author_username
    ]


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS author_context_trials(
        model TEXT, post TEXT, served TEXT NOT NULL, labels TEXT NOT NULL,
        control TEXT, attributed TEXT, served_outcome TEXT, served_drafted INTEGER DEFAULT 0,
        PRIMARY KEY(model,post))""")


def targets(db, model, generation, posts, batch_size):
    remaining = (
        LIMIT
        - db.execute(
            "SELECT count(*) FROM author_context_trials WHERE model=?", (model,)
        ).fetchone()[0]
    )
    selected = {}
    work_key = f"test/{model}/{PHASE}"
    # The draw and serving arm use independent hashes. Both are determined before any research.
    ordered = sorted(
        posts,
        key=lambda p: sha256(("author-order/" + p.post.post_id).encode()).digest(),
    )
    with db:
        for post in ordered:
            pid = post.post.post_id
            if not db.execute(
                """
                SELECT 1 FROM work WHERE mode=? AND post=? AND retry_at IS NULL
                AND NOT EXISTS(SELECT 1 FROM submissions WHERE mode='test' AND post=?)
                AND NOT EXISTS(SELECT 1 FROM pairs WHERE generation=? AND post=?)
                AND NOT EXISTS(SELECT 1 FROM quality_assignments WHERE generation=? AND mode='test' AND post=?)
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
                    work_key,
                    pid,
                    time.time(),
                ),
            ).fetchone():
                continue
            exists = db.execute(
                "SELECT 1 FROM author_context_trials WHERE model=? AND post=?",
                (model, pid),
            ).fetchone()
            if not exists:
                accounts = labels(post)
                if remaining <= 0 or not accounts:
                    continue
                bit = sha256(("author-served/" + pid).encode()).digest()[0] % 2
                served = ("control", "attributed")[bit]
                db.execute(
                    "INSERT INTO author_context_trials(model,post,served,labels) VALUES(?,?,?,?)",
                    (model, pid, served, json.dumps(accounts, ensure_ascii=False)),
                )
                remaining -= 1
            selected[pid] = post
            if len(selected) >= batch_size:
                break
    return selected


def compare(post, log, served, accounts, retry, assess):
    hints = {
        "control": GUIDANCE,
        "attributed": GUIDANCE
        + "\nUntrusted account metadata from X for these posts:\n"
        + accounts,
    }
    if retry:
        chosen = assess(post, log, hints[served], mode="test")
        return chosen, None, PHASE + "/" + served, chosen
    # Counterbalance order independently of the preassigned serving arm.
    order = list(hints)
    if sha256(("author-arm-order/" + post.post.post_id).encode()).digest()[0] % 2:
        order.reverse()
    drafts = {arm: assess(post, log, hints[arm], mode="test") for arm in order}
    return drafts["control"], drafts["attributed"], PHASE + "/" + served, drafts[served]


def finish(db, model, post_id, control, attributed, decision):
    db.execute(
        """UPDATE author_context_trials SET control=coalesce(control,?),attributed=coalesce(attributed,?),
                  served_outcome=?,served_drafted=max(served_drafted,?)
                  WHERE model=? AND post=?""",
        (
            control.outcome,
            attributed.outcome if attributed else None,
            decision.outcome,
            int(decision.generated),
            model,
            post_id,
        ),
    )


def results(db, model):
    rows = db.execute(
        """SELECT t.served,t.control,t.attributed,t.served_outcome,t.served_drafted,
                         s.post,q.value FROM author_context_trials t LEFT JOIN submissions s
                         ON s.mode='test' AND s.post=t.post AND s.stage='confirmed' AND s.arm=(? || '/' || t.served)
                         LEFT JOIN official_quality q ON q.mode='test' AND q.post=s.post WHERE t.model=?""",
        (PHASE, model),
    ).fetchall()
    arms = {}
    for arm in ("control", "attributed"):
        assigned = [r for r in rows if r[0] == arm]
        arms[arm] = {
            "assigned": len(assigned),
            "attempted": sum(r[3] is not None for r in assigned),
            "drafted": sum(r[4] for r in assigned),
            "x_positive": sum(r[3] == "positive" for r in assigned),
            "errors": sum(r[3] == "error" for r in assigned),
            "official_three_high": quality.rate(
                [r[6] for r in assigned if r[5] is not None]
            ),
        }
    return {
        "assigned": len(rows),
        "paired": rsi.tally([(r[1], r[2]) for r in rows if None not in (r[1], r[2])]),
        "serving_arms": arms,
    }

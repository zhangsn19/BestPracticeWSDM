"""Re-research positive qualification replay cases through the single submitting writer."""

import math
import re
import time
from hashlib import sha256

import research_trait
import rsi
from quality import rate
from retry_yield import read_events

PHASE = "replay_positive_recheck"


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS replay_rechecks(
        model TEXT,post TEXT,generation INTEGER,policy TEXT,prior_digest TEXT,
        outcome TEXT,drafted INTEGER DEFAULT 0,PRIMARY KEY(model,post))""")


def register(db, model, paths):
    with db:
        for path in paths:
            trait, tested, generation = research_trait.completed(path, model)
            setup = db.execute(
                """SELECT control,candidate FROM research_trait_setup
                                  WHERE model=? AND trait=? AND generation=?""",
                (model, trait, generation),
            ).fetchone()
            if not setup:
                raise ValueError(
                    "Replay procedures do not match a registered qualification study"
                )
            policies = {
                arm: rsi.ResearchStrategy.decode(policy).encode()
                for arm, policy in zip(("control", "detail"), setup, strict=True)
            }
            hashes = {
                sha256(p.encode()).hexdigest()[:12]: arm for arm, p in policies.items()
            }
            rows = list(read_events(path))
            pairs = {
                r["post_id"]: r["outcomes"]
                for r in rows
                if r.get("event") == "detail_research_pair"
            }
            for row in rows:
                pid, score = row.get("post_id"), row.get("score")
                arm = hashes.get(row.get("policy_id"))
                if (
                    row.get("event") != "draft_attempt"
                    or row.get("mode") != "test"
                    or row.get("research_model") != model
                    or row.get("stage") != "initial"
                    or row.get("outcome") != "positive"
                    or row.get("verified") is not True
                    or type(score) not in (float, int)
                    or not math.isfinite(score)
                    or score <= 0
                    or not re.fullmatch(r"[0-9a-f]{64}", row.get("draft_hash") or "")
                    or pid not in tested
                    or not arm
                    or pairs[pid].get(arm) != "positive"
                ):
                    continue
                db.execute(
                    """INSERT OR IGNORE INTO replay_rechecks(model,post,generation,policy,prior_digest)
                           SELECT ?,?,?,?,? WHERE NOT EXISTS
                           (SELECT 1 FROM submissions WHERE post=? AND mode='test')""",
                    (model, pid, generation, policies[arm], row["draft_hash"], pid),
                )


def select(db, model, posts, limit):
    key = f"test/{model}/{PHASE}"
    pending = {
        pid: (gen, policy)
        for pid, gen, policy in db.execute(
            """SELECT r.post,r.generation,r.policy FROM replay_rechecks r
           JOIN work w ON w.post=r.post AND w.mode='test/'||r.model AND w.retry_at IS NULL
           WHERE r.model=:model AND (r.outcome IS NULL OR r.outcome='error')
           AND NOT EXISTS(SELECT 1 FROM submissions WHERE mode='test' AND post=r.post)
           AND NOT EXISTS(SELECT 1 FROM quality_assignments WHERE mode='test' AND post=r.post)
           AND NOT EXISTS(SELECT 1 FROM research_trait_cases WHERE model=:model AND post=r.post AND (outcome IS NULL OR outcome='error'))
           AND NOT EXISTS(SELECT 1 FROM revision_pilot_inputs WHERE model=:model AND post=r.post)
           AND NOT EXISTS(SELECT 1 FROM revision_pilot WHERE model=:model AND post=r.post AND (outcome IS NULL OR outcome='error'))
           AND NOT EXISTS(SELECT 1 FROM score_retry_cases WHERE model=:model AND post=r.post AND (outcome IS NULL OR outcome='error'))
           AND NOT EXISTS(SELECT 1 FROM author_context_trials WHERE model=:model AND post=r.post AND (served_outcome IS NULL OR served_outcome='error'))
           AND NOT EXISTS(SELECT 1 FROM work WHERE mode=:key AND post=r.post AND (retry_at IS NULL OR retry_at>:now))""",
            {"model": model, "key": key, "now": time.time()},
        )
    }
    chosen, targets = None, {}
    for post in posts:
        pid = post.post.post_id
        if pid in pending and (chosen is None or pending[pid] == chosen):
            chosen = pending[pid]
            targets[pid] = post
            if len(targets) == limit:
                break
    if chosen:
        generation, policy = chosen
        return targets, key, rsi.Trial(generation, model, policy, "", PHASE)
    return None


def results(db):
    rows = db.execute(
        """SELECT r.outcome,r.drafted,s.note_id,
            CASE WHEN s.receipt_digest=s.draft_digest THEN q.value END,
            r.prior_digest=s.receipt_digest FROM replay_rechecks r LEFT JOIN submissions s
            ON s.post=r.post AND s.generation=r.generation AND s.arm=? AND s.mode='test' AND s.stage='confirmed'
            LEFT JOIN official_quality q ON q.mode=s.mode AND q.post=s.post""",
        (PHASE,),
    ).fetchall()
    return {
        "registered_posts": len(rows),
        "attempted": sum(row[0] is not None for row in rows),
        "drafted": sum(row[1] for row in rows),
        "errors": sum(row[0] == "error" for row in rows),
        "repeat_positive": sum(row[0] == "positive" for row in rows),
        "confirmed_same_text_as_replay": sum(row[4] == 1 for row in rows),
        "official_three_high": rate([row[3] for row in rows if row[2]]),
    }

"""Re-research positive qualification replay cases through the single submitting writer."""

import math
import re
import time
from collections import Counter
from hashlib import sha256

import research_trait
import rsi
from quality import rate, rating_label
from retry_yield import read_events

PHASE = "replay_positive_recheck"
PUBLIC_REVISION = "public_revision_recheck"


def public_revision_inputs(db, model, path):
    """Restore the rejected original alone; the earlier positive rewrite stays hidden."""
    from replay_public_revisions import frozen_public_trait

    rows = list(read_events(path))
    if (
        not rows
        or rows[0].get("event") != "formal_trait_revision_start"
        or rows[-1].get("event") != "formal_trait_revision_result"
        or any(r.get("model") != model for r in (rows[0], rows[-1]))
    ):
        raise ValueError(
            "Expected a completed formal trait revision replay for the serving model"
        )
    first, result = rows[0], rows[-1]
    study = result["trait_study"]
    if not study or path.with_name(study).parent != path.parent:
        raise ValueError("Expected a sibling public trait study")
    trait = frozen_public_trait(path.with_name(study), model)
    if trait != result["frozen_criterion"]:
        raise ValueError("Revision criterion differs from the preceding public study")
    group = first["selected_posts"]["under_8h"]
    pairs = {
        r["post_id"]: r["arms"]["guided"]
        for r in rows
        if r.get("event") == "formal_trait_revision_pair"
    }
    if (
        len(group) != result["groups"]["under_8h"]["selected"]
        or not set(group) <= pairs.keys()
    ):
        raise ValueError("Incomplete young-post revision cohort")
    candidates = {}
    for pid in group:
        arm = pairs[pid]
        score = arm["score"]
        if (
            arm["outcome"] != "positive"
            or type(score) not in (int, float)
            or not math.isfinite(score)
            or score <= 0
        ):
            continue
        digest = first["selected_digests"][pid]
        original = db.execute(
            """SELECT draft,generation FROM learning_examples
            WHERE model=? AND mode='public' AND post=? AND digest=? AND positive=0 AND score<=0""",
            (model, pid, digest),
        ).fetchone()
        if original and sha256(original[0].encode()).hexdigest() == digest:
            candidates[pid] = (original[0], original[1], trait)
    return candidates


def pending_public_revisions(db, model, candidates, now, *, phase=PUBLIC_REVISION):
    if not candidates:
        return {}
    ids = tuple(candidates)
    marks = ",".join("?" for _ in ids)
    key = "public/" + model
    eligible = db.execute(
        f"""SELECT i.post FROM public_feed_impressions i
        JOIN work w ON w.post=i.post AND w.mode=? AND w.retry_at IS NULL
        WHERE i.post IN ({marks}) AND i.created>? AND i.created<=?
          AND EXISTS(SELECT 1 FROM public_attempts a WHERE a.post=i.post)
          AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.post=i.post AND s.mode='public')
          AND NOT EXISTS(SELECT 1 FROM quality_assignments a WHERE a.post=i.post AND a.mode='public')
          AND NOT EXISTS(SELECT 1 FROM public_evidence_retry c WHERE c.post=i.post AND (c.outcome IS NULL OR c.outcome='error'))
          AND NOT EXISTS(SELECT 1 FROM public_shadow_rechecks c WHERE c.post=i.post AND (c.outcome IS NULL OR c.outcome='error'))
          AND (?<>? OR NOT EXISTS(SELECT 1 FROM public_revision_cases c WHERE c.post=i.post))
          AND NOT EXISTS(SELECT 1 FROM work r WHERE r.post=i.post AND r.mode=? AND (r.retry_at IS NULL OR r.retry_at>?))
          ORDER BY i.created,i.post""",
        (key, *ids, now - 8 * 3600, now, phase, PUBLIC_REVISION, key + "/" + phase, now),
    )
    return {pid: candidates[pid] for (pid,) in eligible}


def public_revision_results(db, phase=PUBLIC_REVISION):
    suffix = "/" + phase
    attempts = db.execute(
        "SELECT count(DISTINCT post) FROM work WHERE mode LIKE 'public/%' AND substr(mode,-?)=?",
        (len(suffix), suffix),
    ).fetchone()[0]
    prefix = phase + "/"
    rows = db.execute(
        """SELECT stage,note_id,rating,draft_digest,receipt_digest FROM submissions
        WHERE mode='public' AND substr(arm,1,?)=?""",
        (len(prefix), prefix),
    ).fetchall()
    confirmed = [
        (nid, rating, local, official)
        for stage, nid, rating, local, official in rows
        if stage == "confirmed" and nid
    ]
    statuses = Counter(
        rating_label(r) or "unknown"
        for _, r, local, official in confirmed
        if local and local == official
    )
    return {
        "attempted_posts": attempts,
        "submission_stages": dict(Counter(row[0] for row in rows)),
        "confirmed_notes": len(confirmed),
        "exact_text_current_status": dict(statuses),
        "without_exact_receipt_text": len(confirmed) - sum(statuses.values()),
    }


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

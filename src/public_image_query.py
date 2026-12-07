"""Re-research agreed, independently verified image-query replay positives on the current public feed."""

import math
from dataclasses import replace
from hashlib import sha256

import rsi
from note_writer.write_note import READER_QUERY_RECIPE
from retry_yield import read_events

ARMS = ("text_plan", "image_plan")
STUDY = "image_query_replay"
RECHECK = "public_image_query_recheck"
CITATION_RECHECK = "public_citation_recheck"


def policies_for(base):
    base = rsi.ResearchStrategy.decode(base)
    control = replace(
        base,
        search_recipe=base.search_recipe or READER_QUERY_RECIPE,
        use_attached_media=True,
        image_query=False,
    )
    return {
        ARMS[0]: control.encode(),
        ARMS[1]: replace(control, image_query=True).encode(),
    }


def inputs(db, model, path):
    rows = list(read_events(path))
    if not rows:
        raise ValueError("Empty image query replay")
    start, end = rows[0], rows[-1]
    generation = start.get("parent_generation")
    if (
        start.get("event") != STUDY + "_start"
        or end.get("event") != STUDY + "_result"
        or end.get("parent_generation") != generation
        or any(r.get("model") != model for r in (start, end))
    ):
        raise ValueError(
            "Expected a completed image query replay for this model and generation"
        )
    experiment = db.execute(
        "SELECT incumbent,challenger FROM experiments WHERE mode='public' AND model=? AND generation=?",
        (model, generation),
    ).fetchone()

    for base in experiment or ():
        policies = policies_for(base)
        hashes = {
            arm: sha256(policy.encode()).hexdigest()[:12]
            for arm, policy in policies.items()
        }
        if hashes == start.get("policy_ids"):
            break
    else:
        raise ValueError("Unknown replay policies")
    selected = set(start["selected_posts"]["under_eight_hours"])
    pairs = {r["post_id"]: r["arms"] for r in rows if r.get("event") == STUDY + "_pair"}
    if (
        len(selected) != end["groups"]["under_eight_hours"]["selected"]
        or not selected <= pairs.keys()
    ):
        raise ValueError("Missing young-post comparison")
    valid = set()
    for r in rows:
        if r.get("event") != "draft_attempt" or r.get("mode") != "public":
            continue
        arm = r.get("stage", "").removeprefix(STUDY + "/")
        if (
            arm in ARMS
            and r["stage"] == STUDY + "/" + arm
            and r.get("policy_id") == start["policy_ids"][arm]
            and r.get("verified") is True
            and r.get("outcome") == "positive"
            and r.get("draft_hash")
            and type(r.get("score")) in (int, float)
            and math.isfinite(r["score"])
            and r["score"] > 0
        ):
            valid.add((r["post_id"], arm))
    return {
        pid: (generation, policies["image_plan"])
        for pid in selected
        if all(
            (pid, arm) in valid and pairs[pid][arm]["outcome"] == "positive"
            for arm in ARMS
        )
        and pairs[pid]["image_plan"]["verified_citing_returned_url"] is True
    }


def legacy_citation_cases(db, model, now):
    """Fresh checks for positives withheld solely by the former planner-URL rule."""
    return {
        pid: (generation, policies_for(base)[arm], arm)
        for pid, generation, base, arm in db.execute(
            """SELECT c.post,c.generation,e.incumbent,c.arm FROM public_evidence_retry c
                   JOIN experiments e USING(generation)
                   JOIN public_feed_impressions i ON i.post=c.post AND i.created>? AND i.created<=?
                   WHERE e.mode='public' AND e.model=? AND c.arm IN (?,?)
                     AND c.citation_policy IS NULL AND c.outcome='NO RETRIEVED CITATION'
                     AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.post=c.post AND s.mode='public')
                     AND NOT EXISTS(SELECT 1 FROM work w WHERE w.post=c.post AND w.mode=?
                                    AND (w.retry_at IS NULL OR w.retry_at>?))""",
            (
                now - 8 * 3600,
                now,
                model,
                *ARMS,
                "public/" + model + "/" + CITATION_RECHECK,
                now,
            ),
        )
    }


def pending(db, model, candidates, posts, now, *, phase=RECHECK):
    key = "public/" + model
    for post in sorted(posts, key=lambda item: item.post.created_at):
        pid = post.post.post_id
        if (
            pid not in candidates
            or not 0 <= now - post.post.created_at.timestamp() < 8 * 3600
        ):
            continue
        eligible = db.execute(
            """
            SELECT 1 FROM work w JOIN public_feed_impressions i ON w.post=i.post
            WHERE w.mode=? AND w.post=? AND w.retry_at IS NULL AND i.created>? AND i.created<=?
              AND EXISTS(SELECT 1 FROM public_attempts a WHERE a.post=w.post)
              AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=w.post)
              AND NOT EXISTS(SELECT 1 FROM quality_assignments a WHERE a.mode='public' AND a.post=w.post
                             AND (a.outcome IS NULL OR a.outcome!='skipped'))
              AND NOT EXISTS(SELECT 1 FROM pairs p WHERE p.model=? AND p.post=w.post AND p.challenger='shadow_pending')
              AND NOT EXISTS(SELECT 1 FROM public_evidence_retry c WHERE c.post=w.post AND (c.outcome IS NULL OR c.outcome='error'))
              AND NOT EXISTS(SELECT 1 FROM public_shadow_rechecks c WHERE c.post=w.post AND (c.outcome IS NULL OR c.outcome='error'))
              AND NOT EXISTS(SELECT 1 FROM work r WHERE r.post=w.post AND r.mode=? AND (r.retry_at IS NULL OR r.retry_at>?))
        """,
            (key, pid, now - 8 * 3600, now, model, key + "/" + phase, now),
        ).fetchone()
        if eligible:
            return (post, *candidates[pid])
    return None

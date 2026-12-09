"""Compare fresh source searches on public posts whose original serving attempt lacked evidence."""

import json
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
from urllib.parse import urldefrag

import public_image_query
import rsi
import rsi_feedback
from funnel import remember_timed_gap_draft
from iterate import record
from note_writer.source_records import citation_links
from note_writer.write_note import (
    READER_QUERY_RECIPE,
    attached_images,
    reader_suggestions,
)
from quality import PUBLIC_AGE, rate, rating_label

TRIAL = "public_evidence_retry_v1"
QUERY_ARMS = ("post_only", "reader_clues")
ORIGINAL_ARMS = ("repeat", "targeted")
SHADOW_RECHECK = "confirmed_shadow_research"
COMPARISONS = {
    **dict.fromkeys(ORIGINAL_ARMS, "evidence_search"),
    **dict.fromkeys(QUERY_ARMS, "reader_query"),
    SHADOW_RECHECK: "shadow_reproduction",
    **dict.fromkeys(public_image_query.ARMS, "quality_image_query"),
}
OUTCOMES = ("DRAFT FAILED EVIDENCE CHECK", "NOT ENOUGH EVIDENCE")
GUIDANCE = (
    "Identify the specific factual premise that could materially change interpretation of the author's claim. "
    "Search for the original record with authority over that premise, such as an issuing body's dated decision, "
    "the original dataset with its definition, or the earliest attributable publication of the exact media. "
    "Check whether it concerns the same subject, time and scope. Cite it only if it directly establishes "
    "the necessary correction. Abstain if no such evidence is available."
)


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS public_evidence_retry(
        post TEXT PRIMARY KEY, generation INTEGER NOT NULL, initial TEXT NOT NULL, arm TEXT NOT NULL,
        enrolled REAL NOT NULL, outcome TEXT, generated INTEGER DEFAULT 0, retry_at REAL DEFAULT 0)""")
    existing = {
        row[1] for row in db.execute("PRAGMA table_info(public_evidence_retry)")
    }
    for column, dtype in (
        ("citation_policy", "TEXT"),
        ("publication_route", "TEXT"),
        ("frozen_clues", "TEXT"),
        ("returned_source", "INTEGER"),
        ("verified_citing_source", "INTEGER"),
        ("exact_rating_72h", "TEXT"),
        ("serving_sample", "TEXT NOT NULL DEFAULT 'paired'"),
    ):
        if column not in existing:
            db.execute(f"ALTER TABLE public_evidence_retry ADD COLUMN {column} {dtype}")
    db.execute("""CREATE TABLE IF NOT EXISTS public_unpaired_gaps(
        generation INTEGER NOT NULL, post TEXT NOT NULL, initial TEXT NOT NULL,
        PRIMARY KEY(generation,post))""")
    db.execute("""CREATE TABLE IF NOT EXISTS public_shadow_rechecks(
        post TEXT PRIMARY KEY, generation INTEGER NOT NULL, initial TEXT NOT NULL, enrolled REAL NOT NULL,
        outcome TEXT, generated INTEGER NOT NULL DEFAULT 0, retry_at REAL NOT NULL DEFAULT 0,
        returned_source INTEGER, verified_citing_source INTEGER, exact_rating_72h TEXT)""")
    db.execute("""CREATE VIEW IF NOT EXISTS public_serving_gaps AS
        SELECT p.generation,p.post,p.incumbent AS initial,'paired' AS serving_sample
        FROM pairs p JOIN experiments e ON e.generation=p.generation AND e.model=p.model
        WHERE e.mode='public' AND p.phase IN ('screen','confirm')
          AND p.incumbent IN ('DRAFT FAILED EVIDENCE CHECK','NOT ENOUGH EVIDENCE')
        UNION ALL
        SELECT u.generation,u.post,u.initial,'unpaired' AS serving_sample
        FROM public_unpaired_gaps u JOIN experiments e ON e.generation=u.generation
        WHERE e.mode='public' AND NOT EXISTS(
            SELECT 1 FROM pairs p WHERE p.generation=u.generation AND p.post=u.post)""")


def pending(db, model, now):
    """Only still-young, previously observed formal posts can enter or resume a retry."""
    return db.execute(
        """SELECT g.post,g.generation,g.initial,g.serving_sample,c.arm
           FROM public_serving_gaps g JOIN experiments e USING(generation)
           JOIN public_feed_impressions i ON i.post=g.post
           LEFT JOIN public_evidence_retry c ON c.post=g.post
           WHERE e.model=? AND i.created>? AND (c.post IS NULL OR
                 (c.generation=g.generation AND (c.outcome IS NULL OR c.outcome='error') AND c.retry_at<=?))
             AND EXISTS(SELECT 1 FROM public_attempts a WHERE a.post=g.post)
             AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=g.post)
             AND NOT EXISTS(SELECT 1 FROM quality_assignments a WHERE a.mode='public' AND a.post=g.post)
           ORDER BY i.seen_at,g.post""",
        (model, now - 8 * 3600, now),
    ).fetchall()


def enroll(db, model, now, reader_contexts=None):
    # Only actual public arrivals with a durable serving decision qualify. The challenger is blinded.
    rows = pending(db, model, now)
    if not rows:
        return
    with db:
        for post, generation, initial, sample, assigned in rows:
            if assigned or (
                reader_contexts is not None and post not in reader_contexts
            ):
                continue
            clues = (
                reader_suggestions(reader_contexts[post])
                if reader_contexts is not None
                else []
            )
            arms = QUERY_ARMS if clues else ORIGINAL_ARMS
            count = db.execute(
                """SELECT count(*) FROM public_evidence_retry
                   WHERE generation=? AND initial=? AND serving_sample=? AND arm IN (?,?)""",
                (generation, initial, sample, *arms),
            ).fetchone()[0]
            trial = TRIAL + "/reader_query" if clues else TRIAL
            if sample == "unpaired":
                trial += "/unpaired"
            seed = f"{trial}/{model}/{generation}/{initial}/{count // 2}"
            first = sha256(seed.encode()).digest()[0] % 2
            arm = arms[(first + count) % 2]
            db.execute(
                """INSERT OR IGNORE INTO public_evidence_retry(post,generation,initial,arm,enrolled,frozen_clues,serving_sample)
                   VALUES(?,?,?,?,?,?,?)""",
                (
                    post,
                    generation,
                    initial,
                    arm,
                    now,
                    json.dumps(clues) if clues else None,
                    sample,
                ),
            )


def enroll_quality_image(db, post, trial, assignment, initial, now):
    """Assign a fresh search after the original quality arm has finished without a Note."""
    if (
        assignment not in ("incumbent", "challenger")
        or initial not in OUTCOMES
        or not 0 <= now - post.post.created_at.timestamp() < 8 * 3600
        or not attached_images(post)
    ):
        return
    pid = post.post.post_id
    sample = "quality_" + assignment
    # A stable allocation survives restarts and is independent of the first draft score.
    key = f"quality_image_query/{trial.model}/{trial.generation}/{pid}"
    arm = public_image_query.ARMS[sha256(key.encode()).digest()[0] % 2]
    db.execute(
        """INSERT OR IGNORE INTO public_evidence_retry(post,generation,initial,arm,enrolled,serving_sample,citation_policy)
           VALUES(?,?,?,?,?,?,'planner_or_verifier')""",
        (pid, trial.generation, initial, arm, now, sample),
    )


def pending_quality_images(db, model, now):
    return db.execute(
        """SELECT c.post,c.generation,c.arm,e.incumbent
           FROM public_evidence_retry c JOIN experiments e USING(generation)
           JOIN quality_assignments a ON a.generation=c.generation AND a.post=c.post AND a.mode='public'
             AND a.outcome='skipped' AND c.serving_sample='quality_'||a.arm
           JOIN public_feed_impressions i ON i.post=c.post AND i.created>? AND i.created<=?
           JOIN work w ON w.post=c.post AND w.mode='public/'||e.model AND w.retry_at IS NULL
           WHERE e.model=? AND e.mode='public' AND c.arm IN (?,?)
             AND (c.outcome IS NULL OR c.outcome='error') AND c.retry_at<=?
             AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.post=c.post AND s.mode='public')
           ORDER BY i.created,c.post""",
        (now - 8 * 3600, now, model, *public_image_query.ARMS, now),
    ).fetchall()


def policy_for(base, arm):
    if arm == "repeat":
        return base
    strategy = rsi.ResearchStrategy.decode(base)
    if arm in QUERY_ARMS:
        return replace(
            strategy,
            search_recipe=strategy.search_recipe or READER_QUERY_RECIPE,
            use_request_suggestions=False,
            reader_query=arm == "reader_clues",
        ).encode()
    if arm != "targeted":
        raise ValueError("Unknown public research arm")
    return replace(
        strategy, instruction=(strategy.instruction + "\n" + GUIDANCE).strip()
    ).encode()


def source_evidence(draft):
    returned = {urldefrag(url).url for url in draft.research_urls}
    cited = citation_links(draft.note.note_text) if draft.note else ()
    return bool(returned), any(urldefrag(url).url in returned for url in cited)


def publication_route(draft, cites_planner_source):
    if cites_planner_source:
        return "preliminary_source"
    if draft.all_citations_opened:
        return "all_citations_opened_by_verifier"
    return None


def enroll_shadow_rechecks(db, model, now):
    # Only after the serving decision and any assigned evidence retry have finished.
    with db:
        db.execute(
            """INSERT OR IGNORE INTO public_shadow_rechecks(post,generation,initial,enrolled)
               SELECT p.post,p.generation,p.incumbent,? FROM pairs p
               JOIN experiments e ON e.generation=p.generation AND e.mode='public' AND e.model=p.model
               JOIN public_feed_impressions i ON i.post=p.post
               JOIN work w ON w.post=p.post AND w.mode='public/'||p.model AND w.retry_at IS NULL
               LEFT JOIN public_evidence_retry c ON c.post=p.post AND c.generation=p.generation
               WHERE p.model=? AND p.phase IN ('screen','confirm') AND p.challenger='positive'
                 AND i.created>? AND i.created<=? AND EXISTS(SELECT 1 FROM public_attempts a WHERE a.post=p.post)
                 AND (p.incumbent='nonpositive' OR
                     (p.incumbent IN (?,?) AND c.outcome IS NOT NULL AND c.outcome NOT IN ('positive','error','expired')))
                 AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=p.post)
                 AND NOT EXISTS(SELECT 1 FROM quality_assignments a WHERE a.mode='public' AND a.post=p.post)""",
            (now, model, now - 8 * 3600, now, *OUTCOMES),
        )


def pending_shadow_rechecks(db, model, now):
    return db.execute(
        """SELECT c.post,c.generation,e.challenger FROM public_shadow_rechecks c
           JOIN experiments e ON e.generation=c.generation AND e.mode='public' AND e.model=?
           JOIN public_feed_impressions i ON i.post=c.post AND i.created>?
           WHERE (c.outcome IS NULL OR c.outcome='error') AND c.retry_at<=?
             AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=c.post)
             AND NOT EXISTS(SELECT 1 FROM quality_assignments a WHERE a.mode='public' AND a.post=c.post)
           ORDER BY i.created,c.enrolled,c.post""",
        (model, now - 8 * 3600, now),
    )


def run(
    db,
    model,
    posts,
    limit,
    log,
    assess,
    flush,
    start,
    end,
    *,
    reader_query=False,
    recheck_shadows=False,
    quality_images=False,
    learn=False,
):
    now = time.time()
    if now >= end:
        return 0
    current = {
        p.post.post_id: p
        for p in posts
        if now - 8 * 3600 < p.post.created_at.timestamp() <= now
    }
    enroll(db, model, now, current if reader_query else None)
    if recheck_shadows:
        enroll_shadow_rechecks(db, model, now)
    if limit <= 0 or not current:
        return 0
    choices = []
    for pid, generation, arm, base, clues in db.execute(
        """
            SELECT c.post,c.generation,c.arm,e.incumbent,c.frozen_clues FROM public_evidence_retry c
            JOIN experiments e ON c.generation=e.generation AND e.mode='public' AND e.model=?
            JOIN public_feed_impressions i ON i.post=c.post AND i.created>?
            WHERE (c.outcome IS NULL OR c.outcome='error') AND c.retry_at<=?
            AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=c.post)
            AND NOT EXISTS(SELECT 1 FROM quality_assignments a WHERE a.mode='public' AND a.post=c.post)
            ORDER BY i.created,c.enrolled,c.post""",
        (model, now - 8 * 3600, now),
    ):
        if pid in current:
            post = current[pid]
            if arm in QUERY_ARMS:
                post = post.model_copy(
                    update={
                        "note_request_suggestions": [
                            {"suggestion": clue} for clue in json.loads(clues)
                        ]
                    }
                )
            choices.append((post, generation, arm, policy_for(base, arm)))
            if len(choices) >= limit:
                break
    if recheck_shadows and len(choices) < limit:
        for pid, generation, policy in pending_shadow_rechecks(db, model, now):
            if pid in current:
                choices.append((current[pid], generation, SHADOW_RECHECK, policy))
                if len(choices) >= limit:
                    break
    if quality_images and len(choices) < limit:
        for pid, generation, arm, base in pending_quality_images(db, model, now):
            if pid in current and attached_images(current[pid]):
                choices.append(
                    (
                        current[pid],
                        generation,
                        arm,
                        public_image_query.policies_for(base)[arm],
                    )
                )
                if len(choices) >= limit:
                    break
    if not choices:
        return 0
    with ThreadPoolExecutor(max_workers=len(choices)) as pool:
        jobs = {
            pool.submit(
                assess, post, log, policy, mode="public", trace_stage=TRIAL + "/" + arm
            ): (post, generation, arm, policy)
            for post, generation, arm, policy in choices
        }
        for job in as_completed(jobs):
            post, generation, arm, policy = jobs[job]
            pid = post.post.post_id
            try:
                draft = job.result()
            except Exception as exc:  # noqa: BLE001 -- retry a failed search independently of ordinary service
                record(
                    log, event="public_evidence_retry_error", error=type(exc).__name__
                )
                draft = None
            done = time.time()
            outcome = draft.outcome if draft else "error"
            if outcome == "positive" and (
                not draft.note
                or draft.note.post_id != pid
                or draft.score is None
                or not math.isfinite(draft.score)
                or draft.score <= 0
            ):
                outcome = "error"
            found, cited = (
                source_evidence(draft) if draft and outcome != "error" else (None, None)
            )
            route = None
            if outcome == "positive" and arm in public_image_query.ARMS:
                route = publication_route(draft, cited)
                if route is None:
                    outcome = "NO CHECKED CITATION"
            generated = bool(draft and (draft.generated or draft.note is not None))
            created = post.post.created_at.timestamp()
            if done >= end or done - created >= 8 * 3600:
                outcome = "expired"
            queued = False
            with db:
                table = (
                    "public_shadow_rechecks"
                    if arm == SHADOW_RECHECK
                    else "public_evidence_retry"
                )
                db.execute(
                    f"""UPDATE {table} SET outcome=?,generated=max(generated,?),retry_at=?,
                       returned_source=?,verified_citing_source=? WHERE post=?""",
                    (
                        outcome,
                        generated,
                        done + 900 if outcome == "error" else 0,
                        found,
                        cited,
                        pid,
                    ),
                )
                if arm in public_image_query.ARMS:
                    db.execute(
                        """UPDATE public_evidence_retry SET citation_policy='planner_or_verifier',
                               publication_route=? WHERE post=?""",
                        (route if outcome == "positive" else None, pid),
                    )
                if done < end:
                    if generated:
                        remember_timed_gap_draft(db, pid, done)
                    db.execute(
                        """INSERT INTO public_attempts VALUES(?,?,?)
                               ON CONFLICT(window_start,post) DO UPDATE SET drafted=max(drafted,excluded.drafted)""",
                        (start if done >= start else 0, pid, generated),
                    )
                if outcome == "positive":
                    queued = (
                        db.execute(
                            """INSERT OR IGNORE INTO submissions
                        (mode,post,generation,arm,body,stage,at,created,policy_id,draft_digest)
                        VALUES('public',?,?,?,?, 'ready',?,?,?,?)""",
                            (
                                pid,
                                generation,
                                TRIAL + "/" + arm,
                                draft.note.model_dump_json(),
                                done,
                                created,
                                sha256(
                                    (TRIAL + "/" + arm + "/" + policy).encode()
                                ).hexdigest()[:12],
                                sha256(draft.note.note_text.encode()).hexdigest(),
                            ),
                        ).rowcount
                        == 1
                    )
                verified_negative = (
                    outcome == "nonpositive" and draft.note is not None
                    and draft.note.post_id == pid and draft.score is not None
                    and math.isfinite(draft.score) and draft.score <= 0
                )
                if learn and (queued or verified_negative):
                    trial = rsi.Trial(generation, model, policy, "", TRIAL)
                    rsi_feedback.remember_examples(
                        db, "public", post, trial, (draft, None, arm, draft)
                    )
            record(
                log,
                event="public_evidence_retry_result",
                mode="public",
                arm=arm,
                outcome=outcome,
                queued=queued,
            )
            if queued:
                flush(db, log, "public")
    return len(choices)


def observe_rating(db, post, digest, age, rating):
    label = rating_label(rating)
    if not digest or not label or not PUBLIC_AGE <= age < PUBLIC_AGE + 12 * 3600:
        return
    db.execute(
        """UPDATE public_evidence_retry AS c SET exact_rating_72h=?
           WHERE c.post=? AND c.exact_rating_72h IS NULL
             AND EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=c.post
                    AND s.generation=c.generation AND s.arm=?||'/'||c.arm AND s.draft_digest=?)""",
        (label, post, TRIAL, digest),
    )
    db.execute(
        """UPDATE public_shadow_rechecks AS c SET exact_rating_72h=?
           WHERE c.post=? AND c.exact_rating_72h IS NULL AND EXISTS(
             SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=c.post AND s.generation=c.generation
               AND s.arm=? AND s.draft_digest=?)""",
        (label, post, TRIAL + "/" + SHADOW_RECHECK, digest),
    )


def coverage(db, start, end, now):
    groups = defaultdict(Counter)
    for (
        sample,
        seen,
        created,
        enrolled,
        outcome,
        other_submission,
        reserved,
    ) in db.execute(
        """SELECT g.serving_sample,i.seen_at,i.created,c.enrolled,c.outcome,
                  EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=g.post),
                  EXISTS(SELECT 1 FROM quality_assignments a WHERE a.mode='public' AND a.post=g.post)
           FROM public_serving_gaps g JOIN public_feed_impressions i ON i.post=g.post
           LEFT JOIN public_evidence_retry c ON c.generation=g.generation AND c.post=g.post
           WHERE i.seen_at<? AND i.seen_at<=?
             AND EXISTS(SELECT 1 FROM public_attempts a WHERE a.post=g.post)""",
        (end, now),
    ):
        period = "before_scoring" if seen < start else "scoring_window"
        group = groups[period, sample]
        if enrolled is not None:
            category = "enrolled"
        elif reserved or other_submission:
            category = "otherwise_assigned_or_submitted"
        elif now >= end or now >= created + 8 * 3600:
            category = "expired_before_enrollment"
        else:
            category = "still_young_unassigned"
        group.update([category, "observed_gaps"])
        group["completed_research"] += int(
            outcome is not None and outcome not in ("error", "expired")
        )
    return [
        {"first_seen_period": period, "serving_sample": sample, **counts}
        for (period, sample), counts in sorted(groups.items())
    ]


def results(db, start, end, now):
    groups = defaultdict(lambda: (Counter(), [], Counter()))
    for (
        initial,
        sample,
        arm,
        enrolled,
        created,
        outcome,
        generated,
        stage,
        exact_rating,
        rating,
        submitted_at,
        returned,
        cited,
        citation_policy,
        route,
    ) in db.execute(
        """
        SELECT c.initial,c.serving_sample,c.arm,c.enrolled,i.created,c.outcome,c.generated,s.stage,
               c.exact_rating_72h,s.rating,s.at,c.returned_source,c.verified_citing_source,c.citation_policy,c.publication_route
        FROM (
            SELECT initial,serving_sample,arm,enrolled,outcome,generated,exact_rating_72h,returned_source,
                   verified_citing_source,post,generation,citation_policy,publication_route FROM public_evidence_retry
            UNION ALL
            SELECT initial,'paired',?,enrolled,outcome,generated,exact_rating_72h,returned_source,
                   verified_citing_source,post,generation,NULL,NULL FROM public_shadow_rechecks
        ) c JOIN public_feed_impressions i USING(post)
        LEFT JOIN submissions s ON s.mode='public' AND c.post=s.post AND s.generation=c.generation
          AND s.arm=?||'/'||c.arm
    """,
        (SHADOW_RECHECK, TRIAL),
    ):
        period = "before_scoring" if enrolled < start else "scoring_window"
        rule = (
            (citation_policy or "preliminary_only")
            if arm in public_image_query.ARMS
            else ""
        )
        counts, grades, reasons = groups[period, initial, sample, arm, rule]
        if rule:
            counts["verified_positive_prechecks"] += int(
                outcome in ("positive", "NO CHECKED CITATION", "NO RETRIEVED CITATION")
            )
            counts["positive_via_verifier_pages"] += int(
                route == "all_citations_opened_by_verifier"
            )
        counts.update(
            assigned=1,
            attempted=int(outcome is not None),
            drafted=generated,
            source_outcome_observed=int(returned is not None),
            returned_source=int(bool(returned)),
            verified_citing_returned_url=int(bool(cited)),
            waiting_for_attempt=int(
                outcome in (None, "error") and created + 8 * 3600 > now and now < end
            ),
            aged_out_before_completion=int(
                outcome in (None, "error") and (created + 8 * 3600 <= now or now >= end)
            ),
            verified_positive=int(outcome == "positive"),
            confirmed=int(stage == "confirmed"),
            currently_crh=int(stage == "confirmed" and rating_label(rating) == "CRH"),
        )
        reasons[outcome or "untried"] += 1
        if stage == "confirmed":
            grades.append(None if exact_rating is None else int(exact_rating == "CRH"))
            counts.update(
                exact_nmr_at_72h=int(exact_rating == "NMR"),
                exact_crnh_at_72h=int(exact_rating == "CRNH"),
                awaiting_72h=int(
                    exact_rating is None and now < submitted_at + PUBLIC_AGE
                ),
                mature_unobserved=int(
                    exact_rating is None and now >= submitted_at + PUBLIC_AGE
                ),
            )
    return [
        {
            "enrollment_period": period,
            "initial_serving_outcome": initial,
            "serving_sample": sample,
            "research_arm": arm,
            "comparison": COMPARISONS[arm],
            **({"citation_policy": rule} if rule else {}),
            **counts,
            "outcomes": dict(reasons),
            "exact_crh_at_72h": rate(grades),
            "known_72h_crh_yield": {
                "successful": grades.count(1),
                "assigned": counts["assigned"],
                "drafted": counts["drafted"],
                "confirmed": counts["confirmed"],
                "awaiting_72h": counts["awaiting_72h"],
                "mature_unobserved": counts["mature_unobserved"],
            },
        }
        for (period, initial, sample, arm, rule), (counts, grades, reasons) in sorted(
            groups.items()
        )
    ]

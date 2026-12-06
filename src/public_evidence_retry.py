"""Compare fresh source searches on public posts whose original serving attempt lacked evidence."""

import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256

import rsi
from iterate import record
from quality import rate, rating_label

TRIAL = "public_evidence_retry_v1"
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


def enroll(db, model, now):
    # Only actual public arrivals with a durable serving decision qualify. The challenger is blinded.
    rows = db.execute(
        """
        SELECT p.post,p.generation,p.incumbent FROM pairs p
        JOIN experiments e ON e.generation=p.generation AND e.mode='public'
        JOIN public_feed_impressions i ON i.post=p.post AND i.created>?
        WHERE p.model=? AND p.phase IN ('screen','confirm') AND p.incumbent IN (?,?)
        AND EXISTS(SELECT 1 FROM public_attempts a WHERE a.post=p.post)
        AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=p.post)
        AND NOT EXISTS(SELECT 1 FROM public_evidence_retry c WHERE c.post=p.post)
        ORDER BY i.seen_at,p.post
    """,
        (now - 8 * 3600, model, *OUTCOMES),
    ).fetchall()
    if not rows:
        return
    with db:
        for post, generation, initial in rows:
            count = db.execute(
                "SELECT count(*) FROM public_evidence_retry WHERE generation=? AND initial=?",
                (generation, initial),
            ).fetchone()[0]
            # In each consecutive pair, randomize which arrival gets the targeted search first.
            seed = f"{TRIAL}/{model}/{generation}/{initial}/{count // 2}"
            first = sha256(seed.encode()).digest()[0] % 2
            arm = ("repeat", "targeted")[(first + count) % 2]
            db.execute(
                "INSERT OR IGNORE INTO public_evidence_retry(post,generation,initial,arm,enrolled) VALUES(?,?,?,?,?)",
                (post, generation, initial, arm, now),
            )


def policy_for(base, arm):
    if arm == "repeat":
        return base
    strategy = rsi.ResearchStrategy.decode(base)
    return replace(
        strategy, instruction=(strategy.instruction + "\n" + GUIDANCE).strip()
    ).encode()


def run(db, model, posts, limit, log, assess, flush, start, end):
    now = time.time()
    if now >= end:
        return
    enroll(db, model, now)
    if limit <= 0 or not posts:
        return
    current = {
        p.post.post_id: p
        for p in posts
        if p.post.created_at.timestamp() > now - 8 * 3600
    }
    choices = []
    for pid, generation, arm, base in db.execute(
        """
            SELECT c.post,c.generation,c.arm,e.incumbent FROM public_evidence_retry c
            JOIN experiments e ON c.generation=e.generation AND e.mode='public' AND e.model=?
            JOIN public_feed_impressions i ON i.post=c.post AND i.created>?
            WHERE (c.outcome IS NULL OR c.outcome='error') AND c.retry_at<=?
            AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=c.post)
            ORDER BY i.created,c.enrolled,c.post""",
        (model, now - 8 * 3600, now),
    ):
        if pid in current:
            choices.append((current[pid], generation, arm, policy_for(base, arm)))
            if len(choices) >= limit:
                break
    if not choices:
        return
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
            generated = bool(draft and (draft.generated or draft.note is not None))
            created = post.post.created_at.timestamp()
            if done >= end or done - created >= 8 * 3600:
                outcome = "expired"
            queued = False
            with db:
                db.execute(
                    """UPDATE public_evidence_retry SET outcome=?,generated=max(generated,?),retry_at=? WHERE post=?""",
                    (outcome, generated, done + 900 if outcome == "error" else 0, pid),
                )
                if done < end:
                    db.execute(
                        """INSERT INTO public_attempts VALUES(?,?,?)
                               ON CONFLICT(window_start,post) DO UPDATE SET drafted=max(drafted,excluded.drafted)""",
                        (start if done >= start else 0, pid, generated),
                    )
                if (
                    outcome == "positive"
                    and draft.note
                    and draft.score is not None
                    and draft.score > 0
                ):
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


def results(db, start, end, now):
    groups = defaultdict(lambda: (Counter(), [], Counter()))
    for (
        initial,
        arm,
        enrolled,
        created,
        outcome,
        generated,
        stage,
        grade,
        rating,
    ) in db.execute(
        """
        SELECT c.initial,c.arm,c.enrolled,i.created,c.outcome,c.generated,s.stage,
               CASE WHEN s.draft_digest=s.receipt_digest THEN q.value END,s.rating
        FROM public_evidence_retry c JOIN public_feed_impressions i USING(post)
        LEFT JOIN submissions s ON s.mode='public' AND c.post=s.post AND s.generation=c.generation
          AND s.arm=?||'/'||c.arm
        LEFT JOIN official_quality q ON q.mode='public' AND q.post=s.post
    """,
        (TRIAL,),
    ):
        period = "before_scoring" if enrolled < start else "scoring_window"
        counts, grades, reasons = groups[period, initial, arm]
        counts.update(
            assigned=1,
            attempted=int(outcome is not None),
            drafted=generated,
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
            grades.append(grade)
    return [
        {
            "enrollment_period": period,
            "initial_serving_outcome": initial,
            "research_arm": arm,
            **counts,
            "outcomes": dict(reasons),
            "exact_crh_at_72h": rate(grades),
        }
        for (period, initial, arm), (counts, grades, reasons) in sorted(groups.items())
    ]

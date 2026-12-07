"""Prospectively compare two rewrites of verified, nonpositive formal drafts."""

import math
from collections import Counter, defaultdict
from hashlib import sha256

from quality import PUBLIC_AGE, rate, rating_label
from replay_recheck import PUBLIC_REVISION, pending_public_revisions

PHASE = "public_revision_trial"


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS public_revision_studies(
            model TEXT, trait TEXT, activated REAL NOT NULL, PRIMARY KEY(model,trait));
        CREATE TABLE IF NOT EXISTS public_revision_cases(
            post TEXT PRIMARY KEY, model TEXT NOT NULL, trait TEXT NOT NULL, arm TEXT NOT NULL,
            generation INTEGER NOT NULL, original TEXT, digest TEXT NOT NULL, enrolled REAL NOT NULL,
            outcome TEXT, drafted INTEGER NOT NULL DEFAULT 0, exact_72h TEXT);
    """)


def activate(db, model, trait, now):
    with db:
        db.execute(
            "INSERT OR IGNORE INTO public_revision_studies VALUES(?,?,?)",
            (model, trait, now),
        )


def enroll(db, model, trait, now, replay_reserved):
    # Freeze the best available verified negative before the arm is assigned.
    inputs = {}
    for pid, draft, digest, generation, score in db.execute(
        """SELECT e.post,e.draft,e.digest,e.generation,e.score FROM learning_examples e
           JOIN public_feed_impressions i ON i.post=e.post
           WHERE e.mode='public' AND e.model=? AND e.positive=0 AND e.score<=0
             AND i.created>? AND i.created<=?
             AND NOT EXISTS(SELECT 1 FROM public_revision_cases c WHERE c.post=e.post)
             AND NOT EXISTS(SELECT 1 FROM learning_examples l WHERE l.model=e.model AND l.post=e.post
                            AND l.mode='public' AND l.positive=1)
             AND NOT EXISTS(SELECT 1 FROM pairs p JOIN experiments t ON t.generation=p.generation
                            WHERE t.mode='public' AND p.post=e.post AND p.model=e.model
                            AND (p.challenger IN ('positive','shadow_pending') OR p.incumbent='positive'))
             AND NOT EXISTS(SELECT 1 FROM work w WHERE w.post=e.post AND w.mode=?)
           ORDER BY e.post,e.score DESC,e.digest""",
        (model, now - 8 * 3600, now, f"public/{model}/{PUBLIC_REVISION}"),
    ):
        if (
            pid not in replay_reserved
            and math.isfinite(score)
            and sha256(draft.encode()).hexdigest() == digest
        ):
            inputs.setdefault(pid, (draft, digest, generation))
    eligible = pending_public_revisions(db, model, inputs, now, phase=PHASE)
    with db:
        for pid, (draft, digest, generation) in eligible.items():
            arm = (
                "guided"
                if sha256(f"{PHASE}/{trait}/{pid}".encode()).digest()[0] < 128
                else "standard"
            )
            db.execute(
                """INSERT OR IGNORE INTO public_revision_cases
                   (post,model,trait,arm,generation,original,digest,enrolled) VALUES(?,?,?,?,?,?,?,?)""",
                (pid, model, trait, arm, generation, draft, digest, now),
            )


def pending(db, model, trait, now):
    inputs = {
        pid: (draft, generation, trait, arm)
        for pid, draft, generation, arm in db.execute(
            """SELECT c.post,c.original,c.generation,c.arm FROM public_revision_cases c
               JOIN public_feed_impressions i ON i.post=c.post
               WHERE c.model=? AND c.trait=? AND c.original IS NOT NULL AND i.created>?
                 AND (c.outcome IS NULL OR c.outcome='error')""",
            (model, trait, now - 8 * 3600),
        )
    }
    return pending_public_revisions(db, model, inputs, now, phase=PHASE)


def finish(db, post, decision):
    db.execute(
        """UPDATE public_revision_cases SET outcome=?, drafted=max(drafted,?),
           original=CASE WHEN ?='error' THEN original END WHERE post=?""",
        (
            decision.outcome,
            int(decision.generated or decision.note is not None),
            decision.outcome,
            post,
        ),
    )


def observe_rating(db, post, digest, age, rating):
    label = rating_label(rating)
    if digest and label and PUBLIC_AGE <= age < PUBLIC_AGE + 12 * 3600:
        db.execute(
            """UPDATE public_revision_cases AS c SET exact_72h=?
               WHERE c.post=? AND c.exact_72h IS NULL AND EXISTS(
                   SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=c.post
                     AND s.generation=c.generation AND s.arm=?||'/'||c.trait||'/'||c.arm
                     AND s.draft_digest=? AND s.stage IN ('sending','confirmed'))""",
            (label, post, PHASE, digest),
        )


def results(db, start, end, now):
    groups = defaultdict(list)
    for row in db.execute(
        """SELECT c.model,c.trait,c.arm,i.seen_at>=t.activated,c.enrolled,i.created,c.outcome,c.drafted,
                  s.stage,s.note_id,s.at,s.draft_digest=s.receipt_digest,s.rating,c.exact_72h
           FROM public_revision_cases c JOIN public_revision_studies t USING(model,trait)
           JOIN public_feed_impressions i USING(post)
           LEFT JOIN submissions s ON s.mode='public' AND s.post=c.post AND s.generation=c.generation
               AND s.arm=?||'/'||c.trait||'/'||c.arm""",
        (PHASE,),
    ):
        model, trait, arm, fresh, enrolled, *values = row
        period = "before_scoring" if enrolled < start else "scoring_window"
        cohort = "fresh_arrivals" if fresh else "already_seen_at_activation"
        groups[model, trait, period, cohort, arm].append(values)

    report = []
    for (model, trait, period, cohort, arm), rows in sorted(groups.items()):
        counts = Counter(awaiting_72h=0, observation_window_open=0, missed_72h_window=0)
        statuses, mature = Counter(), Counter()
        grades = []
        for created, outcome, drafted, stage, nid, at, matched, rating, exact in rows:
            counts.update(
                assigned=1,
                attempted=int(outcome is not None),
                drafted=drafted,
                verified_positive=int(outcome == "positive"),
                errors=int(outcome == "error"),
                expired_unfinished=int(
                    outcome in (None, "error") and now >= min(end, created + 8 * 3600)
                ),
            )
            if stage != "confirmed" or not nid:
                continue
            statuses[
                (rating_label(rating) or "unknown") if matched else "unmatched_text"
            ] += 1
            if exact:
                mature[exact] += 1
            grades.append(int(exact == "CRH") if exact else None)
            if exact is None:
                age = now - at
                if age < PUBLIC_AGE:
                    counts["awaiting_72h"] += 1
                elif age < PUBLIC_AGE + 12 * 3600:
                    counts["observation_window_open"] += 1
                else:
                    counts["missed_72h_window"] += 1
        report.append(
            dict(
                model=model,
                criterion=trait,
                enrollment_period=period,
                cohort=cohort,
                arm=arm,
                **counts,
                confirmed=len(grades),
                exact_text_current_status=dict(statuses),
                exact_status_at_72h=dict(mature),
                crh_at_72h=rate(grades),
            )
        )
    return report

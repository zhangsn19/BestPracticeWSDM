"""Compare a reverified near-zero public draft with usual service before scoring begins."""

import math
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256

from data_models import ProposedMisleadingNote
from iterate import record
from note_writer.source_records import citation_links
from note_writer.write_note import URL_PATTERN
from public_source_review import verify_positive
from quality import rating_label, snowflake_timestamp

ARM = "public_precheck_pilot_v1"
LIMIT = 8 * 3600
SLOTS = 6


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS public_precheck_pilot (
        post TEXT PRIMARY KEY, enrolled REAL NOT NULL, model TEXT NOT NULL,
        arm TEXT NOT NULL, stage TEXT NOT NULL, score REAL NOT NULL, digest TEXT NOT NULL,
        body TEXT NOT NULL, generation INTEGER NOT NULL, outcome TEXT, retry_at REAL DEFAULT 0
    )""")

    db.execute("""CREATE TABLE IF NOT EXISTS public_precheck_texts (
        post TEXT NOT NULL,digest TEXT NOT NULL,text TEXT NOT NULL,score REAL NOT NULL,
        checked REAL NOT NULL,PRIMARY KEY(post,digest))""")


def capture(path, post, text, score, checked):
    # Unsubmitted text stays in the private writer database for later dated archive comparisons.
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute(
            "INSERT OR IGNORE INTO public_precheck_texts VALUES(?,?,?,?,?)",
            (post, sha256(text.encode()).hexdigest(), text, score, checked),
        )


def stopped(db):
    return bool(
        db.execute(
            """SELECT 1 FROM submissions s
        JOIN public_precheck_pilot p ON s.post=p.post AND s.draft_digest=p.digest
        JOIN public_status_changes c ON c.note_id=s.note_id AND c.rating='CRNH'
        WHERE s.mode='public' AND s.arm=? AND s.receipt_digest=p.digest LIMIT 1""",
            (ARM,),
        ).fetchone()
    )


def enroll(db, model, post, initial, revision, generation, now, start):
    """Called within the ordinary serving transaction after the normal rewrite was withheld."""
    if now >= start or not 0 <= now - post.created_at.timestamp() < LIMIT:
        return
    for stage, draft in (("initial", initial), ("rewrite", revision)):
        if not draft or draft.outcome != "nonpositive" or not draft.note:
            continue
        note, score = draft.note, draft.score
        if (
            note.post_id == post.post_id
            and type(score) in (float, int)
            and math.isfinite(score)
            and -0.25 <= score <= 0
            and note.misleading_tags
            and citation_links(note.note_text)
            and 0 < len(URL_PATTERN.sub("", note.note_text).strip()) <= 280
        ):
            break
    else:
        return
    # Only enroll new arrivals. A process restart reuses the original start and assignments.
    active = db.execute("SELECT value FROM state WHERE key=?", (ARM,)).fetchone()
    row = db.execute(
        "SELECT seen_at FROM public_feed_impressions WHERE post=?", (post.post_id,)
    ).fetchone()
    if not active or not row or not float(active[0]) <= row[0] <= now or stopped(db):
        return
    n = db.execute("SELECT count(*) FROM public_precheck_pilot").fetchone()[0]
    if n >= SLOTS:
        return
    flip = sha256(f"{ARM}/{n // 2}".encode()).digest()[0] % 2
    arm = ("usual", "allow_verified")[(flip + n) % 2]
    db.execute(
        """INSERT OR IGNORE INTO public_precheck_pilot
        (post,enrolled,model,arm,stage,score,digest,body,generation)
        VALUES(?,?,?,?,?,?,?,?,?)""",
        (
            post.post_id,
            now,
            model,
            arm,
            stage,
            score,
            sha256(note.note_text.encode()).hexdigest(),
            note.model_dump_json(),
            generation,
        ),
    )


def pending(db, model, now, start):
    if now >= start or stopped(db):
        return []
    return db.execute(
        """SELECT p.post,p.arm,p.body,p.digest,p.generation
        FROM public_precheck_pilot p JOIN public_feed_impressions i USING(post)
        WHERE p.model=? AND p.outcome IS NULL AND p.retry_at<=? AND i.created>? AND i.created<=?
        AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.post=p.post AND s.mode='public')
        ORDER BY p.enrolled,p.post""",
        (model, now, now - LIMIT, now),
    )


def step(db, model, posts, log, hosts, start):
    now = time.time()
    visible = {
        p.post.post_id: p
        for p in posts
        if 0 <= now - p.post.created_at.timestamp() < LIMIT
    }
    candidate = next(
        (r for r in pending(db, model, now, start) if r[0] in visible), None
    )
    if candidate is None:
        return 0
    pid, arm, body, digest, gen = candidate
    post = visible[pid]
    note = ProposedMisleadingNote.model_validate_json(body)
    if note.post_id != pid or digest != sha256(note.note_text.encode()).hexdigest():
        raise ValueError("Pilot draft identity mismatch")
    try:
        # The verifier checks necessity, every factual assertion, and every cited page.
        route = verify_positive(post, note, hosts)
    except Exception as exc:  # noqa: BLE001 -- retry this same verification
        with db:
            db.execute(
                "UPDATE public_precheck_pilot SET retry_at=? WHERE post=?",
                (time.time() + 300, pid),
            )
        record(
            log,
            event="public_precheck_pilot_retry",
            post_id=pid,
            error=type(exc).__name__,
        )
        return 1
    now = time.time()
    created = post.post.created_at.timestamp()
    with db:
        outcome = "citations_or_necessity_unverified"
        if now >= min(start, created + LIMIT) or stopped(db):
            outcome = "closed"
        elif route:
            outcome = "usual_verified"
            if arm == "allow_verified":
                inserted = db.execute(
                    """INSERT OR IGNORE INTO submissions
                    (mode,post,generation,arm,body,stage,at,created,policy_id,draft_digest)
                    VALUES('public',?,?,?,?,'ready',?,?,?,?)""",
                    (pid, gen, ARM, body, now, created, ARM, digest),
                ).rowcount
                outcome = "queued" if inserted else "already_submitted"
        db.execute(
            "UPDATE public_precheck_pilot SET outcome=? WHERE post=?", (outcome, pid)
        )
    record(
        log,
        event="public_precheck_pilot_review",
        post_id=pid,
        arm=arm,
        outcome=outcome,
        citation_route=route,
        draft_hash=digest,
    )
    return 1


def metrics(db, now, start):
    closed = stopped(db)
    groups = defaultdict(Counter)
    rows = db.execute(
        """SELECT p.arm,p.outcome,p.digest,i.created,s.stage,s.arm,s.draft_digest,
        s.receipt_digest,s.note_id,s.rating,r.rating,r.observed_age
        FROM public_precheck_pilot p JOIN public_feed_impressions i USING(post)
        LEFT JOIN submissions s ON s.post=p.post AND s.mode='public'
        LEFT JOIN public_rating_receipts r ON r.post=s.post AND r.note_id=s.note_id
          AND r.digest=s.receipt_digest AND r.age_hours=72 WHERE p.enrolled<=?""",
        (now,),
    )
    for (
        arm,
        outcome,
        digest,
        created,
        stage,
        submit_arm,
        local,
        receipt,
        nid,
        rating,
        landmark,
        age,
    ) in rows:
        g = groups[arm]
        g["assigned"] += 1
        if outcome is None:
            outcome = "pending"
            if stage:
                outcome = "superseded"
            elif now >= min(created + LIMIT, start) or closed:
                outcome = "closed"
        g["review/" + outcome] += 1
        confirmed = stage == "confirmed" and bool(nid)
        exact = confirmed and bool(receipt) and receipt == local
        if confirmed:
            g["confirmed_any_policy"] += 1
            g[
                "current/" + ((rating_label(rating) if exact else None) or "unknown")
            ] += 1
        if exact and submit_arm == ARM and digest == receipt:
            g["confirmed_exact_pilot_text"] += 1
        if now < created + LIMIT + 84 * 3600:
            g["pending_full_followup"] += 1
            continue
        g["mature_assigned"] += 1
        if confirmed:
            g["mature_confirmed"] += 1
        if (
            exact
            and age is not None
            and 72 * 3600 <= age < 84 * 3600
            and snowflake_timestamp(nid) + age <= now
        ):
            status = landmark
        else:
            status = (
                "missing"
                if stage in ("ready", "sending", "confirmed")
                else "no_submission"
            )
        g["at_72h/" + status] += 1
        if exact and submit_arm == ARM and digest == receipt:
            g["pilot_text_at_72h/" + status] += 1
    return {
        "max_assigned": SLOTS,
        "score_band": [-0.25, 0],
        "stopped_on_crnh": closed,
        "arms": dict(groups),
    }

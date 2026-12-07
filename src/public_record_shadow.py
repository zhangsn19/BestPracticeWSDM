"""Compare verification of the same formal draft with and without cited X records."""

import json
import math
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256

from iterate import claim_opinion_score, record
from note_writer.llm_util import get_grok_search_json_response
from note_writer.reader_sources import cited_statuses
from note_writer.source_records import (
    citation_links,
    official_x_records,
    pdf_urls,
    record_prompt,
)
from note_writer.write_note import VERIFICATION_SCHEMA
from quality import PUBLIC_AGE, rating_label


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS public_record_shadow (
            id TEXT PRIMARY KEY, post TEXT NOT NULL, digest TEXT NOT NULL, policy TEXT NOT NULL,
            stage TEXT NOT NULL, model TEXT NOT NULL, enrolled REAL NOT NULL, eligible INTEGER NOT NULL,
            original INTEGER NOT NULL, score REAL, state TEXT NOT NULL, inputs TEXT, records TEXT,
            requested INTEGER, returned INTEGER, repeat_ok INTEGER, records_ok INTEGER,
            failures INTEGER DEFAULT 0, retry_at REAL DEFAULT 0,
            rated_note TEXT, rating_72h TEXT, pdf_count INTEGER
        );
        CREATE INDEX IF NOT EXISTS public_record_shadow_queue ON public_record_shadow(state,retry_at,enrolled);
        CREATE INDEX IF NOT EXISTS public_record_shadow_text ON public_record_shadow(post,digest);
    """)

    if "pdf_count" not in {
        row[1] for row in db.execute("PRAGMA table_info(public_record_shadow)")
    }:
        with db:
            db.execute("ALTER TABLE public_record_shadow ADD COLUMN pdf_count INTEGER")


def enroll(path, post, draft, policy, stage, model, inputs, original, score):
    """Keep the first completed ordinary verdict per distinct frozen input and stage."""
    digest = sha256(draft.encode()).hexdigest()
    links = citation_links(draft)
    eligible = len(cited_statuses(post, links))
    pdf_count = len(pdf_urls(draft))
    payload = json.dumps(
        [draft, links, inputs["prompt"], inputs["images"]], ensure_ascii=False
    )
    identity = json.dumps([post, policy, stage, model, payload], ensure_ascii=False)
    key = sha256(identity.encode()).hexdigest()
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute(
            """
            INSERT INTO public_record_shadow
                (id,post,digest,policy,stage,model,enrolled,eligible,original,score,state,inputs,pdf_count)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET pdf_count=excluded.pdf_count,
                inputs=coalesce(public_record_shadow.inputs,excluded.inputs)
            WHERE public_record_shadow.pdf_count IS NULL
        """,
            (
                key,
                post,
                digest,
                policy,
                stage,
                model,
                time.time(),
                eligible,
                original,
                score,
                "pending" if eligible else "no_external_x",
                payload if eligible or pdf_count else None,
                pdf_count,
            ),
        )


def due(db):
    return db.execute(
        """
        SELECT id FROM public_record_shadow WHERE state='pending' AND retry_at<=?
        ORDER BY enrolled,id LIMIT 1
    """,
        (time.time(),),
    ).fetchone()


def run_one(path, log):
    # One shadow worker runs under the competition writer's existing process lock.
    with closing(sqlite3.connect(path, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        next_case = due(db)
        if next_case is None:
            return
        key = next_case[0]
        row = db.execute(
            "SELECT * FROM public_record_shadow WHERE id=?", (key,)
        ).fetchone()
        draft, links, prompt, images = json.loads(row["inputs"])
        try:
            if row["records"] is None:
                counts = {}
                records = official_x_records(row["post"], links, counts)
                if counts["lookup_failed"]:
                    raise RuntimeError("X record lookup failed")
                with db:
                    db.execute(
                        """UPDATE public_record_shadow SET records=?,requested=?,returned=?,state=?
                                  WHERE id=?""",
                        (
                            json.dumps(records),
                            counts["requested"],
                            counts["returned"],
                            "pending" if records else "unavailable",
                            key,
                        ),
                    )
            else:
                records = json.loads(row["records"])
            if not records:
                return
            # Counterbalance the order. Each call gets fresh context and neither gets the first verdict.
            arms = ("repeat_ok", "records_ok")
            if int(key[-1], 16) % 2:
                arms = arms[::-1]
            verdicts = {}
            for arm in arms:
                verdict = row[arm]
                if verdict is None:
                    result = get_grok_search_json_response(
                        prompt
                        + (record_prompt(records) if arm == "records_ok" else ""),
                        VERIFICATION_SCHEMA,
                        images=images,
                        model_override=row["model"],
                    )
                    verdict = result["supported"]
                    if not isinstance(verdict, bool):
                        raise ValueError("Missing boolean verdict")
                    with db:
                        db.execute(
                            f"UPDATE public_record_shadow SET {arm}=? WHERE id=?",
                            (verdict, key),
                        )
                verdicts[arm] = bool(verdict)
            score = row["score"]
            if score is None and any(verdicts.values()):
                score = claim_opinion_score(row["post"], draft)
                if not math.isfinite(score):
                    raise ValueError("Missing finite X precheck")
            with db:
                db.execute(
                    "UPDATE public_record_shadow SET score=?,state='done' WHERE id=?",
                    (score, key),
                )
            record(
                log,
                event="public_record_shadow_result",
                case=key,
                post_id=row["post"],
                draft_hash=row["digest"],
                original=bool(row["original"]),
                **verdicts,
                score=score,
            )
        except Exception as exc:  # noqa: BLE001 -- preserve partial results across provider failures
            with db:
                db.execute(
                    """UPDATE public_record_shadow SET failures=failures+1, retry_at=?,
                              state=CASE WHEN failures>=2 THEN 'failed' ELSE 'pending' END WHERE id=?""",
                    (time.time() + 300, key),
                )
            record(
                log,
                event="public_record_shadow_error",
                case=key,
                error=type(exc).__name__,
            )


def observe_rating(db, post, digest, note_id, age, status):
    label = rating_label(status)
    if digest and label and PUBLIC_AGE <= age < PUBLIC_AGE + 12 * 3600:
        db.execute(
            """UPDATE public_record_shadow SET rating_72h=?,rated_note=?
                      WHERE post=? AND digest=? AND rating_72h IS NULL""",
            (label, note_id, post, digest),
        )


def summary(db, now):
    states, pairs, scored, positives = Counter(), Counter(), Counter(), Counter()
    drafts, eligible, notes = set(), set(), {}
    paired_notes = defaultdict(set)
    pdf_inputs = Counter()
    pdf_drafts = set()
    rows = db.cursor()
    rows.row_factory = sqlite3.Row
    rows.execute("""
        SELECT v.post,v.digest,v.state,v.original,v.pdf_count,v.repeat_ok,v.records_ok,v.score,
               v.rated_note,v.rating_72h,s.note_id,s.receipt_digest,s.draft_digest,s.at,s.rating
        FROM public_record_shadow v LEFT JOIN submissions s
          ON s.mode='public' AND s.post=v.post AND s.stage='confirmed'
    """)
    for row in rows:
        draft = (row["post"], row["digest"])
        drafts.add(draft)
        states[row["state"]] += 1
        if row["pdf_count"] is not None:
            pdf_inputs["screened"] += 1
            if row["pdf_count"]:
                pdf_drafts.add(draft)
                pdf_inputs["passed" if row["original"] else "rejected"] += 1
        if row["state"] == "no_external_x":
            continue
        eligible.add(draft)
        pair = None
        if row["repeat_ok"] is not None and row["records_ok"] is not None:
            pair = f"original_{row['original']}/repeat_{row['repeat_ok']}/records_{row['records_ok']}"
            pairs[pair] += 1
            if row["score"] is not None:
                scored[pair] += 1
                positives[pair] += int(row["score"] > 0)
        nid = row["note_id"]
        if nid and row["receipt_digest"] == row["draft_digest"] == row["digest"]:
            outcome = row["rating_72h"] if row["rated_note"] == nid else None
            if outcome is None:
                outcome = (
                    "pending" if now < row["at"] + PUBLIC_AGE + 12 * 3600 else "missing"
                )
            if nid not in notes or row["rated_note"] == nid:
                notes[nid] = rating_label(row["rating"]) or "unknown", outcome
            if pair:
                paired_notes[pair].add(nid)
    return {
        "frozen_inputs": sum(states.values()),
        "distinct_posts": len({post for post, _ in drafts}),
        "distinct_drafts": len(drafts),
        "drafts_citing_external_x": len(eligible),
        "pdf_capture": {
            "inputs_screened": pdf_inputs["screened"],
            "distinct_pdf_drafts": len(pdf_drafts),
            "ordinary_verifier_passed": pdf_inputs["passed"],
            "ordinary_verifier_rejected": pdf_inputs["rejected"],
        },
        "input_states": dict(states),
        "paired_verdicts": dict(pairs),
        "paired_with_x_precheck": dict(scored),
        "paired_with_positive_x_precheck": dict(positives),
        "exact_submissions": len(notes),
        "eligible_drafts_without_exact_receipt": len(eligible) - len(notes),
        "exact_receipts_by_verdict": {
            pair: {
                "notes": len(ids),
                "ratings_at_72h": dict(Counter(notes[n][1] for n in ids)),
            }
            for pair, ids in paired_notes.items()
        },
        "current_status": dict(Counter(current for current, _ in notes.values())),
        "ratings_at_72h": dict(Counter(outcome for _, outcome in notes.values())),
    }

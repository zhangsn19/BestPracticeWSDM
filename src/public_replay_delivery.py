"""Recheck a selected exact-text replay positive on the live feed and hand it to the formal writer."""

import argparse
import json
import math
import os
import sqlite3
import time
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from cnapi.get_api_eligible_posts import get_public_page
from cnapi.xurl_util import check_xurl_ready
from compete import END, remember
from data_models import MisleadingTag, ProposedMisleadingNote
from draft import Draft
from iterate import claim_opinion_score, record
from note_writer.source_records import citation_links
from note_writer.write_note import (
    URL_PATTERN,
    _get_post_with_context_description_for_prompt,
    _verify_note,
    attached_images,
)
from public_scope_revision import direct_sources
from replay_recheck import FRESH_SOURCE_REVISION as PHASE
from retry_yield import read_events
from rsi import Trial


def candidate(plan, trace, pid, arm, reviewed_tag=None):
    raw = plan.read_bytes()
    saved = json.loads(raw)
    events = list(read_events(trace))
    if (
        not events
        or events[0].get("event") != "fresh_revision_start"
        or events[0].get("plan_digest") != sha256(raw).hexdigest()
        or events[-1].get("event") != "fresh_revision_result"
        or events[0].get("model") != saved["model"]
        or events[-1].get("model") != saved["model"]
    ):
        raise ValueError("Expected a complete matched replay with its frozen plan")
    parents = [r for r in saved["rows"] if r["context"]["post"]["post_id"] == pid]
    pairs = [
        r
        for r in events
        if r.get("event") == "fresh_revision_pair" and r["post_id"] == pid
    ]
    if len(parents) != 1 or len(pairs) != 1:
        raise ValueError("Expected one original and one replay pair")
    parent, pair = parents[0], pairs[0]
    chosen = pair["arms"][arm]
    if (
        pair["original_digest"] != parent["digest"]
        or sha256(parent["original"].encode()).hexdigest() != parent["digest"]
        or chosen["outcome"] != "positive"
        or not math.isfinite(chosen["score"])
        or chosen["score"] <= 0
    ):
        raise ValueError("Expected an exact original and a verified positive rewrite")
    text = chosen["draft_text"]
    tags = chosen.get("misleading_tags") or ([reviewed_tag] if reviewed_tag else [])
    if (
        not tags
        or not citation_links(text)
        or not 0 < len(URL_PATTERN.sub("", text).strip()) <= 280
    ):
        raise ValueError("Expected a sourced Note with a category and valid length")
    return (
        saved["model"],
        parent,
        ProposedMisleadingNote(post_id=pid, note_text=text, misleading_tags=tags),
    )


def existing(db, note):
    row = db.execute(
        "SELECT stage,note_id,draft_digest FROM submissions WHERE mode='public' AND post=?",
        (note.post_id,),
    ).fetchone()
    if row:
        return {
            "stage": row[0],
            "note_id": row[1],
            "same_text": row[2] == sha256(note.note_text.encode()).hexdigest(),
        }
    return None


def enqueue(db, post, model, parent, arm, note, score):
    pid = post.post.post_id
    if note.post_id != pid or not math.isfinite(score) or score <= 0:
        raise ValueError("Post or score mismatch")
    with db:
        db.execute("BEGIN IMMEDIATE")
        prior = existing(db, note)
        if prior:
            return prior
        now = time.time()
        if not 0 <= now - post.post.created_at.timestamp() < 8 * 3600 or now >= END:
            return {"stage": "expired"}
        row = db.execute(
            """SELECT e.generation FROM learning_examples e JOIN work w ON w.post=e.post
            AND w.mode='public/'||e.model AND w.retry_at IS NULL
            WHERE e.model=? AND e.mode='public' AND e.post=? AND e.positive=0 AND e.digest=? AND e.draft=?""",
            (model, pid, parent["digest"], parent["original"]),
        ).fetchone()
        if row is None:
            return {"stage": "missing_scored_parent"}
        trial = Trial(row[0], model, PHASE + "/" + arm, "", PHASE)
        draft = Draft("positive", note, score, generated=True)
        remember(
            db,
            "public",
            post,
            trial,
            (draft, None, PHASE + "/" + arm, draft),
            work_key="public/" + model + "/" + PHASE,
            learn=True,
        )
        return existing(db, note)


def recheck(args):
    model, parent, note = candidate(
        args.plan, args.trace, args.post, args.arm, args.reviewed_tag
    )
    os.environ["NOTE_MODEL_NAME"] = model
    with closing(
        sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        prior = existing(db, note)
    if prior:
        return prior
    if check_xurl_ready():
        raise RuntimeError("X authentication unavailable")
    cursor = None
    post = None
    for _ in range(args.pages):
        page, cursor = get_public_page(100, cursor)
        post = next((p for p in page if p.post.post_id == args.post), None)
        if post or not cursor:
            break
    if (
        not post
        or not 0 <= time.time() - post.post.created_at.timestamp() < 8 * 3600
        or time.time() >= END
    ):
        return {"stage": "unavailable_or_expired"}
    links = list(dict.fromkeys(citation_links(note.note_text)))
    material = direct_sources(
        args.post, links, URL_PATTERN.sub("", note.note_text), set(args.publisher)
    )
    if not material:
        return {"stage": "incomplete_sources"}
    records, images = material
    verified = _verify_note(
        _get_post_with_context_description_for_prompt(post),
        note.note_text,
        (*attached_images(post), *images),
        open_citations=True,
        source_records=records,
    )
    if not verified:
        return {"stage": "failed_evidence_check"}
    score = claim_opinion_score(args.post, note.note_text)
    if not math.isfinite(score) or score <= 0:
        return {"stage": "failed_precheck"}
    if not args.queue:
        return {"stage": "rechecked", "score": score}
    with closing(
        sqlite3.connect(args.db.resolve().as_uri() + "?mode=rw", uri=True, timeout=15)
    ) as db:
        db.row_factory = sqlite3.Row
        return enqueue(db, post, model, parent, args.arm, note, score)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    for k in ("plan", "trace", "log"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--post", required=True)
    cli.add_argument(
        "--arm", choices=("usual", "aligned", "original", "expand"), required=True
    )
    cli.add_argument("--pages", type=int, choices=range(1, 11), default=3)
    cli.add_argument("--publisher", action="append", default=[])
    cli.add_argument(
        "--reviewed-tag",
        choices=[t.value for t in MisleadingTag],
        help="Reviewer-selected category for legacy traces without saved tags",
    )
    cli.add_argument(
        "--queue",
        action="store_true",
        help="Enqueue a reverified Note for the existing formal writer",
    )
    args = cli.parse_args()
    result = recheck(args)
    record(
        args.log,
        event="fresh_revision_delivery",
        post_id=args.post,
        arm=args.arm,
        **result,
    )

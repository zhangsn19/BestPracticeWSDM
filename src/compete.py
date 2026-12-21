"""Run one competition writer, compare prompts, reconcile X receipts, and resume after restart."""

import argparse
import json
import math
import os
import re
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from urllib.parse import urldefrag

import dotenv
from pydantic import ValidationError

import author_context
import evidence_retry
import public_corpus
import public_draft_ranker
import public_evidence_retry
import public_fresh_reach
import public_image_query
import public_media
import public_post_priority
import public_precheck_pilot
import public_priority_ties
import public_quota
import public_rank
import quota_selection
import public_reach_monitor
import public_reach_pace
import rising_posts
import public_record_shadow
import public_revision_trial
import public_scope_revision
import public_source_review
import public_slot_priority
import public_type_shadow
import qualification_gate
import receipt_audit
import writer_session
import quality
import replay_recheck
import research_plan
import research_trait
import revision_pilot
import revision_sources
import rsi
import rsi_feedback
import score_outcomes
import score_retry
import writer_lock
from check_scores import _evaluation_outcomes, get_notes_written
from cnapi.get_api_eligible_posts import get_eligible_page, get_public_page
from cnapi.submission_error import POST_FULL, SubmissionError
from cnapi.submit_note import submit_note
from cnapi.xurl_util import check_xurl_ready
from data_models import ProposedMisleadingNote, normalize_abstention_reason
from draft import Draft
from funnel import public_intake, public_yield, remember_timed_gap_draft
from iterate import evaluate, record
from note_writer.llm_util import model_api_key
from note_writer.source_records import citation_links
from note_writer.write_note import (
    NO_NOTE_NEEDED,
    attached_images,
    reader_suggestions,
    readable_draft,
    research_post_and_write_note,
)
from replay_feedback_revisions import TRAITS
from retry_yield import read_events

# Registration and scoring close at end of day AoE (UTC-12), per noteagents.org/faq.html.
START = datetime(2026, 12, 12, 12, tzinfo=UTC).timestamp()
END = datetime(2027, 2, 6, 12, tzinfo=UTC).timestamp()
RATINGS_END = END + 7 * 86400


def initialize(db):
    research_trait.initialize(db)
    replay_recheck.initialize(db)
    score_retry.initialize(db)
    author_context.initialize(db)
    quality.initialize(db)
    evidence_retry.initialize(db)
    public_evidence_retry.initialize(db)
    public_media.initialize(db)
    public_post_priority.initialize(db)
    public_quota.initialize(db)
    public_precheck_pilot.initialize(db)
    public_fresh_reach.initialize(db)
    public_reach_pace.initialize(db)
    public_type_shadow.initialize(db)
    public_record_shadow.initialize(db)
    public_scope_revision.initialize(db)
    public_source_review.initialize(db)
    public_revision_trial.initialize(db)
    revision_pilot.initialize(db)
    revision_sources.initialize(db)
    qualification_gate.initialize(db)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS work (
            mode TEXT, post TEXT, retry_at REAL, PRIMARY KEY(mode,post)
        );
        CREATE TABLE IF NOT EXISTS public_overage_observations (
            post TEXT PRIMARY KEY, seen_at REAL NOT NULL, created REAL NOT NULL, on_audit_start INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS qualification_history (
            post TEXT, generation INTEGER, phase TEXT, outcome TEXT NOT NULL,
            PRIMARY KEY(post,generation,phase)
        );
        CREATE TABLE IF NOT EXISTS public_attempts (
            window_start REAL, post TEXT, drafted INTEGER NOT NULL,
            PRIMARY KEY(window_start,post)
        );
        CREATE TABLE IF NOT EXISTS submissions (
            mode TEXT, post TEXT, generation INTEGER, arm TEXT, body TEXT,
            stage TEXT, at REAL, created REAL, note_id TEXT, rating TEXT, retry_at REAL DEFAULT 0,
            PRIMARY KEY(mode,post)
        );
    """)
    existing = {row[1] for row in db.execute("PRAGMA table_info(submissions)")}
    with db:
        for column in ("policy_id", "draft_digest", "receipt_digest", "screened_digest", "review_retry_digest",
                       "withheld_digest", "withheld_reason", "rewrite_parent"):
            if column not in existing:
                db.execute(f"ALTER TABLE submissions ADD COLUMN {column} TEXT")
        if "review_retry_count" not in existing:
            db.execute("ALTER TABLE submissions ADD COLUMN review_retry_count INTEGER NOT NULL DEFAULT 0")
        if "send_attempted" not in existing:
            db.execute("ALTER TABLE submissions ADD COLUMN send_attempted INTEGER DEFAULT 0")
            # Legacy rows do not have a durable record of every send attempt.
            db.execute("UPDATE submissions SET send_attempted=NULL")


def setting(db, key, default=None):
    row = db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def save(db, key, value):
    with db:
        db.execute("INSERT OR REPLACE INTO state VALUES(?,?)", (key, json.dumps(value)))


def restore_qualification_history(db, log):
    if not log.is_file() or setting(db, "qualification_history_restored", False):
        return
    batch_key = None
    with db, log.open() as source:
        for line in source:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            kind = row.get("event")
            if kind == "started":
                batch_key = None
            elif kind == "batch":
                batch_key = (row.get("mode"), row.get("generation"), row.get("phase"))
            elif kind == "decision" and batch_key and batch_key[0] == "test":
                if row.get("mode") != "test" or row.get("generation") != batch_key[1]:
                    continue
                if (
                    row.get("post_id")
                    and batch_key[1]
                    and batch_key[2]
                    and row.get("outcome")
                ):
                    db.execute(
                        "INSERT OR REPLACE INTO qualification_history VALUES(?,?,?,?)",
                        (row["post_id"], batch_key[1], batch_key[2], row["outcome"]),
                    )
        db.execute(
            "INSERT OR REPLACE INTO state VALUES('qualification_history_restored','true')"
        )


def recovery_results(db):
    results = []
    for (
        generation,
        attempts,
        errors,
        positives,
        confirmed,
        resolved,
        successes,
    ) in db.execute("""
        SELECT h.generation,count(*),sum(h.outcome='error'),sum(h.outcome='positive'),count(s.post),
               count(q.value),coalesce(sum(q.value),0)
        FROM qualification_history h
        LEFT JOIN submissions s ON s.post=h.post AND s.generation=h.generation
            AND s.mode='test' AND s.stage='confirmed' AND h.outcome='positive'
        LEFT JOIN official_quality q ON s.post=q.post AND q.mode=s.mode
        WHERE h.phase='recovery' GROUP BY h.generation ORDER BY h.generation DESC LIMIT 4
    """):
        results.append(
            {
                "generation": generation,
                "attempted_posts": attempts,
                "error_posts": errors,
                "positive_posts": positives,
                "confirmed_posts": confirmed,
                "resolved_posts": resolved,
                "pending": confirmed - resolved,
                "triple_high_posts": successes,
            }
        )
    return results


def http_status(exc):
    if isinstance(exc, SubmissionError):
        return exc.status
    # oauth1 returns a sanitized status; xurl includes JSON error details on stdout.
    raw = str(exc) if not hasattr(exc, "stdout") else str(exc.stdout) + str(exc.stderr)
    match = re.search(
        r'(?:HTTP\s+|"status"\s*:\s*|status code\s*:?\s*)([45]\d\d)', raw, re.IGNORECASE
    )
    return int(match[1]) if match else None


def receipt_time(note):
    # X note IDs are Snowflakes. Use the request timestamp for local submissions.
    return quality.snowflake_timestamp(note["id"])


def sync(db, log, mode):
    notes = get_notes_written(test_mode=mode == "test")
    buckets = Counter()
    conflicting_ids = 0
    unmatched_unconfirmed = 0
    with db:
        if mode == "public":
            quality.record_public_status_changes(db, notes, time.time())
        if mode == "test" and log.is_file() and not setting(db, "test_trial_digests_checked", False):
            recovered = quality.restore_trial_digests(db, read_events(log))
            db.execute("INSERT OR REPLACE INTO state VALUES('test_trial_digests_checked','true')")
            if recovered:
                record(log, event="test_trial_digests_restored", recovered=recovered)
        for note in notes:
            info = note.get("info") or {}
            post = info.get("post_id") or note.get("post_id")
            if not post:
                continue
            note_id = str(note["id"])
            prior = db.execute(
                "SELECT note_id,draft_digest,stage FROM submissions WHERE mode=? AND post=?",
                (mode, str(post)),
            ).fetchone()
            if prior and prior[0] and prior[0] != note_id:
                # One locally tracked submission per post. Keep its grade bound to that Note ID.
                conflicting_ids += 1
                continue
            receipt_text = info.get("text")
            digest = sha256(receipt_text.encode()).hexdigest() if receipt_text else None
            if (
                prior
                and not prior["note_id"]
                and prior["stage"] == "sending"
                and prior["draft_digest"]
                and prior["draft_digest"] != digest
                and (
                    digest
                    or db.execute(
                        "SELECT 1 FROM quality_assignments WHERE mode=? AND post=? LIMIT 1",
                        (mode, str(post)),
                    ).fetchone()
                )
            ):
                # Keep an ambiguous POST pending until its own draft can be identified.
                unmatched_unconfirmed += 1
                continue
            rating = quality.receipt_status(note)
            age = time.time() - receipt_time(note)
            quality.observe_receipt(db, note, mode, str(post), age, digest=digest)
            if mode == "public":
                public_record_shadow.observe_rating(db, str(post), digest, note_id, age, rating)
                public_evidence_retry.observe_rating(db, str(post), digest, age, rating)
                public_revision_trial.observe_rating(db, str(post), digest, age, rating)
                public_scope_revision.observe_rating(db, str(post), note_id, digest, age, rating)
            db.execute(
                """INSERT INTO submissions(mode,post,stage,at,note_id,rating,receipt_digest)
                          VALUES(?,?,'confirmed',?,?,?,?) ON CONFLICT(mode,post) DO UPDATE SET
                          stage='confirmed',at=excluded.at,note_id=excluded.note_id,rating=excluded.rating,body=NULL,
                          receipt_digest=coalesce(excluded.receipt_digest,submissions.receipt_digest)""",
                (mode, str(post), receipt_time(note), note_id, rating, digest),
            )
            if mode == "test":
                qualification_gate.observe(db, note, str(post))
    if mode == "public":
        receipt_audit.run(db, log, notes=notes, hosts=setting(db, "public_review_publisher_hosts", []))
    recent = sorted(notes, key=lambda n: int(n["id"]), reverse=True)[:50]
    for note in recent:
        for item in _evaluation_outcomes(note):
            buckets[item.get("evaluator_type"), item.get("evaluator_score_bucket")] += 1
    confirmed, with_text = db.execute(
        "SELECT count(*),count(receipt_digest) FROM submissions WHERE mode=? AND stage='confirmed'", (mode,)
    ).fetchone()
    metrics = {
        "submitted": len(notes),
        "evaluated": sum(bool(_evaluation_outcomes(n)) for n in notes),
        "receipt_text_attribution": {
            "confirmed": confirmed,
            "with_receipt_text": with_text,
            "conflicting_note_ids_in_response": conflicting_ids,
            "unlinked_unconfirmed_receipts": unmatched_unconfirmed,
        },
        "last50": {f"{k}/{v}": count for (k, v), count in buckets.items()},
    }
    if mode == "test":
        metrics["qualification_score_band"] = qualification_gate.results(db)
        metrics["revision_source_scope"] = {
            m: revision_sources.results(db, m) for (m,) in db.execute("SELECT model FROM revision_source_runs")
        }
        metrics["positive_replay_rechecks"] = replay_recheck.results(db)
        metrics["qualification_query_routes"] = research_plan.query_results(db, log)
        metrics["test_submission_age"] = quality.test_submission_age(db)
        models = db.execute("SELECT DISTINCT model FROM author_context_trials").fetchall()
        metrics["author_context_trial"] = {m: author_context.results(db, m) for (m,) in models}
        metrics["score_stratified_research"] = {
            m: score_retry.results(db, m) for (m,) in db.execute("SELECT model FROM score_retry_setup")
        }
        metrics["research_trait_trial"] = {
            m: research_trait.results(db, m) for (m,) in db.execute("SELECT model FROM research_trait_setup")
        }
        metrics["qualification_research_plans"] = {
            m: {
                name: research_trait.results(db, m, name)
                for (name,) in db.execute(
                    "SELECT name FROM qualification_plan_setup WHERE model=?", (m,)
                )
            }
            for (m,) in db.execute(
                "SELECT DISTINCT model FROM qualification_plan_setup"
            )
        }
        metrics["historical_post_recovery"] = recovery_results(db)
        metrics["failed_evidence_research"] = evidence_retry.results(db)
        metrics["revision_pilot"] = revision_pilot.results(db)
        metrics["admission_window"] = quality.admission_window(notes)
        metrics["recent_triple_high"] = quality.rate(
            [quality.triple_high(n) for n in recent]
        )
    if mode == "public":
        slot_plan = log.parent / "public-slot-fit.json"
        if slot_plan.is_file():
            try:
                metrics["public_slot_shadow"] = public_slot_priority.prospective(
                    db, json.loads(slot_plan.read_text()), START, END, time.time()
                )
            except (OSError, KeyError, TypeError, ValueError) as exc:
                metrics["public_slot_shadow"] = {"unavailable": type(exc).__name__}
        if log.is_file():
            metrics["public_reader_allocation"] = public_post_priority.allocation_checks(read_events(log), START)
        from public_early_replies import tracked_team
        if (early_replies := tracked_team(db, log.parent, time.time())) is not None:
            metrics["public_early_reply_followup"] = early_replies
        metrics["public_reach_forecasts"] = public_reach_pace.forecasts(db, START, END, time.time())
        metrics["public_fresh_reach"] = public_fresh_reach.metrics(db, START, END, time.time())
        metrics["public_type_shadow"] = public_type_shadow.metrics(db, START, END, time.time())
        metrics["public_post_priority"] = public_post_priority.metrics(db, START, END, time.time())
        metrics["public_quota_feedback"] = public_quota.feedback(
            db, START, END, time.time(),
            first_day_raters=rsi_feedback.latest_reader_feedback(log.parent).get("published_raters_by_24h", {}),
        )
        metrics["public_near_zero_pilot"] = public_precheck_pilot.metrics(db, time.time(), START)
        metrics["public_source_reviews"] = public_source_review.metrics(db, START, END, time.time())
        metrics["public_revision_trial"] = public_revision_trial.results(db, START, END, time.time())
        metrics["public_revision_rechecks"] = replay_recheck.public_revision_results(db)
        metrics["public_replay_delivery"] = replay_recheck.delivered_replay_ratings(db, START, END, time.time())
        metrics["public_image_query_rechecks"] = replay_recheck.public_revision_results(db, public_image_query.RECHECK)
        metrics["public_scope_revisions"] = public_scope_revision.results(db)
        metrics["public_citation_rechecks"] = replay_recheck.public_revision_results(db, public_image_query.CITATION_RECHECK)
        metrics["public_record_shadow"] = public_record_shadow.summary(db, time.time())
        metrics["observed_status_history"] = quality.public_status_history(db)
        metrics["public_media_yield"] = public_media.summarize(db, log, START, END, time.time())
        if media_replays := rsi_feedback.public_media_replays(log.parent):
            metrics["public_media_replays"] = media_replays
        if query_replays := rsi_feedback.reader_query_replays(log.parent):
            metrics["reader_query_replays"] = query_replays
        metrics["public_evidence_retry"] = public_evidence_retry.results(db, START, END, time.time())
        metrics["public_evidence_retry_coverage"] = public_evidence_retry.coverage(db, START, END, time.time())
        metrics["scoring_progress"] = quality.scoring_progress(db, START, END)
        metrics["weekly_prize_activity"] = quality.weekly_prize_activity(db, START, END, time.time())
        metrics["crh_by_initial_impressions"] = {
            "before_scoring": quality.crh_by_initial_impressions(db, 0, START, time.time()),
            "scoring_window": quality.crh_by_initial_impressions(db, START, END, time.time()),
        }
        metrics["crh_by_post_age_at_writing"] = {
            "before_scoring": quality.crh_by_post_age_at_writing(db, 0, START, time.time()),
            "scoring_window": quality.crh_by_post_age_at_writing(db, START, END, time.time()),
        }
        metrics["public_yield"] = {
            "before_scoring": public_yield(db, 0, START),
            "scoring_window": public_yield(db, START, END),
        }
        metrics["public_intake_by_first_observation"] = {
            "before_scoring": public_intake(db, 0, START, time.time()),
            "scoring_window": public_intake(db, START, END, time.time()),
        }
        metrics["week_followup"] = {
            "before_scoring": quality.week_followup(db, 0, START, time.time()),
            "scoring_window": quality.week_followup(db, START, END, time.time()),
        }
        metrics["reader_feedback"] = {
            "before_scoring": quality.rating_reasons(
                [n for n in notes if receipt_time(n) < START]
            ),
            "scoring_window": quality.rating_reasons(
                [n for n in notes if START <= receipt_time(n) < END]
            ),
        }
        metrics["crh_at_72h"] = quality.rate(
            [
                row[0]
                for row in db.execute(
                    """SELECT q.value FROM submissions s LEFT JOIN official_quality q
               ON s.post=q.post AND s.mode=q.mode WHERE s.mode='public' AND s.stage='confirmed'
               AND s.at>=? AND s.at<? AND s.at<=?""",
                    (START, END, time.time() - quality.PUBLIC_AGE),
                )
            ]
        )
        metrics["scoring_window_ratings"] = dict(
            Counter(
                quality.receipt_status(n)
                for n in notes
                if START <= receipt_time(n) < END
            )
        )
        # The public arm always serves the incumbent. Group by its actual content across
        # experiments to give reflection comparable ages, even while challengers change.
        cohorts = Counter()
        query = """SELECT e.model,s.policy_id,s.rating,s.at
                   FROM submissions s JOIN experiments e ON e.generation=s.generation
                   WHERE s.mode='public' AND s.stage='confirmed' AND s.at>=? AND s.at<?"""
        for row in db.execute(query, (START, END)):
            policy_id = row["policy_id"] or "unknown"
            age = time.time() - row["at"]
            cohort = (
                "under_24h"
                if age < 86400
                else ("1_to_7d" if age < 604800 else "over_7d")
            )
            cohorts[row["model"], policy_id, cohort, row["rating"] or "unknown"] += 1
        metrics["ratings_by_policy_and_age"] = [
            {
                "model": model,
                "policy": policy_id,
                "age": age,
                "rating": rating,
                "count": n,
            }
            for (model, policy_id, age, rating), n in sorted(cohorts.items())
        ]
    save(db, "feedback_" + mode, metrics)
    record(log, event="official_receipts", mode=mode, **metrics)
    return metrics


def reconcile_last_test_receipts(db, log):
    if time.time() < setting(db, "next_test_closeout", 0):
        return
    # An upgraded, already-qualified writer can still recover exact test grades.
    if setting(db, "test_closeout_complete", False) and (
        setting(db, "test_trial_receipts_checked", False) or not db.execute(
            """SELECT 1 FROM quality_assignments a JOIN submissions s USING(generation,mode,post)
               WHERE a.mode='test' AND s.stage='confirmed' AND s.note_id IS NOT NULL
               AND s.arm IN (a.arm,a.arm||'_revision') LIMIT 1"""
        ).fetchone()
    ):
        return
    if not db.execute("SELECT 1 FROM submissions WHERE mode='test' AND stage IN ('sending','confirmed') LIMIT 1").fetchone():
        save(db, "test_closeout_complete", True)
        return
    try:
        metrics = sync(db, log, "test")
    except Exception as exc:  # noqa: BLE001 -- reconcile test receipts independently of public service
        save(db, "next_test_closeout", time.time() + 3600)
        record(log, event="test_closeout_deferred", error=type(exc).__name__, http_status=http_status(exc))
        return
    unsettled = db.execute(
        """SELECT count(*) FROM submissions s LEFT JOIN official_quality q ON q.mode=s.mode AND q.post=s.post
           WHERE s.mode='test' AND (s.stage='sending' OR (s.stage='confirmed' AND q.value IS NULL))"""
    ).fetchone()[0]
    confirmed = metrics["receipt_text_attribution"]["confirmed"]
    complete = (
        not unsettled and not metrics["admission_window"]["pending_or_unknown"]
        and metrics["submitted"] >= confirmed > 0
    )
    save(db, "test_closeout_complete", complete)
    if complete:
        save(db, "test_trial_receipts_checked", True)
    if not complete:
        save(db, "next_test_closeout", time.time() + 900)
    record(log, event="test_closeout", complete=complete, unresolved=unsettled,
           confirmed=confirmed, official_window=metrics["admission_window"])


def assess(
    post,
    log,
    hint="",
    rejected=None,
    mode="test",
    *,
    image_inputs=None,
    failed_evidence=None,
    research_model=None,
    verification_model=None,
    revision_hint="",
    require_changed_text=False,
    previously_scored_hashes=(),
    prior_urls=(),
    trace_stage=None,
    revision_source_scope=None,
    record_shadow_db=None,
    score_audit_db=None,
    reader_posts=(),
):
    strategy = rsi.ResearchStrategy.decode(hint)
    if image_inputs is None:
        image_inputs = attached_images(post) if strategy.use_attached_media else ()
    page_actions = []
    citation_trace = []
    research_urls = []
    evidence = {} if trace_stage in ("ranked_once", "alternate_evidence") else None
    query_counts = {}
    excerpt_counts = {}
    record_counts = {}
    verification_input = ({} if mode == "public" and record_shadow_db is not None
                          and not strategy.use_official_x_records else None)
    result = research_post_and_write_note(
        post,
        research_hint=strategy.instruction
        if failed_evidence is None
        else (
            strategy.instruction
            + "\n"
            + json.dumps({"previous_draft": failed_evidence}, ensure_ascii=False)
        ),
        use_request_suggestions=strategy.use_request_suggestions,
        **({"reader_posts": reader_posts} if reader_posts else {}),
        use_attached_media=strategy.use_attached_media,
        separate_research=strategy.separate_research,
        search_recipe=strategy.search_recipe,
        reader_query=strategy.reader_query,
        image_query=strategy.image_query,
        rejected=rejected,
        claim_first=True,
        image_inputs=image_inputs,
        verification_actions=page_actions,
        prior_urls=prior_urls or tuple(citation_links(failed_evidence or "")),
        citation_trace=citation_trace,
        verification_input=verification_input,
        research_urls=research_urls,
        **({"evidence_scores": evidence} if evidence is not None else {}),
        query_counts=query_counts,
        open_citations=strategy.open_citations,
        use_cited_excerpts=strategy.use_cited_excerpts,
        excerpt_counts=excerpt_counts,
        use_official_x_records=strategy.use_official_x_records or bool(reader_posts),
        record_counts=record_counts,
        research_model=research_model,
        **({"verification_model": verification_model} if verification_model else {}),
        revision_hint=revision_hint,
        revision_source_scope=revision_source_scope,
    )
    if evidence == {} and not result.error:
        evidence.update(public_rank.evidence_scores({}, ()))
    text = result.note.note_text if result.note else result.draft
    shadow = (
        public_draft_ranker.shadow_prediction(Path(log).with_name("public-draft-ranker.json"), text)
        if result.note else None
    )
    score = None
    if result.note is None:
        outcome = "error" if result.error else result.refusal or "error"
    elif previously_scored_hashes and sha256(text.encode()).hexdigest() in previously_scored_hashes:
        outcome = "PREVIOUSLY SCORED DRAFT"
    elif (
        require_changed_text
        and rejected is not None
        and result.note.note_text.strip() == rejected.note_text.strip()
    ):
        outcome = "UNCHANGED REJECTED DRAFT"
    else:
        score = evaluate(log, result.note)
        if score is None or not math.isfinite(score):
            score, outcome = None, "error"
        else:
            outcome = "positive" if score > 0 else "nonpositive"
    if score_audit_db is not None and mode == "public" and outcome in ("positive", "nonpositive"):
        try:
            public_precheck_pilot.capture(score_audit_db, post.post.post_id, text, score, time.time())
        except (OSError, sqlite3.Error) as exc:
            record(log, event="public_precheck_capture_error", error=type(exc).__name__)
    verification = {}
    all_citations_opened = False
    if result.note or outcome == "DRAFT FAILED EVIDENCE CHECK":
        cited = {urldefrag(u).url for u in citation_links(text or "")}
        opened = {urldefrag(u).url for u in page_actions}
        all_citations_opened = bool(result.note and cited and cited <= opened)
        verification = {
            "cited_urls": len(cited),
            "reported_page_action_urls": len(opened),
            "cited_urls_with_reported_page_action": len(cited & opened),
        }
    if (mode == "public" and result.note and log and outcome in ("positive", "nonpositive", "error")
            and os.getenv("NOTE_SAVE_DRAFTS") == "1"):
        try:
            record(Path(log).with_name("draft-previews.jsonl"), event="draft_preview", outcome=outcome,
                   post_id=post.post.post_id, draft_hash=sha256(text.encode()).hexdigest(),
                   note_text=text, score=score, all_citations_opened=all_citations_opened,
                   misleading_tags=[tag.value for tag in result.note.misleading_tags])
        except OSError:
            record(log, event="draft_preview_error", post_id=post.post.post_id)
    stage = trace_stage or ("rewrite" if rejected is not None else "initial")
    reason = (normalize_abstention_reason(getattr(result, "abstention_reason", None))
              if outcome == NO_NOTE_NEEDED else None)
    if verification_input and (result.note or result.refusal == "DRAFT FAILED EVIDENCE CHECK"):
        try:
            public_record_shadow.enroll(
                record_shadow_db, post.post.post_id, text, hint, stage,
                os.getenv("NOTE_MODEL_NAME", "grok-4.3"), verification_input, result.note is not None, score,
            )
        except Exception as exc:  # noqa: BLE001 -- preserve the ordinary research decision
            record(log, event="public_record_shadow_enrollment_error", post_id=post.post.post_id,
                   error=type(exc).__name__)
    record(
        log,
        event="draft_attempt",
        **({"evidence": evidence} if evidence else {}),
        mode=mode,
        post_id=post.post.post_id,
        stage=stage,
        attached_images=len(image_inputs),
        **({"unavailable_reference_roles": [r.relation for r in post.unavailable_references]}
           if post.unavailable_references else {}),
        research_model=research_model or os.getenv("NOTE_MODEL_NAME", "grok-4.3"),
        **({"verification_model": verification_model} if verification_model else {}),
        **({"error_stage": result.error} if result.error else {}),
        **({"failure_site": result.failure_site} if result.error and getattr(result, "failure_site", None) else {}),
        **({"revision_hint": revision_hint} if revision_hint else {}),
        **({"revision_source_scope": revision_source_scope} if revision_source_scope else {}),
        policy_id=sha256((revision_source_scope or revision_hint or hint).encode()).hexdigest()[:12],
        outcome=outcome,
        **({"abstention_reason": reason} if reason else {}),
        draft_hash=sha256(text.encode()).hexdigest() if text else None,
        verified=result.note is not None,
        **({"draft_ranker_shadow": shadow} if shadow else {}),
        **({"preliminary_source_urls": len(set(research_urls))}
           if rejected is None and (strategy.search_recipe or query_counts or strategy.reader_query and reader_suggestions(post)) else {}),
        **({"preliminary_queries": query_counts} if query_counts else {}),
        **({"citation_identity": citation_trace} if citation_trace else {}),
        **({"cited_x_excerpt_coverage": excerpt_counts} if excerpt_counts else {}),
        **({"official_x_record_coverage": record_counts} if record_counts else {}),
        score=score,
        **verification,
    )
    return Draft(
        outcome,
        result.note,
        score,
        bool(text),
        text if outcome == "DRAFT FAILED EVIDENCE CHECK" else None,
        tuple(research_urls),
        all_citations_opened,
        abstention_reason=reason,
        evidence=evidence or None,
    )


def research_failed_evidence(post, log, draft):
    result = assess(
        post, log, evidence_retry.INSTRUCTION, mode="test", failed_evidence=draft
    )
    return result, None, evidence_retry.PHASE, result


def fresh_qualification_research(post, log, policy, arm, prior_hashes=()):
    result = assess(post, log, policy, mode="test", previously_scored_hashes=prior_hashes)
    return result, None, arm, result


def research_score_stratum(post, log, band, prior_hashes):
    return fresh_qualification_research(post, log, score_retry.INSTRUCTION, f"{score_retry.PHASE}/{band}", prior_hashes)


def research_assigned_trait(post, log, trial, arm, hashes, plan="", links=()):
    policy = research_plan.policy_for(trial, arm, links)
    tag = "/".join(part for part in (research_trait.PHASE, plan, arm) if part)
    return fresh_qualification_research(post, log, policy, tag, hashes)


def pilot_revision(post, log, trait, arm, previous, hashes=()):
    rejected = ProposedMisleadingNote(
        post_id=post.post.post_id, note_text=previous, misleading_tags=[]
    )
    result = assess(
        post,
        log,
        rejected=rejected,
        mode="test",
        revision_hint=TRAITS[trait] if arm == "guided" else "",
        require_changed_text=True,
        previously_scored_hashes=hashes,
        revision_source_scope=arm if trait == revision_sources.PHASE else None,
    )
    return result, None, f"{revision_pilot.PHASE}/{trait}/{arm}", result


def process_local(post, log, trial, paired, mode, corpus):
    evaluated = {}

    def one(policy):
        note = public_corpus.match(post, corpus, policy)
        if note is None:
            return Draft("no exact supported claim")
        if note.note_text not in evaluated:
            evaluated[note.note_text] = evaluate(log, note)
        score = evaluated[note.note_text]
        if score is None or not math.isfinite(score):
            return Draft("error", note, generated=True)
        return Draft("positive" if score > 0 else "nonpositive", note, score)

    initial = one(trial.incumbent)
    alternate = one(trial.challenger) if paired else None
    if initial.outcome == "positive":
        return initial, alternate, "incumbent", initial
    if mode == "test" and alternate and alternate.outcome == "positive":
        return initial, alternate, "challenger", alternate
    return initial, alternate, None, initial


def process(post, log, trial, paired, mode, *, assess_draft=None):
    assess_draft = assess_draft or assess
    incumbent = assess_draft(post, log, trial.incumbent, mode=mode)
    challenger = assess_draft(post, log, trial.challenger, mode=mode) if paired else None
    options = [("incumbent", incumbent)]
    if mode == "test" and challenger:
        options.append(("challenger", challenger))
    for arm, draft in options:
        if draft.outcome == "positive":
            return incumbent, challenger, arm, draft
    # Preserve the previous writer's one evidence-checked revision.
    scored_revision = None
    for arm, draft in options:
        if draft.outcome == "nonpositive":
            hint = trial.challenger if arm == "challenger" else trial.incumbent
            revision = assess_draft(post, log, hint, rejected=draft.note, mode=mode)
            if revision.outcome == "positive" or revision.outcome == "error":
                return incumbent, challenger, arm + "_revision", revision
            if mode == "public" and revision.outcome == "nonpositive":
                scored_revision = revision
            break
    return (
        incumbent,
        challenger,
        None,
        Draft("error" if any(d.outcome == "error" for _, d in options) else "skipped",
              scored_revision=scored_revision),
    )


def assigned_process(post, log, trial, mode, arm, corpus, *, assess_draft=None):
    instruction = trial.incumbent if arm == "incumbent" else trial.challenger
    selected = replace(trial, incumbent=instruction)
    if corpus is None:
        initial, _, chosen, draft = process(post, log, selected, False, mode, assess_draft=assess_draft)
    else:
        initial, _, chosen, draft = process_local(
            post, log, selected, False, mode, corpus
        )
    return initial, None, chosen.replace("incumbent", arm) if chosen else None, draft


def remember(
    db, mode, post, trial, result, work_key=None, assignment=None, learn=False,
    *, shadow_pending=False, quality_image_retry=False, scope_parent_digest=None, source_review_audit=None, precheck_pilot=False,
):
    initial, alternate, arm, decision = result
    post_id = post.post.post_id
    public_window = None
    with db:
        if mode == "test":
            if trial.phase == revision_sources.PHASE:
                revision_sources.finish(db, trial.model, post_id, decision)
            elif trial.phase == replay_recheck.PHASE:
                db.execute("UPDATE replay_rechecks SET outcome=?,drafted=max(drafted,?) WHERE model=? AND post=?",
                           (decision.outcome, int(decision.generated), trial.model, post_id))
            elif trial.phase == research_trait.PHASE:
                research_plan.finish(db, trial.model, post_id, decision)
                if arm and arm.endswith(("_designed", "_control")):
                    db.execute("UPDATE qualification_plan_inputs SET reader_leads_available=? WHERE model=? AND post=?",
                               (int(bool(reader_suggestions(post))), trial.model, post_id))
                db.execute(
                    "UPDATE research_trait_cases SET outcome=?,drafted=max(drafted,?) WHERE model=? AND post=?",
                    (decision.outcome, int(decision.generated), trial.model, post_id),
                )
            elif trial.phase == score_retry.PHASE:
                db.execute("UPDATE score_retry_cases SET outcome=?,drafted=max(drafted,?) WHERE model=? AND post=?",
                           (decision.outcome, int(decision.generated), trial.model, post_id))
            elif trial.phase == author_context.PHASE:
                author_context.finish(db, trial.model, post_id, initial, alternate, decision)
            elif trial.phase == evidence_retry.PHASE:
                evidence_retry.finish(db, post_id, decision)
            elif trial.phase == revision_pilot.PHASE:
                revision_pilot.finish(
                    db, trial.model, trial.incumbent, post_id, decision
                )
            elif learn and initial.failed_evidence and decision.outcome != "positive":
                evidence_retry.queue(db, post_id, initial.failed_evidence)
            db.execute(
                "INSERT OR REPLACE INTO qualification_history VALUES(?,?,?,?)",
                (post_id, trial.generation, trial.phase, decision.outcome),
            )
        elif mode == "public" and (now := time.time()) < END:
            public_window = START if now >= START else 0
            if work_key == "public/" + trial.model and decision.outcome in ("skipped", "positive"):
                gap_at = now if decision.outcome == "skipped" and initial.outcome in public_evidence_retry.OUTCOMES else None
                public_post_priority.remember_first_outcome(db, trial.model, post_id, initial.outcome, gap_at)
            if (precheck_pilot and not assignment and work_key == "public/" + trial.model
                    and decision.outcome == "skipped"):
                public_precheck_pilot.enroll(db, trial.model, post.post, initial, decision.scored_revision,
                                            trial.generation, now, START)
            drafted = any(
                d and (d.generated or d.note is not None)
                for d in (initial, alternate, decision)
            )
            db.execute(
                """INSERT INTO public_attempts(window_start,post,drafted) VALUES(?,?,?)
                   ON CONFLICT(window_start,post) DO UPDATE SET drafted=max(drafted,excluded.drafted)""",
                (public_window, post_id, int(drafted)),
            )
            if drafted:
                remember_timed_gap_draft(db, post_id, now, "extra" if trial.phase == public_fresh_reach.PHASE else "usual")
            if (trial.phase in {"screen", "confirm"} and not assignment and not shadow_pending
                    and alternate is None and decision.outcome == "skipped" and initial.outcome in public_evidence_retry.OUTCOMES):
                db.execute(
                    "INSERT OR IGNORE INTO public_unpaired_gaps(generation,post,initial) VALUES(?,?,?)",
                    (trial.generation, post_id, initial.outcome),
                )
        if mode == "public" and trial.phase == public_source_review.PHASE:
            public_source_review.finish(db, post_id, decision, source_review_audit)
        if mode == "public" and trial.phase == public_scope_revision.PHASE:
            db.execute("""INSERT INTO public_scope_revisions(model,post,generation,parent_digest,outcome,drafted,score)
                VALUES(?,?,?,?,?,?,?) ON CONFLICT(model,post) DO UPDATE SET outcome=excluded.outcome,
                drafted=max(drafted,excluded.drafted),score=excluded.score""",
                (trial.model, post_id, trial.generation, scope_parent_digest, decision.outcome,
                 int(decision.generated), decision.score))
        if mode == "public" and trial.phase == public_fresh_reach.PHASE:
            public_fresh_reach.finish(db, post_id, decision)
        if mode == "public" and trial.phase == "post_priority_extra":
            public_post_priority.finish(db, post_id, decision)
        if mode == "public" and trial.phase == public_revision_trial.PHASE:
            public_revision_trial.finish(db, post_id, decision)
        if learn:
            rsi_feedback.remember_examples(db, mode, post, trial, result)
        if assignment:
            db.execute(
                """INSERT INTO quality_assignments(generation,mode,post,arm,outcome,at,generated) VALUES(?,?,?,?,?,?,?)
                        ON CONFLICT(generation,mode,post) DO UPDATE SET outcome=excluded.outcome,generated=max(generated,excluded.generated)""",
                (
                    trial.generation,
                    mode,
                    post_id,
                    assignment,
                    decision.outcome,
                    time.time(),
                    int(
                        initial.generated
                        or decision.generated
                        or initial.note is not None
                    ),
                ),
            )
            if (quality_image_retry and public_window is not None and trial.phase == "quality"
                    and decision.outcome == "skipped"):
                public_evidence_retry.enroll_quality_image(db, post, trial, assignment, initial.outcome, now)
        if shadow_pending:
            rsi.observe(db, trial, post_id, initial.outcome, "shadow_pending")
        elif alternate and trial.phase != author_context.PHASE:
            rsi.observe(db, trial, post_id, initial.outcome, alternate.outcome)
        db.execute(
            "INSERT OR REPLACE INTO work VALUES(?,?,?)",
            (
                work_key or mode + "/" + trial.model,
                post_id,
                time.time() + 900 if decision.outcome == "error" else None,
            ),
        )
        reviewed_quota = (
            mode == "public" and trial.phase == arm == public_quota.ARM
            and decision.outcome == "nonpositive" and decision.quota_review is not None
            and decision.note is not None and decision.note.post_id == post_id
            and quota_selection.eligible(decision, decision.quota_review.route,
                                         wide=setting(db, "public_research_on_quota", False))
        )
        if decision.outcome == "positive" or reviewed_quota:
            policy = (
                trial.challenger if arm.startswith("challenger") else trial.incumbent
            )
            if trial.phase == research_trait.PHASE:
                links = research_plan.links_for(db, trial.model, post_id)
                policy = research_plan.policy_for(trial, arm.rsplit("/",1)[-1], links)
            elif trial.phase == revision_pilot.PHASE:
                policy = TRAITS[trial.incumbent] if arm.endswith("/guided") else ""
            elif trial.phase == revision_sources.PHASE:
                policy = arm.rsplit("/", 1)[-1]
            elif trial.phase == author_context.PHASE:
                policy = arm
            policy_id = sha256(policy.encode()).hexdigest()[:12]
            db.execute(
                """INSERT OR IGNORE INTO submissions
                          (mode,post,generation,arm,body,stage,at,created,policy_id,draft_digest) VALUES(?,?,?,?,?,'ready',?,?,?,?)""",
                (
                    mode,
                    post_id,
                    trial.generation,
                    arm,
                    decision.note.model_dump_json(),
                    time.time(),
                    post.post.created_at.timestamp(),
                    policy_id,
                    sha256(decision.note.note_text.encode()).hexdigest(),
                ),
            )
    return public_window


def finish_public_shadow(db, trial, post, result, shadow, public_window, learn):
    pid = post.post.post_id
    with db:
        db.execute(
            """UPDATE pairs SET challenger=? WHERE generation=? AND phase=? AND model=?
               AND post=? AND challenger='shadow_pending'""",
            (shadow.outcome, trial.generation, trial.phase, trial.model, pid),
        )
        if public_window is not None and (shadow.generated or shadow.note):
            remember_timed_gap_draft(db, pid, time.time())
            db.execute(
                "UPDATE public_attempts SET drafted=1 WHERE window_start=? AND post=?",
                (public_window, pid),
            )
        if learn:
            initial, _, arm, decision = result
            rsi_feedback.remember_examples(
                db, "public", post, trial, (initial, shadow, arm, decision)
            )


def flush(db, log, mode, *, selected_post=None):
    budget = send_next_ready(db, log, mode, selected_post=selected_post)
    while budget and selected_post is None:
        budget = send_next_ready(db, log, mode, budget)


def next_ready_draft(db, mode, now, *, screening=False, release=0, selected_post=None):
    return db.execute(
        """SELECT * FROM submissions WHERE mode=:mode AND stage='ready' AND retry_at<=:now
           AND (:selected_post IS NULL OR post=:selected_post)
           AND (NOT :screening OR (
               (screened_digest IS NULL OR screened_digest IS NOT draft_digest)
               AND created + CASE WHEN arm=:quota_arm THEN :horizon ELSE :regular_horizon END > :release))
           ORDER BY CASE WHEN arm=:pilot THEN 1 ELSE 0 END, (mode='public' AND retry_at>0),
                    (mode='public' AND screened_digest IS NOT NULL AND screened_digest=draft_digest) DESC,
                    created DESC, post LIMIT 1""",
        {"mode": mode, "now": now, "screening": screening, "release": release, "selected_post": selected_post,
         "quota_arm": public_quota.ARM, "horizon": public_quota.post_age_limit(db),
         "regular_horizon": public_quota.post_age_limit(db, 8 * 3600), "pilot": public_precheck_pilot.ARM},
    ).fetchone()


def _public_counts(db):
    return tuple(db.execute("""SELECT count(*) FILTER (WHERE stage='confirmed'),
        count(*) FILTER (WHERE stage='sending') FROM submissions WHERE mode='public'""").fetchone())


def _account_posts():
    posts = set()
    for note in get_notes_written(test_mode=False):
        post = (note.get("info") or {}).get("post_id") or note.get("post_id")
        if not post:
            raise ValueError("Account history missing post ID")
        posts.add(str(post))
    return posts


def send_next_ready(db, log, mode, budget=None, *, selected_post=None):
    """Return the remaining send budget when the public queue can continue."""
    now = time.time()
    multi_agent = mode == "public" and setting(db, "public_multi_agent", False)
    if multi_agent:
        confirmed, pending = _public_counts(db)
        session_left = setting(db, "public_session_limit", 0) - confirmed
        if pending or session_left <= 0 or not setting(db, "quota_driven_public", False) or now < START:
            return
        budget = min(session_left, budget) if budget is not None else session_left
    if mode == "public":
        quota_horizon = public_quota.post_age_limit(db)
        regular_horizon = public_quota.post_age_limit(db, 8 * 3600)
        with db:
            db.execute("""UPDATE submissions SET stage='expired',body=NULL WHERE mode='public'
                          AND stage='ready' AND (created IS NULL OR created>? OR
                              created<=? - CASE WHEN arm=? THEN ? ELSE ? END)""",
                       (now, now, public_quota.ARM, quota_horizon, regular_horizon))
        if now >= START or public_precheck_pilot.stopped(db):
            with db:
                db.execute("UPDATE submissions SET stage='expired',body=NULL WHERE mode='public' AND arm=? AND stage='ready'",
                           (public_precheck_pilot.ARM,))
    if now >= END or now < setting(db, "submit_after_" + mode, 0):
        return
    if mode == "public":
        # Count uncertain POST attempts too, until reconciled against the account.
        used = db.execute(
            """SELECT count(*) FROM submissions WHERE mode='public'
            AND stage IN ('sending','confirmed') AND at>?""",
            (now - 86400,),
        ).fetchone()[0]
        if used >= 65:
            return
    row = next_ready_draft(db, mode, now, selected_post=selected_post)
    if not row:
        return
    quota_driven = mode == "public" and setting(db, "quota_driven_public", False)
    screening = False
    if quota_driven:
        snapshot = setting(db, "public_quota_snapshot", {})
        if snapshot.get("available") == 0 and now < snapshot.get("next_check", 0):
            remaining = 0
        else:
            remaining = public_quota.refresh(db, log, now, reason="before_send")
            snapshot = setting(db, "public_quota_snapshot", {})
        if budget is not None:
            remaining = min(budget, remaining)
        if remaining <= 0:
            if setting(db, "public_research_on_quota", False):
                return
            limit = snapshot.get("daily_writing_limit")
            used_24h = snapshot.get("notes_written_in_past_24_hours")
            if (snapshot.get("remaining_quota") != 0 or type(limit) is not int
                    or type(used_24h) is not int or not 0 < limit <= used_24h):
                return
            screening = True
            row = next_ready_draft(db, mode, now, screening=True,
                                   release=snapshot.get("estimated_release", now))
            if not row:
                return
        elif selected_post is None:
            row = public_quota.prioritize_ready(
                db, row, remaining, setting(db, "public_ready_vote_fit"), now, log
            )
        deadline = row["created"] + (quota_horizon if row["arm"] == public_quota.ARM else regular_horizon)
        if time.time() >= min(deadline, END):
            return
    key = (mode, row["post"])
    try:
        note = ProposedMisleadingNote.model_validate_json(row["body"])
    except ValidationError:
        with db:
            db.execute("""UPDATE submissions SET stage='rejected',body=NULL
                          WHERE mode=? AND post=? AND stage='ready' AND body IS ?""", (*key, row["body"]))
        record(log, event="submission_body_invalid", mode=mode, post_id=row["post"])
        return remaining if quota_driven else None
    if readable_draft(note.note_text) != note.note_text:
        # Prior checks are tied to these exact bytes. Regeneration must precede any send.
        with db:
            db.execute("""UPDATE submissions SET stage='rejected',body=NULL
                          WHERE mode=? AND post=? AND stage='ready' AND body=?""", (*key, row["body"]))
        record(log, event="submission_text_encoding_rejected", mode=mode, post_id=row["post"])
        return remaining if quota_driven else None
    digest = sha256(note.note_text.encode()).hexdigest()
    if mode == "public":
        audit = {}
        tiered = row["arm"] == public_quota.ARM and quota_horizon > public_quota.LATE
        expand = multi_agent and setting(db, "public_expand_review", False)
        late = tiered and time.time() >= row["created"] + public_quota.LATE
        blocked, primary = (public_quota.send_review(db, row["post"], digest,
                            setting(db, "public_research_on_quota", False), expand=expand, multi_agent=multi_agent)
                            if row["arm"] == public_quota.ARM else (None, False))
        if note.post_id != row["post"] or (row["draft_digest"] and row["draft_digest"] != digest):
            verdict = "withhold"
            audit["reason"] = "queued_identity_mismatch"
        elif blocked:
            verdict = "withhold"
            audit["reason"] = blocked
        else:
            try:
                review_started = time.monotonic()
                reuse = (expand and not screening and row["arm"] == public_quota.ARM
                         and selected_post == note.post_id and not row["send_attempted"]
                         and public_quota.current_review.get() is not None
                         and public_quota.fresh_approval(note, public_source_review.get_original_for_review(note.post_id)))
                if writer_session.current.get() and not reuse:
                    verdict, audit["reason"] = "retry", "stale_or_changed_ranked_review"
                elif reuse:
                    if writer_session.current.get():
                        original = public_quota.current_review.get()[0]
                        audit["original"] = {
                            role: item.text for role in ("post", "quoted_post", "in_reply_to_post")
                            if (item := getattr(original, role)) is not None
                        }
                    audit["review_path"] = ("ranked_panel" if public_quota.current_review.get()[1].quota_review.basis == "single_pass"
                                            else "verified_pair")
                    verdict = "approved"
                else:
                    verdict = public_source_review.review_for_public_send(
                        note, setting(db, "public_review_publisher_hosts", []), audit,
                        **({"require_primary": True} if primary or late else {}),
                        **({"multi_agent": True} if multi_agent else {}),
                        **({"parallel": True} if expand else {}),
                    )
                audit["review_seconds"] = round(time.monotonic() - review_started, 2)
                if multi_agent and verdict == "approved":
                    panel = audit.get("agent_panel") or {}
                    if not reuse and (panel.get("decision") != "approved" or panel.get("draft_hash") != digest):
                        verdict, audit["reason"] = "withhold", "missing_panel_approval"
                    elif note.post_id in _account_posts():
                        verdict, audit["reason"] = "withhold", "account_already_wrote"
                if verdict == "approved" and late and not expand:
                    if not public_quota.recheck_late_growth(db, note.post_id, row["created"], audit):
                        verdict, audit["reason"] = "retry", "late_growth_unconfirmed"
                if verdict == "approved" and tiered and not late and time.time() >= row["created"] + public_quota.LATE:
                    verdict, audit["reason"] = "retry", "entered_late_tier"
            except Exception as exc:  # noqa: BLE001 -- the review failed before any POST
                verdict = "retry"
                audit["error"] = type(exc).__name__
        retry_count = 0
        source_failure = audit.get("reason") == "incomplete_citation_check" or (
            expand and audit.get("reason") == "incomplete_claim_evidence"
            and "unreadable" in (audit.get("citation_capture") or {}).values())
        if verdict == "retry" and source_failure:
            prior = row["review_retry_count"] if row["review_retry_digest"] == digest else 0
            retry_count = prior + 1
            audit["citation_retry_count"] = retry_count
            if (expand and not screening and row["arm"] == public_quota.ARM
                    and retry_count >= 2 and row["send_attempted"] == 0 and not row["rewrite_parent"]):
                verdict, audit["reason"] = "withhold", "unreadable_sources"
        record(log, event="public_queue_review" if screening else "public_final_review",
               post_id=row["post"], arm=row["arm"],
               draft_hash=digest, verdict=verdict, **audit)
        now = time.time()
        if verdict == "approved" and quota_driven and not screening:
            snapshot = setting(db, "public_quota_snapshot", {})
            if multi_agent or now >= snapshot.get("next_check", 0):
                remaining = min(remaining, public_quota.refresh(db, log, now, reason="after_review"))
                now = time.time()
        horizon = quota_horizon if row["arm"] == public_quota.ARM else regular_horizon
        deadline = min(row["created"] + horizon, START if row["arm"] == public_precheck_pilot.ARM else END)
        same_draft = "WHERE mode=? AND post=? AND stage='ready' AND body=?"
        if now >= deadline or verdict != "approved":
            with db:
                if now < deadline and verdict == "retry":
                    delay = 300 * 2 ** max(0, min(retry_count - 1, 3))
                    db.execute("UPDATE submissions SET retry_at=?,review_retry_digest=?,review_retry_count=? " + same_draft,
                               (now + delay, digest, retry_count, *key, row["body"]))
                else:
                    stage = "expired" if now >= deadline else "rejected"
                    withheld_digest = digest if stage == "rejected" and audit.get("reason") != "queued_identity_mismatch" else None
                    db.execute("UPDATE submissions SET stage=?,body=NULL,withheld_digest=?,withheld_reason=? " + same_draft,
                               (stage, withheld_digest, audit.get("reason") if verdict == "withhold" else None,
                                *key, row["body"]))
            return remaining if quota_driven else None
        if screening:
            with db:
                db.execute("UPDATE submissions SET screened_digest=?,draft_digest=? " + same_draft,
                           (digest, digest, *key, row["body"]))
            return
        if quota_driven and remaining <= 0:
            return
    with db:
        claimed = db.execute(
            "UPDATE submissions SET stage='sending',at=?,draft_digest=?,send_attempted=1 WHERE mode=? AND post=? AND stage='ready' AND body=?",
            (now, digest, *key, row["body"]),
        )
        if claimed.rowcount != 1:
            return
    # The sending claim can wait on SQLite after the last review and quota check.
    after_claim = time.time()
    if mode == "public" and after_claim >= deadline:
        with db:
            db.execute("""UPDATE submissions SET stage='expired',body=NULL,send_attempted=?,at=?
                          WHERE mode=? AND post=? AND stage='sending' AND draft_digest=?""",
                       (row["send_attempted"], row["at"], *key, digest))
        return remaining if quota_driven else None
    if mode == "public" and tiered and not late and after_claim >= row["created"] + public_quota.LATE:
        with db:
            db.execute("""UPDATE submissions SET stage='ready',send_attempted=?,at=?,
                          retry_at=? WHERE mode=? AND post=? AND stage='sending' AND draft_digest=?""",
                       (row["send_attempted"], row["at"], after_claim + 1, *key, digest))
        return remaining if quota_driven else None
    try:
        response = submit_note(note, test_mode=mode == "test")
        note_id = str(response["data"]["id"])
        if not note_id.isdigit():
            raise ValueError("missing X receipt")
    except Exception as exc:  # noqa: BLE001 -- ambiguous POST failures require reconciliation
        status = http_status(exc)
        # A definite rejection is retryable when permission/quota returns. Ambiguous writes
        # remain 'sending' and are reconciled by sync(); never blindly repeat a POST.
        problem = exc if isinstance(exc, SubmissionError) else None
        details = {"problem_type": problem.problem} if problem and problem.problem else {}
        if problem and status == 403:
            details.update(provider_messages=problem.messages, provider_codes=problem.codes)
        try_other_draft = False
        if problem and problem.full_post:
            details.update(retry_scope="post", reason="post_full")
            with db:
                db.execute("""UPDATE submissions SET stage='rejected',body=NULL,withheld_reason='post_full'
                              WHERE mode=? AND post=? AND stage='sending'""", key)
        elif status in (401, 403, 429):
            limited_to_post = bool(problem and problem.post_specific)
            fallback = 900 if status == 429 else 1800
            retry_at = (problem.retry_at if problem else None)
            if retry_at is not None:
                # Use X's own reset, with a one-second floor to avoid immediate repeat calls.
                retry_at = max(time.time() + 1, retry_at)
            else:
                retry_at = time.time() + fallback
            with db:
                # A positive quota does not explain a generic 403. One independently ready
                # original may proceed; two distinct refusals trigger the account cooldown.
                if quota_driven and problem and problem.generic_forbidden:
                    prior = setting(db, "public_generic_refusal", {})
                    try_other_draft = prior.get("until", 0) <= now or prior.get("post") == row["post"]
                    db.execute("INSERT OR REPLACE INTO state VALUES('public_generic_refusal',?)",
                               (json.dumps({"post": row["post"], "until": retry_at}),))
                scope = "post" if limited_to_post else "draft" if try_other_draft else "account"
                details.update(retry_scope=scope, retry_at=retry_at,
                               server_wait=bool(problem and problem.retry_at is not None))
                db.execute(
                    "UPDATE submissions SET stage='ready',retry_at=? WHERE mode=? AND post=?",
                    (retry_at, *key),
                )
                if scope == "account":
                    db.execute("INSERT OR REPLACE INTO state VALUES(?,?)",
                               ("submit_after_" + mode, json.dumps(retry_at)))
        elif status in (400, 404, 422):
            with db:
                db.execute(
                    "UPDATE submissions SET stage='rejected',body=NULL WHERE mode=? AND post=?",
                    key,
                )
        record(
            log,
            event="submission_error",
            mode=mode,
            post_id=row["post"],
            http_status=status,
            error=type(exc).__name__,
            **details,
        )
        if quota_driven and (try_other_draft or (problem and problem.post_specific)):
            return remaining
        return
    with db:
        db.execute(
            "UPDATE submissions SET stage='confirmed',body=NULL,note_id=? WHERE mode=? AND post=?",
            (note_id, *key),
        )
        if quota_driven:
            db.execute("DELETE FROM state WHERE key='public_generic_refusal'")
    if quota_driven:
        available = public_quota.refresh(db, log, time.time(), reason="confirmed")
    record(
        log,
        event="submitted",
        mode=mode,
        post_id=row["post"],
        note_id=note_id,
        generation=row["generation"],
        arm=row["arm"],
    )
    if mode == "public":
        receipts = receipt_audit.run(db, log, note_id=note_id, hosts=setting(db, "public_review_publisher_hosts", []))
        if writer_session.current.get():
            writer_session.confirm(receipts, note_id, note, log)
    if quota_driven:
        return min(remaining - 1, available)


def capture_public_head(db, posts, observed_at, *, priority_model=None, type_fit=None):
    """Save this response before another feed, receipt or model call can fail."""
    contexts = {p.post.post_id: p for p in posts}
    first_audit = setting(db, "public_head_audit_since") is None
    with db:
        if first_audit:
            db.execute(
                "INSERT INTO state VALUES('public_head_audit_since',?)",
                (json.dumps(observed_at),),
            )
        if not contexts:
            return
        ids = tuple(contexts)
        marks = ",".join("?" for _ in ids)
        known = db.execute(
            f"""SELECT post FROM public_feed_impressions WHERE post IN ({marks})
                UNION ALL SELECT post FROM public_overage_observations WHERE post IN ({marks})
                UNION ALL SELECT post FROM work WHERE mode='public' AND post IN ({marks}) AND retry_at IS NULL
                UNION ALL SELECT post FROM submissions WHERE mode='public' AND post IN ({marks})""",
            ids * 4,
        )
        known_ids = {r[0] for r in known}
        for pid, context in contexts.items():
            if pid in known_ids:
                continue
            post = context.post
            created = post.created_at.timestamp()
            if created <= observed_at - 8 * 3600:
                db.execute(
                    "INSERT INTO public_overage_observations VALUES(?,?,?,?)",
                    (pid, observed_at, created, first_audit),
                )
            else:
                db.execute(
                    "INSERT INTO public_feed_impressions VALUES(?,?,?,?)",
                    (pid, observed_at, created, post.impression_count),
                )
                if priority_model:
                    public_post_priority.capture(db, context, priority_model)
                if type_fit:
                    public_type_shadow.capture(db, context, type_fit)


def recover_deferred_public_posts(db, args, head, cursor, page_size):
    now = time.time()
    listed = {p.post.post_id for p in head}
    miss_key = "public_source_review_page_misses"
    previous = setting(db, miss_key, {})
    misses = {pid: entry for pid, entry in previous.items()
              if pid not in listed and entry["expires"] > now}
    if not cursor or now < setting(db, "next_public_backlog_scan", 0):
        if misses != previous:
            save(db, miss_key, misses)
        return head
    missing = {post for (post,) in db.execute(
        """SELECT i.post FROM public_feed_impressions i WHERE i.created>?
           AND NOT EXISTS(SELECT 1 FROM public_attempts a WHERE a.post=i.post)
           AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=i.post)
           AND NOT EXISTS(SELECT 1 FROM work w WHERE w.mode='public' AND w.post=i.post AND w.retry_at IS NULL)""",
        (now - 8 * 3600,),
    )}
    recheck_shadows = getattr(args, "public_shadow_recheck", False)
    if ((getattr(args, "public_reader_query_retry", False) or getattr(args, "public_evidence_retry", False) or recheck_shadows)
            and not args.public_corpus and now < END):
        missing.update(row[0] for row in public_evidence_retry.pending(db, args.model, now))
        if recheck_shadows:
            missing.update(row[0] for row in public_evidence_retry.pending_shadow_rechecks(db, args.model, now))
    if getattr(args, "public_quality_image_retry", False) and not args.public_corpus and now < END:
        missing.update(row[0] for row in public_evidence_retry.pending_quality_images(db, args.model, now))
        missing.update(public_image_query.legacy_citation_cases(db, args.model, now))
    if getattr(args, "public_scope_publisher", None) and not args.public_corpus and now < END:
        missing.update(public_scope_revision.cases(db, args.model, now))
    if getattr(args, "public_post_priority", False) and not args.public_corpus and now < END:
        missing.update(row[1] for row in public_post_priority.pending_trials(db, args.model, now))
        fit = getattr(args, "public_type_fit", None)
        if fit and getattr(args, "public_reader_priority", False):
            candidates = list(public_post_priority.research_candidates(db, args.model, fit[0], now))
            if (public_post_priority.has_research_pair(candidates)
                    and not public_post_priority.has_research_pair([c for c in candidates if c.post in listed])):
                missing.update(c.post for c in candidates if public_post_priority.usable(c))
    if getattr(args, "public_near_zero_pilot", False) and not args.public_corpus and now < START:
        missing.update(r[0] for r in public_precheck_pilot.pending(db, args.model, now, START))
    if getattr(args, "public_fresh_reach", False) and not args.public_corpus and now < END:
        missing.update(r[0] for r in public_fresh_reach.pending_searches(db, args.model, now))
        missing.update(r[0] for r in public_fresh_reach.candidates(db, args.model, now))
    missing.update(replay_recheck.pending_public_revisions(
        db, args.model, getattr(args, "public_revision_inputs", {}), now))
    if trait := getattr(args, "public_revision_criterion", None):
        missing.update(public_revision_trial.pending(db, args.model, trait, now))
    missing.difference_update(listed)
    reviews = {}
    if getattr(args, "public_source_review", False) and not args.public_corpus and now < END:
        reviews = public_source_review.candidates(db, args.model, now)
    optional = {pid: p for pid, p in reviews.items()
                if p.arm is None and pid not in missing and pid not in listed}
    misses = {pid: entry for pid, entry in misses.items() if pid in optional}
    waiting = {pid for pid, entry in misses.items() if entry["probe_at"] > now}
    missing.update(reviews.keys() - listed)
    due = missing - waiting
    if not due:
        if misses != previous:
            save(db, miss_key, misses)
        if waiting:
            record(args.log, event="public_deferred_lookup_deferred", waiting_reviews=len(waiting),
                   next_probe_seconds=round(min(misses[pid]["probe_at"] for pid in waiting) - now))
        return head
    recovered = []
    total = len(missing)
    scanned = set()
    cooldown = 60
    status = None
    error = None
    while cursor and cursor not in scanned and len(scanned) < 2 and due:
        scanned.add(cursor)
        try:
            extra, cursor = get_public_page(page_size, cursor)
        except Exception as exc:  # noqa: BLE001 -- primary-page service continues on optional fetch failure
            status, error = http_status(exc), type(exc).__name__
            if status == 429:
                cooldown = 900
            break
        for post in extra:
            if post.post.post_id in missing:
                recovered.append(post)
                missing.remove(post.post.post_id)
                due.discard(post.post.post_id)
                misses.pop(post.post.post_id, None)
    if error is None:
        for pid in due & optional.keys():
            delay = min(300, 2 * misses[pid]["delay"]) if pid in misses else 60
            expires = optional[pid].created + public_source_review.LIMIT
            probe_at = min(now + delay, max(now + 60, expires - 300))
            misses[pid] = {"delay": delay, "probe_at": probe_at, "expires": expires}
    if misses != previous:
        save(db, miss_key, misses)
    save(db, "next_public_backlog_scan", now + cooldown)
    record(args.log, event="public_deferred_lookup", pending_off_head=total,
           page_requests=len(scanned), found_still_listed=len(recovered),
           optional_reviews=len(optional), waiting_reviews=len(waiting),
           recovered_reviews=sum(p.post.post_id in optional for p in recovered),
           http_status=status, error=error)
    return [*head, *recovered]


def fetch(db, args):
    if args.publish_when_admitted and (
        setting(db, "admitted", False) or time.time() >= setting(db, "next_probe", 0)
    ):
        page_size = getattr(args, "public_page_size", None) or args.posts
        requested_at = time.time()
        try:
            posts, public_cursor = get_public_page(page_size)
        except Exception as exc:
            if http_status(exc) != 403 or setting(db, "admitted", False):
                raise
            save(db, "next_probe", time.time() + 300)
            record(args.log, event="public_access", http_status=403)
        else:
            observed_at = time.time()
            admitted = setting(db, "admitted", False)
            stored_size = setting(db, "public_scan_size")
            previous_size = stored_size or args.posts
            if not admitted or page_size != stored_size:
                # On expansion seed the newly exposed tail. Retain candidates observed on prior polls.
                baseline = posts[previous_size:] if admitted else posts
                with db:
                    db.executemany(
                        """INSERT OR IGNORE INTO work SELECT 'public',?,NULL WHERE ? OR NOT EXISTS
                           (SELECT 1 FROM public_feed_impressions WHERE post=?)""",
                        [(p.post.post_id, not admitted, p.post.post_id) for p in baseline],
                    )
                    db.execute("INSERT OR REPLACE INTO state VALUES('admitted','true')")
                    db.execute("INSERT OR REPLACE INTO state VALUES('public_scan_size',?)",(json.dumps(page_size),))
            if not admitted:
                record(
                    args.log,
                    event="public_access",
                    http_status=200,
                    initial_snapshot=len(posts),
                )
            elif page_size != previous_size:
                record(args.log, event="public_scan_size_changed", previous=previous_size,
                       current=page_size, snapshot_tail=len(baseline))
            priority_model = args.model if getattr(args, "public_post_priority", False) and not args.public_corpus else None
            fit = getattr(args, "public_type_fit", None)
            capture_public_head(db, posts, observed_at, priority_model=priority_model, type_fit=fit)
            fresh_reach = getattr(args, "public_fresh_reach", False)
            if fresh_reach:
                public_fresh_reach.observe(db, posts, observed_at, requested=requested_at)
                public_reach_pace.observe(db, posts, observed_at)
            if getattr(args, "public_research_on_quota", False) and not public_quota.refresh(db, args.log, observed_at):
                return "public", posts, public_cursor
            if fit:
                job = args.type_shadow_job
                if job is not None and job.done():
                    try:
                        job.result()
                    except Exception as exc:  # noqa: BLE001 -- optional shadow computation
                        record(args.log, event="public_type_shadow_error", error=type(exc).__name__)
                    args.type_shadow_job = None
                if args.type_shadow_job is None and public_type_shadow.pending(db):
                    args.type_shadow_job = args.record_shadow_pool.submit(public_type_shadow.score_one, args.db, args.log)
            if admitted:
                head_size = len(posts)
                recovery_started = time.time()
                posts = recover_deferred_public_posts(db, args, posts, public_cursor, page_size)
                if fresh_reach and len(posts) > head_size:
                    recovered_at = time.time()
                    public_fresh_reach.observe(db, posts[head_size:], recovered_at, requested=recovery_started)
                    public_reach_pace.observe(db, posts[head_size:], recovered_at)
            return "public", posts, public_cursor
    cursor = setting(db, "cursor")
    try:
        posts, following = get_eligible_page(
            getattr(args, "test_page_size", None) or args.posts, cursor,
            include_authors=getattr(args, "test_author_context", False),
        )
    except Exception as exc:
        if cursor and http_status(exc) == 400:
            save(db, "cursor", None)
        raise
    return "test", posts, following


def advance_quality(db, model, mode, log):
    latest = rsi.latest_trial(db, model, mode)
    if not latest or latest.phase != "quality":
        return
    g = latest.generation
    cohorts = quality.summary(db, g, mode)
    coverage = rsi.tally(rsi.observations(db, g, "confirm"))
    decision = quality.decision(cohorts, coverage)
    first = db.execute(
        "SELECT min(at) FROM quality_assignments WHERE generation=? AND mode=?",
        (g, mode),
    ).fetchone()[0]
    expired = first is not None and time.time() - first > 7 * 86400
    if not decision and expired:
        decision = "retained"
    if decision:
        with db:
            db.execute(
                "UPDATE experiments SET phase=? WHERE generation=? AND phase='quality'",
                (decision, g),
            )
            db.execute(
                "INSERT OR REPLACE INTO quality_reports VALUES(?,?,?)",
                (g, mode, json.dumps(cohorts)),
            )
        record(
            log,
            event="quality_decision",
            incomplete=any(c["resolved"] < quality.TARGET for c in cohorts.values()),
            generation=g,
            mode=mode,
            decision=decision,
            cohorts=cohorts,
            coverage=coverage,
        )


def recovery_batch(db, args, posts, mode):
    if (
        mode != "test"
        or not getattr(args, "learn_from_feedback", False)
        or args.public_corpus
    ):
        return None
    row = db.execute(
        "SELECT generation,phase,challenger FROM experiments WHERE model=? AND mode='test' ORDER BY generation DESC LIMIT 1",
        (args.model,),
    ).fetchone()
    if not row or row["phase"] not in ("quality", "promoted"):
        return None
    generation, _, policy = row
    key = f"test/{args.model}/recovery/" + sha256(policy.encode()).hexdigest()[:12]
    targets = {}
    for post in posts:
        pid = post.post.post_id
        eligible = db.execute(
            """
            WITH runs AS (
                SELECT generation,phase FROM qualification_history WHERE post=:post AND outcome<>'error'
                    AND phase NOT IN ('evidence_research','revision_pilot','revision_sources_v1','author_context_v1','score_retry_v1','research_trait','replay_positive_recheck')
                UNION ALL SELECT generation,'paired' FROM pairs WHERE model=:model AND post=:post
            ), exposures AS (
                SELECT e.generation,e.incumbent,e.challenger,r.phase
                FROM runs r JOIN experiments e USING(generation) WHERE e.model=:model
            )
            SELECT 1 FROM work w WHERE w.mode=:work AND w.post=:post AND w.retry_at IS NULL
              AND EXISTS (SELECT 1 FROM exposures)
              AND NOT EXISTS (SELECT 1 FROM exposures WHERE generation>:generation OR incumbent=:policy
                              OR (challenger=:policy AND (generation<>:generation
                                  OR phase NOT IN ('screen','confirm','quality'))))
              AND NOT EXISTS (SELECT 1 FROM submissions WHERE mode='test' AND post=:post)
              AND NOT EXISTS (SELECT 1 FROM quality_assignments WHERE generation=:generation AND mode='test' AND post=:post)
              AND NOT EXISTS (SELECT 1 FROM work WHERE mode=:key AND post=:post AND (retry_at IS NULL OR retry_at>:now))
        """,
            {
                "work": "test/" + args.model,
                "model": args.model,
                "post": pid,
                "generation": generation,
                "policy": policy,
                "key": key,
                "now": time.time(),
            },
        ).fetchone()
        if eligible:
            targets[pid] = post
    if not targets:
        targets = evidence_retry.eligible(db, args.model, generation, posts)
        if not targets:
            pilot = getattr(args, "revision_pilot", None)
            if pilot:
                targets = revision_pilot.targets(
                    db, pilot, args.model, generation, posts
                )
                if targets:
                    return (
                        targets,
                        pilot.key,
                        rsi.Trial(
                            generation,
                            args.model,
                            pilot.trait,
                            "",
                            revision_pilot.PHASE,
                        ),
                    )
            return None
        trial = rsi.Trial(
            generation, args.model, evidence_retry.INSTRUCTION, "", evidence_retry.PHASE
        )
        return targets, evidence_retry.WORK_KEY, trial
    trial = rsi.Trial(generation, args.model, policy, "", "recovery")
    return targets, key, trial


def recheck_public_revision(db, args, posts, *, assess_draft=None):
    cases = replay_recheck.pending_public_revisions(
        db, args.model, args.public_revision_inputs, time.time()
    )
    jobs = {pid: (*case, "guided") for pid, case in cases.items()}
    return run_public_revision(db, args, posts, jobs, replay_recheck.PUBLIC_REVISION, assess_draft=assess_draft)


def run_public_revision(db, args, posts, cases, phase, *, assess_draft=None):
    assess_draft = assess_draft or assess
    by_id = {p.post.post_id: p for p in posts}
    for pid, (text, generation, trait, treatment) in cases.items():
        post = by_id.get(pid)
        if (
            post is None
            or time.time() >= END
            or not 0 <= time.time() - post.post.created_at.timestamp() < 8 * 3600
        ):
            continue
        previous = ProposedMisleadingNote(
            post_id=pid, note_text=text, misleading_tags=[]
        )
        arm = f"{phase}/{trait}"
        if phase == public_revision_trial.PHASE:
            arm += "/" + treatment
        hint = TRAITS[trait] if treatment == "guided" else ""
        policy = rsi.ResearchStrategy(
            instruction=hint, open_citations=True
        ).encode()
        draft = assess_draft(
            post,
            args.log,
            policy,
            rejected=previous,
            mode="public",
            revision_hint=hint,
            require_changed_text=True,
            trace_stage=arm,
        )
        if draft.outcome == "positive" and (
            not draft.note
            or draft.note.post_id != pid
            or draft.score is None
            or not math.isfinite(draft.score)
            or draft.score <= 0
        ):
            draft = Draft("error", generated=draft.generated)
        if (
            time.time() >= END
            or time.time() - post.post.created_at.timestamp() >= 8 * 3600
        ):
            draft = Draft("expired", generated=draft.generated)
        trial = rsi.Trial(
            generation, args.model, policy, "", phase
        )
        remember(
            db,
            "public",
            post,
            trial,
            (draft, None, arm, draft),
            "public/" + args.model + "/" + phase,
        )
        record(
            args.log,
            event=phase,
            treatment=treatment,
            mode="public",
            post_id=pid,
            criterion=trait,
            outcome=draft.outcome,
        )
        if draft.outcome == "positive":
            flush(db, args.log, "public")
        return 1
    return 0


def recheck_image_query(db, args, posts, assess_draft, *, legacy_citation=False):
    now = time.time()
    phase = public_image_query.CITATION_RECHECK if legacy_citation else public_image_query.RECHECK
    cases = (public_image_query.legacy_citation_cases(db, args.model, now) if legacy_citation
             else {pid: (*case, "image_plan") for pid, case in args.image_query_cases.items()})
    selected = public_image_query.pending(db, args.model, cases, posts, now, phase=phase)
    if not selected:
        return 0
    post, generation, policy, variant = selected
    arm = phase + "/" + variant
    draft = assess_draft(post, args.log, policy, mode="public", trace_stage=arm)
    if draft.outcome == "positive":
        if (not draft.note or draft.note.post_id != post.post.post_id or draft.score is None
                or not math.isfinite(draft.score) or draft.score <= 0):
            draft = Draft("error", generated=draft.generated)
        else:
            cited = public_evidence_retry.source_evidence(draft)[1]
            if legacy_citation and not public_evidence_retry.publication_route(draft, cited):
                draft = Draft("NO CHECKED CITATION", generated=True)
            elif not legacy_citation and not cited:
                draft = Draft("NO RETRIEVED CITATION", generated=True)
    if time.time() >= END or time.time() - post.post.created_at.timestamp() >= 8 * 3600:
        draft = Draft("expired", generated=draft.generated)
    trial = rsi.Trial(generation, args.model, policy, "", phase)
    remember(db, "public", post, trial, (draft, None, arm, draft), "public/" + args.model + "/" + phase)
    record(args.log, event=phase, post_id=post.post.post_id, generation=generation, outcome=draft.outcome)
    if draft.outcome == "positive":
        flush(db, args.log, "public")
    return 1


def run_source_review(db, args, posts, assess_draft):
    now = time.time()
    if now >= END:
        return 0
    visible = {p.post.post_id: p for p in posts if 0 <= now - p.post.created_at.timestamp() < public_source_review.LIMIT}
    if not visible:
        return 0
    cases = public_source_review.candidates(db, args.model, now)
    parent = next((p for pid, p in cases.items() if pid in visible), None)
    if parent is None:
        return 0
    arm = public_source_review.assign(db, args.model, parent, now, START)
    if arm is None:
        return 0
    post = visible[parent.post]
    deadline = min(END, post.post.created_at.timestamp() + public_source_review.LIMIT)
    phase = public_source_review.PHASE
    path = phase + "/" + arm
    prior = ProposedMisleadingNote(post_id=parent.post, note_text=parent.text, misleading_tags=[])
    policy = rsi.ResearchStrategy(instruction="", use_attached_media=True, open_citations=True).encode()
    audit = (None, None, None)
    draft = Draft("expired")
    if time.time() < deadline:
        try:
            draft = assess_draft(post, args.log, policy, rejected=prior, mode="public", revision_source_scope=arm,
                                 require_changed_text=True, trace_stage=path)
            audit = (draft.score, None, None)
            draft, audit = public_source_review.gate(post, parent, arm, draft, set(args.public_scope_publisher or ()),
                                                    partial(evaluate, args.log))
        except Exception as exc:  # A failed optional lookup consumes the reserved search.
            record(args.log, event=phase + "_error", post_id=parent.post, error=type(exc).__name__)
            draft = Draft("error", generated=draft.generated)
    if time.time() >= deadline:
        draft = Draft("expired", generated=draft.generated)
    trial = rsi.Trial(parent.generation, args.model, policy, "", phase)
    remember(db, "public", post, trial, (draft, None, path, draft), "public/" + args.model + "/" + phase,
             learn=getattr(args, "learn_from_feedback", False), source_review_audit=audit)
    record(args.log, event=phase, post_id=parent.post, arm=arm, parent_digest=parent.digest,
           parent_score=parent.score, outcome=draft.outcome, first_score=audit[0], new_url=audit[1],
           evidence=audit[2], score=draft.score)
    if draft.outcome == "positive":
        flush(db, args.log, "public")
    return 1


def run_scope_revision(db, args, posts):
    now = time.time()
    phase = public_scope_revision.PHASE
    candidates = public_scope_revision.cases(db, args.model, now)
    selected = public_image_query.pending(db, args.model, candidates, posts, now, phase=phase)
    if selected is None or now >= END:
        return 0
    post, generation, parent = selected
    pid = post.post.post_id
    arm = phase + "/" + public_scope_revision.EDIT
    try:
        draft = public_scope_revision.assess(post, parent, set(args.public_scope_publisher), args.model, args.log, evaluate)
    except Exception as exc:  # noqa: BLE001 -- isolate a failed optional evidence lookup
        record(args.log, event="public_scope_error", post_id=pid, error=type(exc).__name__)
        draft = Draft("error")
    if time.time() >= min(END, post.post.created_at.timestamp() + public_scope_revision.LIMIT):
        draft = Draft("expired", generated=draft.generated)
    trial = rsi.Trial(generation, args.model, arm, "", phase)
    remember(db, "public", post, trial, (draft, None, arm, draft), "public/" + args.model + "/" + phase,
             scope_parent_digest=sha256(parent.encode()).hexdigest())
    record(args.log, event=phase, post_id=pid, generation=generation, outcome=draft.outcome, score=draft.score)
    if draft.outcome == "positive":
        flush(db, args.log, "public")
    return 1


def run_priority_search(db, args, posts, assess_draft, *, audit=None):
    now = time.time()
    if now >= END:
        return 0
    visible = {p.post.post_id: p for p in posts if 0 <= now - p.post.created_at.timestamp() < 8*3600}
    serving = rsi.latest_trial(db, args.model, "public")
    if not serving or not visible:
        if audit is not None:
            audit["route"] = "no_serving_policy" if not serving else "no_visible_young_posts"
        return 0
    fit = getattr(args, "public_type_fit", None)
    targeted = public_evidence_retry.policy_for(serving.serving_policy, "targeted")
    trial = public_post_priority.next_trial(
        db, args.model, visible, now, START, serving.generation,
        targeted,
        break_tie=public_priority_ties.live_choice if getattr(args, "public_priority_tiebreak", False) else None,
        compare_quotes=getattr(args, "public_quote_priority", False),
        reader_fit=fit[0] if fit and getattr(args, "public_reader_priority", False) else None,
        audit=audit,
    )
    if trial is None:
        if not getattr(args, "public_fresh_reach", False):
            return 0
        assigned = public_fresh_reach.extra_trial(db, args.model, visible, now, START, serving.generation, targeted)
        if assigned is None:
            return 0
        pid, selection, generation, policy = assigned
        phase = public_fresh_reach.PHASE
        if selection == "usual":
            record(args.log, event=phase, post_id=pid, selection=selection)
            return 0
        search_deadline = public_fresh_reach.FRESH
        finish = public_fresh_reach.finish
    else:
        _, pid, selection, generation, policy = trial
        phase = "post_priority_extra"
        search_deadline = 8*3600
        finish = public_post_priority.finish
    post = visible[pid]
    if time.time() >= min(END, post.post.created_at.timestamp() + search_deadline):
        with db:
            finish(db, pid, Draft("expired_before_search"))
        return 0
    arm = phase + "/" + selection
    try:
        draft = assess_draft(post, args.log, policy, mode="public", trace_stage=arm)
    except Exception as exc:  # noqa: BLE001 -- charge a failed extra search to its reserved slot
        record(args.log, event=phase + "_error", error=type(exc).__name__)
        draft = Draft("error")
    if draft.outcome == "positive" and (not draft.note or draft.note.post_id != pid
            or draft.score is None or not math.isfinite(draft.score) or draft.score <= 0):
        draft = Draft("error", generated=draft.generated)
    if time.time() >= min(END, post.post.created_at.timestamp() + 8*3600):
        draft = Draft("expired", generated=draft.generated)
    remember(db, "public", post, rsi.Trial(generation, args.model, policy, "", phase),
             (draft, None, arm, draft), "public/" + args.model + "/" + phase,
             learn=getattr(args, "learn_from_feedback", False))
    record(args.log, event=phase, post_id=pid, selection=selection, outcome=draft.outcome)
    if draft.outcome == "positive":
        flush(db, args.log, "public")
    return 1


def batch(db, args):
    mode, posts, cursor = fetch(db, args)
    shadow_enabled = mode == "public" and getattr(args, "public_record_shadow", False) and not args.public_corpus
    pilot_enabled = mode == "public" and getattr(args, "public_near_zero_pilot", False) and not args.public_corpus
    options = {}
    if shadow_enabled:
        options["record_shadow_db"] = args.db
    if pilot_enabled:
        options["score_audit_db"] = args.db
    assess_draft = partial(assess, **options) if options else assess
    feed_at = time.time()
    returned = len(posts)
    track_growth = False
    if mode == "public" and setting(db, "public_max_post_age_hours"):
        horizon = public_quota.post_age_limit(db)
        posts = [p for p in posts if 0 <= feed_at - p.post.created_at.timestamp() < horizon]
        track_growth = horizon <= 24 * 3600 or getattr(args, "public_research_on_quota", False)
        if track_growth:
            rising_posts.observe(db, posts, feed_at)
    if mode == "test" and (pilot := getattr(args, "revision_pilot", None)):
        revision_pilot.freeze_inputs(db, pilot, args.model)
    if time.time() >= setting(db, "sync_after_" + mode, 0):
        sync(db, args.log, mode)
        save(db, "sync_after_" + mode, time.time() + 180)
    advance_quality(db, args.model, mode, args.log)
    dynamic = mode == "public" and getattr(args, "public_research_on_quota", False)
    if dynamic:
        searched = 0
        remaining = public_quota.refresh(db, args.log, time.time())
        if remaining and time.time() >= setting(db, "submit_after_public", 0):
            # Compare currently visible candidates before serving the previous queue.
            # The quota pass uses current impressions, post ages and a fresh evidence review.
            searched = public_quota.step(db, args, posts, assess_draft, remember, flush, END, remaining,
                              next_page=cursor)
            flush(db, args.log, mode)
            remaining = public_quota.refresh(db, args.log, time.time())
        else:
            remaining = 0
        if not remaining:
            reconcile_last_test_receipts(db, args.log)
            record(args.log, event="public_page", returned=returned, selected=searched, research_deferred=not bool(searched),
                   reason="waiting_for_capacity_or_retry")
            due = setting(db, "public_quota_snapshot", {}).get("next_check", time.time() + 30)
            return max(1, min(30, due - time.time()))
        # Research one alternate in parallel when a candidate may fail review.
        # The send gate still rechecks X quota and the exact draft.
        args = copy(args)
        args.posts = min(args.posts, remaining + 1)
    else:
        flush(db, args.log, mode)
    corpus = None
    work_key = mode + "/" + args.model
    if args.public_corpus:
        if time.time() >= setting(db, "next_refresh", 0):
            processed, failed = public_corpus.refresh(db, include_archive=True)
            save(db, "next_refresh", time.time() + (900 if failed else 3600))
            record(
                args.log,
                event="public_corpus_refresh",
                articles=processed,
                errors=failed,
            )
        corpus = list(
            db.execute(
                "SELECT * FROM evidence WHERE published>=date('now','-35 day') ORDER BY url, claim"
            )
        )
        version = sha256(
            json.dumps([tuple(r) for r in corpus], ensure_ascii=False).encode()
        ).hexdigest()[:16]
        work_key += "/" + version
    candidates = {}
    for post in posts:
        key = (mode, post.post.post_id)
        work = db.execute(
            "SELECT retry_at FROM work WHERE mode IN (?,?) AND post=? ORDER BY retry_at LIMIT 1",
            (mode, work_key, key[1]),
        ).fetchone()
        exists = db.execute(
            "SELECT 1 FROM submissions WHERE mode=? AND post=?", key
        ).fetchone()
        if exists or work and (work[0] is None or work[0] > time.time()):
            continue
        if (
            mode == "public"
            and post.post.created_at.timestamp() <= time.time() - 8 * 3600
        ):
            continue
        candidates[post.post.post_id] = post
    if mode == "public":
        public_media.capture(db, posts, feed_at)
    retry_pilot = getattr(args, "score_retry", None) if mode == "test" else None
    research_cases = {}
    recovery = None
    unreserved = posts
    research_name = ""
    if mode == "test" and not candidates:
        plans = ([""] if getattr(args, "test_trait_replays", None) else []) + list(
            getattr(args, "research_plans", ())
        )
        for name in plans:
            cases = research_trait.pending(db, args.model, name)
            if not recovery:
                recovery = research_trait.select(
                    db, args.model, posts, cases, args.posts, name
                )
                if recovery:
                    research_cases, research_name = cases, name
            unreserved = [p for p in unreserved if p.post.post_id not in cases]
    if mode == "test" and not candidates and getattr(args, "test_revision_sources", False):
        if not recovery:
            recovery = revision_sources.select(db, args.model, unreserved, args.posts)
        source_pending = revision_sources.pending(db, args.model)
        unreserved = [p for p in unreserved if p.post.post_id not in source_pending]
    other_posts = unreserved
    if retry_pilot and not candidates and not recovery:
        reserved = {p for (p,) in db.execute("SELECT post FROM score_retry_cases WHERE model=?", (args.model,))}
        other_posts = [p for p in unreserved if p.post.post_id not in reserved]
    if mode == "test" and not candidates and not recovery and getattr(args, "recover_test_replay_positives", False):
        recovery = replay_recheck.select(db, args.model, other_posts, min(args.workers, args.posts))
    if not candidates and not recovery:
        recovery = recovery_batch(db, args, other_posts, mode)
    if (not candidates and not recovery and mode == "test" and not args.public_corpus
            and (retry_pilot or getattr(args, "test_author_context", False))):
        generation = db.execute(
            "SELECT max(generation) FROM experiments WHERE model=? AND mode='test'", (args.model,)
        ).fetchone()[0]
        if generation is not None:
            limit = min(args.posts, args.workers)
            if retry_pilot and (targets := score_retry.targets(db, retry_pilot, args.model, generation, unreserved, limit)):
                recovery = (targets, f"test/{args.model}/{score_retry.PHASE}",
                            rsi.Trial(generation, args.model, score_retry.INSTRUCTION, "", score_retry.PHASE))
            elif getattr(args, "test_author_context", False):
                targets = author_context.targets(db, args.model, generation, other_posts, limit)
                if targets:
                    recovery = (targets, f"test/{args.model}/{author_context.PHASE}",
                                rsi.Trial(generation, args.model, "", "", author_context.PHASE))
    if recovery:
        candidates, work_key, recovery_trial = recovery
    available = len(candidates)
    repeat_page = mode == "test" and available > args.posts
    if repeat_page:
        candidates = dict(list(candidates.items())[: args.posts])
    post_priority = mode == "public" and getattr(args, "public_post_priority", False) and not args.public_corpus
    if post_priority and available > min(args.posts, args.workers):
        candidates = public_post_priority.batch_order(
            db, candidates, args.posts, min(args.posts, args.workers), args.model, time.time(), args.log,
            fresh_reach=getattr(args, "public_fresh_reach", False),
            pace=rising_posts.measure(db, candidates.values(), time.time(), horizon) if track_growth else None)
    elif mode == "public" and available > args.posts:
        # Serve older observations first while they remain in the contest feed and under eight hours.
        # Feed order breaks ties among posts first observed in the same poll.
        placeholders = ",".join("?" for _ in candidates)
        seen_at = dict(db.execute(
            f"SELECT post,seen_at FROM public_feed_impressions WHERE post IN ({placeholders})",
            tuple(candidates),
        ))
        candidates = {pid: candidates[pid] for pid in sorted(candidates, key=seen_at.__getitem__)[:args.posts]}
    if candidates:
        learn = bool(
            getattr(args, "learn_from_feedback", False) and not args.public_corpus
        )
        try:
            if recovery:
                trial = recovery_trial
            elif args.public_corpus:
                trial = rsi.policy(
                    db,
                    args.model,
                    propose=public_corpus.propose,
                    first=public_corpus.PUNCTUATION,
                    mode=mode,
                )
            else:
                feedback = setting(db, "feedback_" + mode, {})
                latest = rsi.latest_trial(db, args.model, mode) if learn else None
                if learn and (not latest or latest.phase in ("retained", "promoted")):
                    feedback.update(rsi_feedback.operational(args.log.parent, mode))
                    feedback["submitted_precheck_outcomes"] = score_outcomes.audit(
                        db, args.log, START, END, time.time()
                    )
                    if mode == "public":
                        feedback["qualification_query_routes"] = setting(db, "feedback_test", {}).get(
                            "qualification_query_routes", {}
                        )
                trial = rsi.policy(
                    db,
                    args.model,
                    feedback,
                    compare_media=getattr(args, "compare_media", False),
                    compare_research=getattr(args, "compare_research", False),
                    learning_mode=mode if learn else None,
                    mode=mode,
                )
        except Exception as exc:
            latest = rsi.latest_trial(db, args.model, mode)
            if not latest or latest.phase not in {"promoted", "retained"}:
                raise
            trial = rsi.Trial(latest.generation, args.model, latest.serving_policy, "", "serving")
            record(args.log, event="reflection_deferred", error=type(exc).__name__)
        sample = rsi.tally(rsi.observations(db, trial.generation, trial.phase))[
            "comparable"
        ]
        slots = (rsi.SCREEN if trial.phase == "screen" else rsi.CONFIRM) - sample
        record(
            args.log,
            event="batch",
            mode=mode,
            candidates=len(candidates),
            generation=trial.generation,
            phase=trial.phase,
            model=args.model,
        )
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            cohorts = (
                quality.summary(db, trial.generation, mode)
                if trial.phase == "quality"
                else {}
            )
            assigned_jobs = {}
            jobs = {}
            deferred_shadows = set()
            shadow_jobs = {}
            incumbent = rsi.ResearchStrategy.decode(trial.incumbent)
            challenger = rsi.ResearchStrategy.decode(trial.challenger)
            media_only = (
                incumbent.use_attached_media != challenger.use_attached_media
                and replace(incumbent, use_attached_media=challenger.use_attached_media)
                == challenger
            )
            image_query_only = (
                incumbent.image_query != challenger.image_query
                and replace(incumbent, image_query=challenger.image_query) == challenger
            )
            suggestions_only = (
                incumbent.use_request_suggestions != challenger.use_request_suggestions
                and replace(
                    incumbent,
                    use_request_suggestions=challenger.use_request_suggestions,
                )
                == challenger
            )
            reader_query_only = (
                incumbent.reader_query != challenger.reader_query
                and replace(incumbent, reader_query=challenger.reader_query) == challenger
            )
            for post_id, post in candidates.items():
                eligible = (not (media_only or image_query_only) or bool(attached_images(post))) and (
                    not (suggestions_only or reader_query_only) or bool(reader_suggestions(post))
                )
                tested = db.execute(
                    "SELECT 1 FROM pairs WHERE model=? AND post=?",
                    (args.model, post_id),
                ).fetchone()
                paired = (
                    eligible
                    and trial.phase in {"screen", "confirm"}
                    and slots > 0
                    and not tested
                )
                if paired:
                    slots -= 1
                arm = (
                    quality.choose_arm(trial.generation, mode, post_id)
                    if cohorts and eligible
                    else None
                )
                if arm and cohorts[arm]["reserved"] < quality.TARGET:
                    # Reserve one potential submission per job. Refill unused slots next page.
                    cohorts[arm]["reserved"] += 1
                    job = pool.submit(
                        assigned_process, post, args.log, trial, mode, arm, corpus, assess_draft=assess_draft
                    )
                    assigned_jobs[job] = arm
                elif trial.phase == replay_recheck.PHASE:
                    job = pool.submit(fresh_qualification_research, post, args.log, trial.incumbent, replay_recheck.PHASE)
                elif trial.phase == research_trait.PHASE:
                    arm, hashes, _ = research_cases[post_id]
                    links = (
                        research_plan.links_for(db, trial.model, post_id)
                        if research_name
                        else ()
                    )
                    job = pool.submit(research_assigned_trait, post, args.log, trial, arm, hashes,research_name,links)
                elif trial.phase == score_retry.PHASE:
                    band, hashes = db.execute("SELECT band,prior_hashes FROM score_retry_cases WHERE model=? AND post=?",
                                              (args.model, post_id)).fetchone()
                    job = pool.submit(research_score_stratum, post, args.log, band, json.loads(hashes))
                elif trial.phase == author_context.PHASE:
                    served, accounts, retry = db.execute(
                        "SELECT served,labels,served_outcome='error' FROM author_context_trials WHERE model=? AND post=?",
                        (args.model, post_id),
                    ).fetchone()
                    job = pool.submit(author_context.compare, post, args.log, served, accounts, retry, assess)
                elif trial.phase in {revision_pilot.PHASE, revision_sources.PHASE}:
                    arm, previous = db.execute(
                        "SELECT arm,draft FROM revision_pilot WHERE model=? AND trait=? AND post=?",
                        (trial.model, trial.incumbent, post_id),
                    ).fetchone()
                    hashes = ()
                    if trial.phase == revision_sources.PHASE:
                        hashes = json.loads(db.execute(
                            "SELECT known_hashes FROM revision_source_inputs WHERE model=? AND post=?",
                            (trial.model,post_id),
                        ).fetchone()[0])
                    job = pool.submit(pilot_revision, post, args.log, trial.incumbent, arm, previous, hashes)
                elif trial.phase == evidence_retry.PHASE:
                    previous = db.execute(
                        "SELECT draft FROM evidence_retries WHERE post=?", (post_id,)
                    ).fetchone()[0]
                    job = pool.submit(
                        research_failed_evidence, post, args.log, previous
                    )
                elif corpus is None:
                    if mode == "public" and paired:
                        deferred_shadows.add(post_id)
                        paired = False
                    job = pool.submit(process, post, args.log, trial, paired, mode, assess_draft=assess_draft)
                else:
                    job = pool.submit(
                        process_local, post, args.log, trial, paired, mode, corpus
                    )
                jobs[job] = post
            for job in as_completed(jobs):
                post = jobs[job]
                result = job.result()
                needs_shadow = post.post.post_id in deferred_shadows
                public_window = remember(
                    db,
                    mode,
                    post,
                    trial,
                    result,
                    work_key,
                    assigned_jobs.get(job),
                    learn,
                    shadow_pending=needs_shadow,
                    precheck_pilot=pilot_enabled,
                    quality_image_retry=getattr(args, "public_quality_image_retry", False),
                )
                record(
                    args.log,
                    event="decision",
                    mode=mode,
                    post_id=post.post.post_id,
                    incumbent=result[0].outcome,
                    challenger=result[1].outcome if result[1] else None,
                    outcome=result[3].outcome,
                    generation=trial.generation,
                )
                flush(db, args.log, mode)
                if needs_shadow:
                    shadow_job = pool.submit(
                        assess_draft, post, args.log, trial.challenger, mode="public"
                    )
                    shadow_jobs[shadow_job] = (post, result, public_window)
            for job in as_completed(shadow_jobs):
                post, result, public_window = shadow_jobs[job]
                try:
                    shadow = job.result()
                except Exception as exc:  # noqa: BLE001 -- isolate a failed research job from public writes
                    record(
                        args.log, event="public_shadow_error", generation=trial.generation,
                        post_id=post.post.post_id, error=type(exc).__name__,
                    )
                    shadow = Draft("error")
                finish_public_shadow(db, trial, post, result, shadow, public_window, learn)
                record(
                    args.log, event="public_shadow_result", mode="public",
                    post_id=post.post.post_id, generation=trial.generation,
                    incumbent=result[0].outcome, challenger=shadow.outcome,
                )
        decision = (
            rsi.advance(db, trial) if trial.phase in {"screen", "confirm"} else None
        )
        if decision:
            record(args.log, event="rsi_decision", **decision)
        if learn:
            try:
                groups = rsi_feedback.diagnose(db, args.model, mode)
            except Exception as exc:  # noqa: BLE001 -- retry diagnosis separately from feed processing
                record(args.log, event="diagnosis_deferred", error=type(exc).__name__)
            else:
                record(args.log, event="feedback_diagnosis", mode=mode, groups=groups)
    if mode == "test":
        band_enabled = (getattr(args, "test_qualify_score_band", False) or getattr(args, "test_fresh_score_band", False)) and not args.public_corpus and time.time() < END
        spare_jobs = min(args.workers, args.posts - len(candidates))
        if band_enabled and getattr(args, "test_fresh_score_band", False) and spare_jobs > 0:
            remainder = [post for post in posts if post.post.post_id not in candidates]
            qualification_gate.research_fresh(db, args.model, remainder, args.log, assess, spare_jobs)
        if band_enabled:
            for _ in range(min(args.workers, args.posts)):
                queued = qualification_gate.step(db, args.model, posts, args.log)
                if queued:
                    flush(db, args.log, "test")
                    save(db, "sync_after_test", 0)
                    break
                if not qualification_gate.select(db, args.model, posts):
                    break
        if not repeat_page:
            save(db, "cursor", cursor)
        if getattr(args, "test_page_size", None):
            record(
                args.log,
                event="test_page",
                returned=len(posts),
                available=available,
                processed=len(candidates),
                repeat_page=repeat_page,
                following=bool(cursor),
            )
    reader_allocation = None
    reader_query = getattr(args, "public_reader_query_retry", False)
    recheck_shadows = getattr(args, "public_shadow_recheck", False)
    if (mode == "public" and not args.public_corpus and time.time() < END
            and (not dynamic or public_quota.refresh(db, args.log, time.time()) > 0)):
        spare = args.posts - len(candidates)
        quality_images = getattr(args, "public_quality_image_retry", False)
        if quality_images or recheck_shadows or reader_query or getattr(args, "public_evidence_retry", False):
            spare -= public_evidence_retry.run(
                db, args.model, posts, min(args.workers, spare), args.log, assess_draft, flush, START, END,
                reader_query=reader_query, recheck_shadows=recheck_shadows, quality_images=quality_images,
                learn=getattr(args, "learn_from_feedback", False),
            )
        reserved = getattr(args, "public_revision_inputs", {})
        if reserved and spare > 0 and time.time() < END:
            spare -= recheck_public_revision(db, args, posts, assess_draft=assess_draft)
        trait = getattr(args, "public_revision_criterion", None)
        if trait and time.time() < END:
            now = time.time()
            public_revision_trial.enroll(db, args.model, trait, now, reserved)
            if spare > 0:
                cases = public_revision_trial.pending(db, args.model, trait, now)
                spare -= run_public_revision(db, args, posts, cases, public_revision_trial.PHASE, assess_draft=assess_draft)
        if spare > 0 and getattr(args, "image_query_cases", None) and time.time() < END:
            spare -= recheck_image_query(db, args, posts, assess_draft)
        if spare > 0 and quality_images and time.time() < END:
            spare -= recheck_image_query(db, args, posts, assess_draft, legacy_citation=True)
        if spare > 0 and getattr(args, "public_scope_publisher", None) and time.time() < END:
            spare -= run_scope_revision(db, args, posts)
        if post_priority and time.time() < END:
            if getattr(args, "public_reader_priority", False) and getattr(args, "public_type_fit", None):
                reader_allocation = {"spare": spare, "route": "no_spare_capacity" if spare <= 0 else "closed"}
            if spare > 0:
                public_post_priority.assess_pending(db, args.model, time.time(), args.log)
                spare -= run_priority_search(db, args, posts, assess_draft, audit=reader_allocation)
        if spare > 0 and getattr(args, "public_source_review", False):
            spare -= run_source_review(db, args, posts, assess_draft)
        if pilot_enabled and spare > 0 and time.time() < START:
            reviewed = public_precheck_pilot.step(db, args.model, posts, args.log, getattr(args, "public_scope_publisher", ()) or (), START)
            if reviewed:
                spare -= reviewed
                flush(db, args.log, "public")
        if getattr(args, "public_quota_fill", False) and not dynamic and spare > 0:
            spare -= public_quota.step(db, args, posts, assess_draft, remember, flush, END, spare,
                                       next_page=cursor)
        if shadow_enabled and spare > 0 and available == len(candidates):
            job = args.record_shadow_job
            if job is not None and job.done():
                try:
                    job.result()
                except Exception as exc:  # noqa: BLE001 -- a shadow failure is independent of publishing
                    record(args.log, event="public_record_shadow_worker_error", error=type(exc).__name__)
                args.record_shadow_job = None
            if args.record_shadow_job is None and public_record_shadow.due(db):
                args.record_shadow_job = args.record_shadow_pool.submit(public_record_shadow.run_one, args.db, args.log)
    if path := getattr(args, "skill_memory", None):
        try:
            rsi_feedback.write_skill_memory(
                path,
                db,
                args.model,
                rsi.report(db),
                mode,
                setting(db, "feedback_" + mode, {}),
            )
        except OSError as exc:
            record(args.log, event="skill_memory_error", error=type(exc).__name__)
    if mode == "public":
        record(args.log, event="public_page", returned=returned, eligible=available,
               selected=len(candidates), deferred=available-len(candidates),
               **({"reader_allocation": reader_allocation} if reader_allocation is not None else {}))
        reconcile_last_test_receipts(db, args.log)
        more_research = dynamic and (searched or candidates)
        delay = 5 if more_research or available > len(candidates) else 30
        if getattr(args, "public_quota_fill", False):
            release = setting(db, "public_quota_snapshot", {}).get("estimated_release")
            if release is not None:
                until_check = release + 1 - time.time()
                if 0 < until_check < delay:
                    return until_check
        return delay
    if repeat_page:
        return 5
    return (5 if candidates else 30) if cursor else 90


def _public_feed(db, args):
    """Fetch one bounded snapshot, deduplicated across pages and the shared account."""
    visible, cursors, cursor = {}, set(), None
    horizon = public_quota.post_age_limit(db)
    stale_pages = 0
    for page_count in range(1, 13):
        page, cursor = get_public_page(args.public_page_size or 100, cursor)
        now = time.time()
        stale_pages = 0 if any(rising_posts.fresh(p, now, horizon) and p.post.post_id not in visible
                               for p in page) else stale_pages + 1
        visible.update((p.post.post_id, p) for p in page)
        if not cursor or cursor in cursors or (page_count >= 4 and stale_pages >= 2):
            break
        cursors.add(cursor)
    written = _account_posts()
    now = time.time()
    fresh = [p for p in visible.values() if rising_posts.fresh(p, now, horizon)]
    posts = [p for p in fresh if p.post.post_id not in written]
    rising_posts.observe(db, posts, now)
    capture_public_head(db, posts, now)
    record(args.log, event="public_session_feed", pages=page_count, unique=len(visible), fresh=len(fresh),
           already_written=len(fresh) - len(posts), available=len(posts))
    return posts


def reconcile_post_limit(db, log):
    """Scope a legacy local cooldown to its post only when its exact rejection is on record."""
    until = setting(db, "submit_after_public", 0)
    if not until or not log.is_file():
        return
    error = next((e for e in reversed(list(read_events(log))) if e.get("event") == "submission_error"
                  and e.get("mode") == "public" and e.get("retry_scope") == "account"), None)
    if not (error and error.get("http_status") == 403 and error.get("retry_at") == until
            and error.get("server_wait") is False and not error.get("problem_type")
            and error.get("provider_codes") == [] and error.get("provider_messages") == ["Forbidden", POST_FULL]):
        return
    with db:
        changed = db.execute("""UPDATE submissions SET stage='rejected',body=NULL,withheld_reason='post_full'
            WHERE mode='public' AND post=? AND stage='ready' AND retry_at=? AND note_id IS NULL
            AND send_attempted=1""", (error.get("post_id"), until)).rowcount
        if changed:
            db.execute("DELETE FROM state WHERE key='submit_after_public' AND value=?", (json.dumps(until),))
    if changed:
        record(log, event="public_post_full_reconciled", count=changed)


def _ineligible_since(log, offset):
    """Only an explicit X eligibility rejection ends research on a post for this session."""
    blocked = set()
    if not log.is_file():
        return blocked
    with log.open("rb") as stream:
        stream.seek(offset)
        for line in stream:
            if b"IneligibleEvaluationError" not in line:
                continue
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if (isinstance(event, dict) and event.get("event") == "evaluation_error"
                    and event.get("reason") == "IneligibleEvaluationError" and event.get("post_id")):
                blocked.add(str(event["post_id"]))
    return blocked


def run_public_session(db, args):
    """One public-only run. A later quota release must not extend its initial allowance."""
    save(db, "public_session_limit", 0)
    if not START <= time.time() < END:
        record(args.log, event="public_session_end", reason="outside_competition")
        return
    if _public_counts(db)[1]:
        sync(db, args.log, "public")
    reconcile_post_limit(db, args.log)
    baseline, pending = _public_counts(db)
    if pending or time.time() < setting(db, "submit_after_public", 0):
        record(args.log, event="public_session_end", reason="unconfirmed" if pending else "cooldown")
        return
    available = public_quota.refresh(db, args.log, time.time(), reason="session_start")
    initial = min(available, getattr(args, "public_session_cap", None) or available)
    record(args.log, event="public_session_start", allowance=initial, available=available)
    if not initial:
        reason = "quota_unavailable" if setting(db, "public_quota_snapshot", {}).get("error") else "no_capacity"
        record(args.log, event="public_session_end", confirmed=0, reason=reason)
        return
    if not rsi.latest_trial(db, args.model, "public"):
        rsi.policy(db, args.model, mode="public")
    save(db, "public_session_limit", baseline + initial)
    reason = "pass_limit"
    feed_at = growth_due = None
    ineligible = set()
    try:
        watch = (os.getenv("NOTE_WATCH_QUOTA") == "1" and os.getenv("NOTE_RANKED_ONCE") == "1"
                 and getattr(args, "public_expand_review", False) and initial > 0)
        number = 0
        while watch or number < 20:
            number += 1
            now = time.time()
            if now >= END or now < setting(db, "submit_after_public", 0):
                reason = "closed_or_cooldown"
                break
            available = initial if number == 1 else public_quota.refresh(db, args.log, now, reason="session_check")
            if not available:
                reason = "quota_unavailable" if setting(db, "public_quota_snapshot", {}).get("error") else "no_capacity"
                break
            confirmed, pending = _public_counts(db)
            budget = min(available, baseline + initial - confirmed)
            if pending or budget <= 0:
                reason = "unconfirmed" if pending else "allowance_used"
                break
            refresh_interval = 95 if getattr(args, "public_expand_review", False) else 120
            if feed_at is None or now - feed_at >= refresh_interval or (growth_due and now >= growth_due):
                posts = _public_feed(db, args)
                feed_at = time.time()
                if number == 1 and not getattr(args, "public_expand_review", False):
                    growth_due = public_quota.next_growth_sample(db, posts, feed_at, public_quota.post_age_limit(db))
                elif growth_due and feed_at >= growth_due:
                    growth_due = None
            stats = {}
            args.quota_batch_slots = budget
            posts = [p for p in posts if p.post.post_id not in ineligible]
            offset = args.log.stat().st_size if args.log.is_file() else 0
            done = public_quota.step(db, args, posts, assess, remember, flush, END, budget,
                                     second_pass_stats=stats)
            ineligible.update(_ineligible_since(args.log, offset))
            # Include deferred drafts still in the eligible feed. They require the same fresh panel.
            for item in (() if writer_session.current.get() else posts):
                pid = item.post.post_id
                if pid in ineligible:
                    continue
                row = next_ready_draft(db, "public", time.time(), selected_post=pid)
                if row:
                    flush(db, args.log, "public", selected_post=pid)
                    if getattr(args, "public_expand_review", False) and row["arm"] == public_quota.ARM and os.getenv("NOTE_RANKED_ONCE") != "1":
                        public_quota.repair_deferred(db, args, item, row, assess, flush, END)
            confirmed, pending = _public_counts(db)
            record(args.log, event="public_session_pass", number=number, studied=done,
                   confirmed=confirmed - baseline, pending=pending, second_pass=stats)
            if pending or confirmed >= baseline + initial:
                reason = "unconfirmed" if pending else "allowance_used"
                break
            if not (done or stats.get("remaining") or stats.get("unprobed") or stats.get("more_abstentions")):
                if growth_due and growth_due < END and number < 20:
                    wait = max(0, growth_due - time.time())
                    record(args.log, event="public_growth_wait", seconds=round(wait, 1))
                    time.sleep(wait)
                    feed_at = growth_due = None
                    continue
                if watch:
                    delay = min(300, max(0, END - time.time()))
                    record(args.log, event="public_feed_wait", seconds=delay, remaining=budget)
                    time.sleep(delay)
                    feed_at = growth_due = None
                    continue
                reason = "pool_exhausted"
                break
    except writer_session.AuditStop:
        reason = "inspect_receipt"
    except Exception:
        reason = "error"
        raise
    finally:
        save(db, "public_session_limit", 0)
        final = public_quota.refresh(db, args.log, time.time(), reason="session_end")
        count, pending = _public_counts(db)
        snapshot = setting(db, "public_quota_snapshot", {})
        record(args.log, event="public_session_end", confirmed=count - baseline, pending=pending,
               reason=reason, remaining=snapshot.get("remaining_quota"), available=final,
               quota_error=snapshot.get("error"))


def run(args):
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with args.db.with_suffix(".lock").open("a") as lock, ThreadPoolExecutor(max_workers=1) as shadow_pool, ExitStack() as services:
        args.public_type_fit = None
        args.type_shadow_job = None
        if (fit_path := getattr(args, "public_type_study", None)) and args.publish_when_admitted and not args.public_corpus:
            try:
                args.public_type_fit = public_type_shadow.load_fit(fit_path, args.model)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                record(args.log, event="public_type_study_unavailable", error=type(exc).__name__)
        args.record_shadow_pool = shadow_pool
        args.record_shadow_job = None
        try:
            writer_lock.acquire(lock)
            if getattr(args, "public_multi_agent", False) and lock.name != str(args.db.parent / "single.lock"):
                writer_lock.acquire(services.enter_context((args.db.parent / "single.lock").open("a")))
        except BlockingIOError:
            raise SystemExit("Another competition writer already owns this database")
        db = rsi.connect(args.db)
        services.callback(db.close)
        initialize(db)
        save(db, "public_multi_agent", getattr(args, "public_multi_agent", False))
        save(db, "public_expand_review", getattr(args, "public_expand_review", False))
        save(db, "public_max_post_age_hours", getattr(args, "public_max_post_age_hours", None))
        save(db, "quota_driven_public", getattr(args, "public_quota_fill", False))
        save(db, "public_research_on_quota", getattr(args, "public_research_on_quota", False))
        configured_hosts = list(getattr(args, "public_scope_publisher", None) or []) + list(
            getattr(args, "public_review_publisher", None) or [])
        save(db, "public_review_publisher_hosts", list(dict.fromkeys(configured_hosts)))
        save(db, "public_ready_vote_fit", args.public_type_fit[:2]
             if args.public_type_fit and getattr(args, "public_reader_priority", False) else None)
        if getattr(args, "public_near_zero_pilot", False) and args.publish_when_admitted and not args.public_corpus:
            with db:
                db.execute("INSERT OR IGNORE INTO state VALUES(?,?)", (public_precheck_pilot.ARM, str(time.time())))
        if (args.public_type_fit and getattr(args, "public_reader_priority", False)) or getattr(args, "public_fresh_reach", False):
            public_post_priority.restore_first_outcomes(db, args.model, time.time(), args.log)
        if getattr(args, "public_source_review", False) and args.publish_when_admitted and not args.public_corpus:
            public_source_review.activate(db, args.model, time.time())
        args.public_revision_criterion = None
        if args.publish_when_admitted and not args.public_corpus and (study := getattr(args, "public_revision_study", None)):
            from replay_public_revisions import frozen_public_trait

            try:
                trait = frozen_public_trait(study, args.model)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                record(args.log, event="public_revision_trial_unavailable", error=type(exc).__name__)
            else:
                public_revision_trial.activate(db, args.model, trait, time.time())
                args.public_revision_criterion = trait
        args.image_query_cases = {}
        for path in getattr(args, "public_image_query_replay", ()):
            try:
                args.image_query_cases.update(public_image_query.inputs(db, args.model, path))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                record(args.log, event="image_query_replay_unavailable", error=type(exc).__name__)
        args.public_revision_inputs = {}
        if args.publish_when_admitted and not args.public_corpus and (path := getattr(args,"public_trait_replay",None)):
            try:
                args.public_revision_inputs = replay_recheck.public_revision_inputs(db,args.model,path)
                record(args.log,event="public_revision_recheck_inputs",matched=len(args.public_revision_inputs))
            except (OSError,ValueError,KeyError,TypeError) as exc:
                record(args.log,event="public_revision_recheck_unavailable",error=type(exc).__name__)
        if args.learn_from_feedback:
            restore_qualification_history(db, args.log)
            evidence_retry.import_logs(db, getattr(args, "evidence_history", []))
        args.research_plans = []
        if not (args.publish_when_admitted and setting(db, "admitted", False)):
            if paths := getattr(args, "test_revision_pilot", None):
                args.revision_pilot = revision_pilot.from_replays(
                    paths, args.model, getattr(args, "evidence_history", [])
                )
            if paths := getattr(args, "test_trait_replays", None):
                try:
                    research_trait.freeze(db, args.model, paths, args.log)
                    if getattr(args, "recover_test_replay_positives", False):
                        replay_recheck.register(db, args.model, paths)
                except (OSError, ValueError, KeyError) as error:
                    record(args.log, event="research_trait_setup_deferred", error=type(error).__name__)
                    args.test_trait_replays = None
            for path in getattr(args, "test_research_plan", []):
                try:
                    args.research_plans.append(
                        research_plan.register(db, args.model, path, args.log)
                    )
                except (OSError, KeyError, TypeError, ValueError) as error:
                    record(
                        args.log,
                        event="research_plan_setup_deferred",
                        error=type(error).__name__,
                    )
            if audit := getattr(args, "test_score_retry", None):
                args.score_retry = score_retry.load(db, args.model, audit, args.log)
            if getattr(args, "test_revision_sources", False):
                revision_sources.freeze(db, args.model, args.log, getattr(args, "evidence_history", []),
                                        getattr(args, "revision_pilot", None))
            if (getattr(args, "test_qualify_score_band", False) or getattr(args, "test_fresh_score_band", False)) and not args.public_corpus:
                qualification_gate.freeze(db, args.model, getattr(args, "evidence_history", []))
                if getattr(args, "test_fresh_score_band", False):
                    qualification_gate.freeze_fresh(db,args.model,args.log)
        os.environ["NOTE_MODEL_NAME"] = args.model
        if not args.public_corpus and not model_api_key():
            raise SystemExit("Model credential missing")
        if problem := check_xurl_ready():
            raise SystemExit(problem)
        if args.publish_when_admitted and getattr(args, "public_fresh_reach", False):
            services.enter_context(public_reach_monitor.monitor(args.db, args.log, http_status))
        record(
            args.log,
            event="started",
            model=args.model,
            public_multi_agent=getattr(args, "public_multi_agent", False),
            public_expand_review=getattr(args, "public_expand_review", False),
            live_enabled=args.publish_when_admitted,
            public_revision_criterion=args.public_revision_criterion,
            public_evidence_retry=getattr(args,"public_evidence_retry",False),
            public_reader_query_retry=getattr(args,"public_reader_query_retry",False),
            public_quality_image_retry=getattr(args,"public_quality_image_retry",False),
            public_scope_publishers=getattr(args, "public_scope_publisher", None),
            public_type_fit=args.public_type_fit[0] if args.public_type_fit else None,
            public_post_priority=getattr(args, "public_post_priority", False),
            public_priority_tiebreak=getattr(args, "public_priority_tiebreak", False),
            public_quote_priority=getattr(args, "public_quote_priority", False),
            public_reader_priority=bool(args.public_type_fit and getattr(args, "public_reader_priority", False)),
            public_source_review=getattr(args, "public_source_review", False),
            public_fresh_reach=getattr(args, "public_fresh_reach", False),
            public_max_post_age_hours=getattr(args, "public_max_post_age_hours", None),
            public_near_zero_pilot=getattr(args, "public_near_zero_pilot", False),
            public_shadow_recheck=getattr(args,"public_shadow_recheck",False),
            public_record_shadow=getattr(args,"public_record_shadow",False),
            image_query_recheck_candidates=len(args.image_query_cases),
            test_qualify_score_band=getattr(args, "test_qualify_score_band", False),
            test_fresh_score_band=getattr(args, "test_fresh_score_band", False),
            test_revision_sources=getattr(args, "test_revision_sources", False),
            public_scan_entries=getattr(args, "public_page_size", None) or args.posts,
            batch_research_limit=args.posts,
            test_author_context=getattr(args, "test_author_context", False),
            test_research_plans=args.research_plans,
            test_trait_research=bool(getattr(args, "test_trait_replays", None)),
            test_score_retry=getattr(getattr(args, "score_retry", None), "threshold", None),
            test_revision_pilot=getattr(
                getattr(args, "revision_pilot", None), "trait", None
            ),
            compare_media=args.compare_media,
            compare_research=args.compare_research,
            learn_from_feedback=args.learn_from_feedback,
        )
        if getattr(args, "public_multi_agent", False):
            return run_public_session(db, args)
        delay = 15
        finish = RATINGS_END if args.publish_when_admitted else END
        while time.time() < finish:
            try:
                if time.time() >= END:
                    if not setting(db, "admitted", False):
                        break
                    sync(db, args.log, "public")
                    wait = 3600
                else:
                    wait = batch(db, args)
                delay = 15
            except Exception as exc:  # noqa: BLE001 -- preserve durable state and retry a failed batch
                record(
                    args.log,
                    event="batch_error",
                    error=type(exc).__name__,
                    http_status=http_status(exc),
                )
                delay = min(900, delay * 2)
                wait = delay
            if args.once:
                break
            time.sleep(min(wait, max(0, finish - time.time())))


if __name__ == "__main__":
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--model")
    backend.add_argument(
        "--public-corpus",
        action="store_true",
        help="Use local matching against public Full Fact reviews",
    )
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    parser.add_argument(
        "--posts", type=int, default=12, choices=range(1, 101), metavar="1..100"
    )
    parser.add_argument(
        "--public-page-size", type=int, choices=range(1, 101), metavar="1..100",
        help="Scan this many public feed entries for new eligible posts. Research at most --posts per batch.",
    )
    parser.add_argument(
        "--test-page-size",
        type=int,
        choices=range(1, 101),
        metavar="1..100",
        help="Fetch this many test-feed posts per page. Research at most --posts per batch.",
    )
    parser.add_argument("--public-max-post-age-hours", type=int, choices=range(1, 97), metavar="1..96",
                        help="Public horizon. Default 48h for multi-agent sessions and 24h otherwise.")
    parser.add_argument("--public-session-cap", type=int, choices=range(1, 66), metavar="1..65",
                        help="Limit confirmed submissions in this multi-agent session, even if X allows more.")
    parser.add_argument("--public-expand-review", action="store_true",
                        help="Use reach and precheck for priority, retaining primary evidence and independent approval.")
    parser.add_argument("--public-quota-model",
                        help="Model for quota candidate ranking, source research and both evidence checks.")
    parser.add_argument("--public-research-on-quota", action="store_true",
                        help="Observe arrivals while full. Rank and research the current feed after X confirms capacity.")
    parser.add_argument("--public-quota-fill", action="store_true",
                        help="Use available writing quota for an additional ranked search on currently listed posts.")
    parser.add_argument("--public-multi-agent", action="store_true",
                        help="One automatic public-only session with independent reviews, capped at initial X quota.")
    parser.add_argument(
        "--workers", type=int, default=4, choices=range(1, 17), metavar="1..16"
    )
    parser.add_argument(
        "--compare-media",
        action="store_true",
        help="Trial X image inputs with a vision-capable backend",
    )
    parser.add_argument(
        "--compare-research",
        action="store_true",
        help="Trial a verified source record before composition",
    )
    parser.add_argument("--public-review-publisher", action="append", metavar="HOST",
                        help="Read this publisher directly for the final public citation review.")
    parser.add_argument("--public-scope-publisher", action="append", metavar="HOST",
                        help="Test deleting an unsupported opening on withheld retries using directly retrieved cited X posts and these HTTPS publisher hosts.")
    parser.add_argument("--public-type-study", type=Path, help="Record frozen claim-type forecasts on new public posts in shadow.")
    parser.add_argument("--public-source-review", action="store_true",
                        help="Use spare capacity to compare original-only and expanded citations on timely rejected drafts.")
    parser.add_argument("--public-near-zero-pilot", action="store_true",
                        help="Before scoring, compare up to three citation-reverified near-zero drafts with usual service. Retain formal precheck text privately for exact comparisons.")
    parser.add_argument("--public-fresh-reach", action="store_true",
                        help="Prioritize equal-evidence fresh high-reach posts and test an additional search on unresolved cases.")
    parser.add_argument("--public-reader-priority", action="store_true",
                        help="Compare historical reader scores with arrival order when they favor different posts for one spare search. Requires --public-type-study.")
    parser.add_argument("--public-quote-priority", action="store_true",
                        help="Compare original-only and quote-aware selection for one spare research slot on two unresolved quote posts.")
    parser.add_argument("--public-priority-tiebreak", action="store_true",
                        help="Enable post priority and compare two-order tie breaking with FIFO on spare searches.")
    parser.add_argument("--public-post-priority", action="store_true",
                        help="Compare evidence-based and first-seen selection for formal research slots.")
    parser.add_argument("--public-evidence-retry", action="store_true",
                        help="Compare fresh searches on still-eligible public posts whose serving attempt lacked evidence.")
    parser.add_argument("--public-quality-image-retry", action="store_true",
                        help="Enable evidence retries and compare text and image query planning on new completed quality assignments with an unresolved evidence gap.")
    parser.add_argument("--public-reader-query-retry", action="store_true",
                        help="Enable public evidence retries and compare query planning with and without reader clues on eligible arrivals.")
    parser.add_argument("--public-shadow-recheck", action="store_true",
                        help="Enable public evidence retries and independently rerun an X-positive challenger after unsuccessful serving research.")
    parser.add_argument("--public-revision-study", type=Path,
                        help="Compare a frozen writing criterion with standard rewrites on unsubmitted formal posts.")
    parser.add_argument("--public-image-query-replay", type=Path, action="append", default=[],
                        help="Recheck young dual-positive posts from a completed image query study using fresh research.")
    parser.add_argument("--public-record-shadow", action="store_true",
                        help="Compare independent verification of the same public draft with and without cited X records.")
    parser.add_argument("--public-trait-replay", type=Path,
                        help="Recheck young guided positives from a completed public revision replay on the live feed.")
    parser.add_argument("--publish-when-admitted", action="store_true")
    parser.add_argument("--recover-test-replay-positives", action="store_true",
                        help="Re-research unsubmitted X-positive cases from completed --test-trait-replays when visible in the test feed.")
    parser.add_argument("--test-research-plan",type=Path,action="append",default=[],help="Run preassigned research comparisons on idle qualification pages")
    parser.add_argument("--test-trait-replays", type=Path, nargs=2, metavar=("DISCOVERY","HOLDOUT"),
                        help="Use a frozen, disjoint cohort to collect official qualification grades for a research instruction.")
    parser.add_argument("--test-score-retry", type=Path, metavar="AUDIT",
                        help="Compare fresh research on historical first-score strata using a retry_yield audit.")
    parser.add_argument("--test-author-context", action="store_true",
                        help="Compare research with and without account attribution on idle test pages.")
    parser.add_argument("--test-fresh-score-band", action="store_true",
                        help="Independently research a disjoint near-cutoff cohort with unused qualification batch capacity, sharing the three-submission calibration cap.")
    parser.add_argument("--test-qualify-score-band", action="store_true",
                        help="Collect up to three sequential official test grades near the X precheck cutoff before 50 submissions.")
    parser.add_argument("--test-revision-sources", action="store_true",
                        help="Compare original-only citations with expanded citation search on archived test drafts.")
    parser.add_argument(
        "--test-revision-pilot",
        type=Path,
        nargs=2,
        metavar=("DISCOVERY", "CONFIRMATION"),
        help="Compare learned and standard rewrites of completed test posts on idle pages",
    )
    parser.add_argument(
        "--evidence-history",
        type=Path,
        action="append",
        default=[],
        help="Import drafts rejected by evidence verification from a previous qualification log",
    )
    parser.add_argument(
        "--learn-from-feedback",
        action="store_true",
        help="Design trials using official results and bounded examples from the configured backend's runs",
    )
    parser.add_argument(
        "--skill-memory",
        type=Path,
        help="Refresh the local RSI skill's generated feedback reference",
    )
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--writer-helpers", action="store_true",
                        help="Require a fresh ranked approval, language checks and a matching X receipt per send.")
    parser.add_argument("--public-source-rediscovery", action="store_true",
                        help="One independent news search per unresolved post during research cooldown.")
    parser.add_argument("--public-web-recovery", action="store_true",
                        help="Try one web search when independent news discovery opened no article.")
    parser.add_argument("--personal-feed-language", help="Non-contest accounts only. Use all or a two-letter code.")
    parser.add_argument("--personal-sources", type=Path, help="Personal feed only. Optional JSON of source leads.")
    os.umask(0o077)
    args = parser.parse_args()
    if args.public_expand_review and not (args.public_multi_agent and args.public_session_cap):
        parser.error("--public-expand-review requires --public-multi-agent and --public-session-cap")
    if args.public_max_post_age_hours is None:
        args.public_max_post_age_hours = 48 if args.public_multi_agent else 24
    if args.public_max_post_age_hours > 48 and not args.public_expand_review:
        parser.error("A window over 48h requires --public-expand-review")
    if args.public_multi_agent and (not args.public_research_on_quota or args.public_corpus):
        parser.error("--public-multi-agent requires --public-research-on-quota and --model")
    if (args.public_session_cap or args.public_max_post_age_hours > 36) and not args.public_multi_agent:
        parser.error("A per-session cap or a window over 36h requires --public-multi-agent")
    if args.public_research_on_quota and not (args.publish_when_admitted and args.public_quota_fill):
        parser.error("--public-research-on-quota requires --publish-when-admitted and --public-quota-fill")
    if args.public_reader_priority and not args.public_type_study:
        parser.error("--public-reader-priority requires --public-type-study")
    args.public_post_priority |= args.public_priority_tiebreak or args.public_quote_priority or args.public_reader_priority or args.public_fresh_reach
    if args.public_corpus:
        args.model = "fullfact-local-v1"
    if args.personal_sources and not args.personal_feed_language:
        parser.error("--personal-sources requires --personal-feed-language")
    if args.personal_feed_language is not None and not args.writer_helpers:
        parser.error("--personal-feed-language requires --writer-helpers")
    if args.public_web_recovery and not args.public_source_rediscovery:
        parser.error("--public-web-recovery requires --public-source-rediscovery")
    if args.public_source_rediscovery and (not args.writer_helpers or not args.public_multi_agent
                                          or os.getenv("NOTE_SCORE_RETRY", "1") != "1"):
        parser.error("--public-source-rediscovery requires --writer-helpers, --public-multi-agent and NOTE_SCORE_RETRY=1")
    if args.writer_helpers:
        if not args.public_expand_review:
            parser.error("--writer-helpers requires --public-expand-review")
        with writer_session.activate(personal_language=args.personal_feed_language, sources=args.personal_sources):
            run(args)
    else:
        run(args)

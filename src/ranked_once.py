"""Opt-in, one-pass session. No rewrites, debate, or repeated scoring."""
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from hashlib import sha256

import public_quota as q
import public_rank
import quota_selection as selection
import rising_posts
import rsi
from data_models import ProposedMisleadingNote
from draft import Draft, QuotaReview
from iterate import record
from note_writer import reader_value
from note_writer.reader_sources import request_leads
from note_writer.source_records import citation_links, reader_post_batch
from note_writer.write_note import URL_PATTERN


def previews(log, visible):
    path = log.with_name("draft-previews.jsonl")
    if not path.exists():
        return []
    history = {(e.get("post_id"), e.get("draft_hash"), e.get("score"))
               for e in q.read_events(log) if e.get("event") == "draft_attempt"
               and e.get("mode") == "public" and e.get("verified") is True}
    found = {}
    for row in q.read_events(path):
        pid, score, text = row.get("post_id"), row.get("score"), row.get("note_text")
        if pid not in visible or not selection.valid_score(score) or not isinstance(text, str):
            continue
        digest = sha256(text.encode()).hexdigest()
        if digest != row.get("draft_hash") or (pid, digest, score) not in history:
            continue
        note = ProposedMisleadingNote(post_id=pid, note_text=text,
            misleading_tags=row.get("misleading_tags") or ["missing_important_context"])
        found[pid, digest] = Draft("positive" if score > 0 else "nonpositive", note, score, True)
    return sorted(found.values(), key=lambda d: d.score, reverse=True)


def check(post, draft, hosts, model, policy, log=None):
    note = draft.note
    if not selection.scored(draft):
        return None, None, time.monotonic(), 0.0
    if note.post_id != post.post.post_id:
        if log is not None:
            record(log, event="ranked_evidence_review", post_id=note.post_id,
                   passed=False, failure="post_identity_mismatch", priority=0.0)
        return None, None, time.monotonic(), 0.0
    if (not note.trustworthy_sources or not note.misleading_tags or not citation_links(note.note_text)
            or not 0 < len(URL_PATTERN.sub("", note.note_text).strip()) <= 280):
        if log is not None:
            record(log, event="ranked_evidence_review", post_id=note.post_id,
                   passed=False, failure="draft_quality", priority=public_rank.draft_priority(
                       draft.score, len(citation_links(note.note_text)), 0, False,
                       selection.intact(post), False))
        return None, None, time.monotonic(), public_rank.draft_priority(
            draft.score, len(citation_links(note.note_text)), 0, False,
            selection.intact(post), False)
    audit = {}
    route = q.verify_positive(post, note, hosts, model=model, audit=audit, final=True)
    review_priority = public_rank.draft_priority(
        draft.score, len(citation_links(note.note_text)),
        len(set(audit.get("opened_citations", [])) | set(audit.get("direct_records", []))), audit.get("supported") is True,
        selection.intact(post), audit.get("all_citations_checked") is True)
    impact = audit.get("impact")
    relevance = {"background": .2, "later_update_only": .2, "unresolved": .35}.get(impact, 1.)
    qualification = selection.verified_qualification(audit)
    if audit.get("relation") == "documented_limitation":
        relevance *= .9 if qualification else .4
    utility = reader_value.score(audit.get("reader"))
    review_priority = public_rank.combined_priority(review_priority, draft.evidence, relevance,
                                                   audit.get("claim_verdict"), reader_score=utility)
    if log is not None:
        record(log, event="ranked_evidence_review", post_id=note.post_id,
               relation=audit.get("relation"), supported=audit.get("supported"),
               opened=audit.get("all_citations_checked"), scope_failure=audit.get("scope_failure"),
               claims=audit.get("claim_verdict"), impact=impact, priority=review_priority,
               draft_hash=selection.digest(draft), reader_score=utility,
               verified_qualification=qualification, citation_mismatch=audit.get("citation_mismatch"),
               reader={k: audit["reader"][k] for k in reader_value.WEIGHTS} if utility is not None else None)
    if not (route and audit.get("supported") is True and audit.get("all_citations_checked") is True
            and (audit.get("relation") in selection.DIRECT or qualification)):
        return None, route, time.monotonic(), review_priority
    review = QuotaReview(selection.digest(draft), draft.score, route, audit["relation"], "single_pass", policy,
                         verified_qualification=qualification)
    return replace(draft, quota_review=review, all_citations_opened=True), route, time.monotonic(), review_priority


def retryable(log):
    """Retry transient failures once. Never re-open an evidence rejection."""
    latest = {}
    for row in q.read_events(log):
        event, pid = row.get("event"), row.get("post_id")
        if event == "draft_attempt" and row.get("mode") == "public":
            latest[pid] = row.get("outcome") == "error" and row.get("error_stage") in {
                f"Research failed ({name})" for name in ("TemporaryGatewayError", "MalformedReply", "ReadTimeout", "SchemaMismatch", "JSONDecodeError")
            }
        elif event == "ranked_check_error":
            latest[pid] = row.get("error") in {"ReadTimeout", "SchemaMismatch", "JSONDecodeError"}
        elif event == "ranked_check":
            latest[pid] = not row.get("passed")
        elif event in {"submitted", "evaluation_error", "submission_error"}:
            latest[pid] = False
    return {pid for pid, allowed in latest.items() if allowed}


RESEARCH_RETRY_OUTCOMES = {
    "NOT ENOUGH EVIDENCE", "NO NOTE NEEDED", "DRAFT FAILED EVIDENCE CHECK",
    "DRAFT FAILED FORMAT CHECK", "DRAFT FAILED TEXT ENCODING CHECK",
    "DRAFT FAILED CLAIM SCOPE CHECK", "error",
}


def recoverable_candidates(log):
    """Convert research abstentions and recoverable failures into low-priority retry items."""
    latest = {}
    for row in q.read_events(log):
        pid = row.get("post_id")
        if row.get("event") == "draft_attempt" and row.get("mode") == "public":
            latest[pid] = row.get("outcome") in RESEARCH_RETRY_OUTCOMES
        elif row.get("event") in {"submitted", "submission_error", "evaluation_error", "ranked_check"}:
            latest[pid] = False
    return {pid for pid, allowed in latest.items() if pid and allowed}


def retry_weights(log):
    """Prioritize incomplete drafts over unsupported leads, then apparent non-issues."""
    weights = {}
    if not log.is_file():
        return weights
    # Evaluation events lack a mode. Bind them to the matching public
    # attempt before using an explicit X refusal as a retry signal.
    pending = {}
    ineligible = set()
    for row in q.read_events(log):
        pid, event = row.get("post_id"), row.get("event")
        if not pid:
            continue
        if event in ("evaluation", "evaluation_error"):
            pending[pid] = row
            continue
        if event == "draft_attempt":
            evaluation = pending.pop(pid, {})
            if (row.get("mode") == "public" and evaluation.get("mode", "public") == "public"):
                if evaluation.get("event") == "evaluation":
                    ineligible.discard(pid)
                elif evaluation.get("reason") == "IneligibleEvaluationError":
                    ineligible.add(pid)
        if row.get("mode", "public") != "public":
            continue
        if event == "draft_attempt":
            outcome = row.get("outcome")
            base = {"NOT ENOUGH EVIDENCE": .48, "NO NOTE NEEDED": .22,
                    "error": .65, "positive": .94, "nonpositive": .78}.get(outcome, .58)
            evidence = row.get("evidence")
            weights[pid] = (.55 * base + .45 * evidence["strength"]
                            if evidence and outcome != "error" else base)
        elif event == "ranked_candidate_score":
            weights[pid] = row["priority"]
        elif event == "ranked_evidence_review":
            weights[pid] = .5 * weights.get(pid, .6) + .5 * float(row.get("priority") or 0)
        elif event == "submission_error" and row.get("reason") == "post_full":
            weights[pid] = 0.
    # Apply once after scoring so a strong draft cannot erase ineligibility.
    # A later feed can still retry the post. Never relax the live X checks.
    for pid in ineligible.intersection(weights):
        weights[pid] *= .5
    return weights


def retry_links(log, selected):
    """Carry forward only URLs from a hash-matched prior attempt, never its wording or approval."""
    links = {}
    if selected:
        for draft in previews(log, selected):
            links.setdefault(draft.note.post_id, tuple(dict.fromkeys(citation_links(draft.note.note_text)))[:2])
    return links


def research(assess, post, log, policy, model, alternate, reader_posts=(), prior_urls=()):
    from note_writer.paratera import fresh_research
    metrics = {"alternate": True} if alternate else None
    token = fresh_research.set(metrics)
    try:
        return assess(post, log, policy, mode="public", trace_stage="alternate_evidence" if alternate else "ranked_once",
                      research_model=model, verification_model=model,
                      **({"prior_urls": prior_urls} if prior_urls else {}),
                      **({"reader_posts": reader_posts} if reader_posts else {}))
    finally:
        fresh_research.reset(token)
        if alternate:
            record(log, event="alternate_research", post_id=post.post.post_id, **metrics)


def run(db, args, posts, assess, remember, flush, end, serving, budget, horizon, *, pace=None):
    now = time.time()
    db.execute("CREATE TABLE IF NOT EXISTS ranked_once_attempt(post TEXT PRIMARY KEY, checked REAL)")
    attempted = {row[0] for row in db.execute("SELECT post FROM ranked_once_attempt")}
    scored_retry = os.getenv("NOTE_SCORE_RETRY", "1") == "1"
    retries = set()
    if not scored_retry and os.getenv("NOTE_WATCH_QUOTA") == "1":
        db.execute("CREATE TABLE IF NOT EXISTS ranked_once_retry(post TEXT PRIMARY KEY, checked REAL)")
        retried = {row[0] for row in db.execute("SELECT post FROM ranked_once_retry")}
        retries = (attempted - retried) & retryable(args.log)
    revisit = set()
    if not scored_retry and os.getenv("NOTE_RECOVER_EVIDENCE") == "1":
        db.execute("CREATE TABLE IF NOT EXISTS ranked_evidence_retry(post TEXT PRIMARY KEY, checked REAL)")
        # A wider retry pass can revisit earlier abstentions. The selection history
        # still prevents concurrent duplicate work, while a separate round table
        # bounds this recovery pass to one additional attempt per post.
        db.execute("CREATE TABLE IF NOT EXISTS ranked_evidence_retry_wide(post TEXT PRIMARY KEY, checked REAL)")
        wide_done = {row[0] for row in db.execute("SELECT post FROM ranked_evidence_retry_wide")}
        revisit = (attempted - wide_done) & recoverable_candidates(args.log)
    recovery = set()
    if not scored_retry and os.getenv("NOTE_BROAD_NEWS") == "1" and os.getenv("NOTE_RECOVER_EVIDENCE") == "1":
        db.execute("CREATE TABLE IF NOT EXISTS ranked_broad_retry(post TEXT PRIMARY KEY, checked REAL)")
        finished = {row[0] for row in db.execute("SELECT post FROM ranked_broad_retry")}
        unresolved = set()
        for row in q.read_events(args.log):
            if row.get("event") == "alternate_research":
                pid = row.get("post_id")
                if row.get("pages_read") == 0:
                    unresolved.add(pid)
                else:
                    unresolved.discard(pid)
        recovery = ((unresolved & recoverable_candidates(args.log)) | retryable(args.log)) & (attempted - finished)
        revisit.update(recovery & unresolved)
        retries.update(recovery - unresolved)
    weights = {}
    if scored_retry:
        db.execute("CREATE TABLE IF NOT EXISTS ranked_narrow_retry(post TEXT PRIMARY KEY, checked REAL)")
        # Cool down repeats instead of permanently removing a post on the second attempt.
        done = {row[0] for row in db.execute("SELECT post FROM ranked_narrow_retry WHERE checked>?", (now-21600,))}
        weights = retry_weights(args.log)
        revisit = {pid for pid in attempted - done if weights.get(pid, .6) > 0}
    seen = (attempted - retries - revisit) | {row[0] for row in db.execute("SELECT post FROM submissions WHERE mode='public'")}
    # Every unsubmitted, in-quota post remains rankable. Age, lead availability,
    # and missing context lower priority smoothly instead of deleting candidates.
    visible = {p.post.post_id:p for p in posts if p.post.post_id not in seen}
    if not visible:
        return 0
    model = args.public_quota_model or args.model
    if pace is None:
        rising_posts.observe(db, posts, now)
        pace = rising_posts.measure(db, posts, now, horizon)
    strategy = rsi.ResearchStrategy.decode(q.research_policy(serving.serving_policy, wide=True, expand=True))
    policy = replace(strategy, search_recipe="", reader_query=False, image_query=False,
                     separate_research=True, open_citations=True).encode()
    def initial(p):
        links, hints = request_leads(p)
        age = (now - p.post.created_at.timestamp()) / 3600
        velocity = pace.get(p.post.post_id)
        growth = 0.0
        if velocity:
            recent = velocity.recent_rate or 0.0
            acceleration = velocity.acceleration or 0.0
            growth = .6 * public_rank.logistic((acceleration - .1) * 8) + \
                     .4 * public_rank.logistic((recent - 1000) / 1000)
            if velocity.state == "unknown":
                growth *= .25
        base = public_rank.priority(
            age_hours=age, has_source_lead=bool(links),
            has_reader_hint=bool(hints), context_complete=selection.intact(p),
            early_growth=growth)
        return base
    width = min(16, max(1, args.workers))
    initial_scores = {pid: initial(p) for pid, p in visible.items()}
    priorities = {pid: round(score * weights.get(pid, .6), 6) if pid in revisit and scored_retry else score
                  for pid, score in initial_scores.items()}
    saved = [] if scored_retry and attempted else previews(args.log, {k:v for k,v in visible.items() if k not in revisit})[:width]
    selected = list(dict.fromkeys(d.note.post_id for d in saved)) if saved else sorted(
        priorities, key=priorities.get, reverse=True)[:width]
    record(args.log, event="public_candidate_priorities",
           items=[{"post_id": pid, "priority": priorities[pid]} for pid in selected])
    with db:
        if recovery:
            db.executemany("INSERT OR IGNORE INTO ranked_broad_retry VALUES(?,?)",
                           [(pid, now) for pid in selected if pid in recovery])
        if scored_retry:
            db.executemany("INSERT OR REPLACE INTO ranked_narrow_retry VALUES(?,?)",
                           [(pid, now) for pid in selected if pid in revisit])
        elif revisit:
            db.executemany("INSERT OR IGNORE INTO ranked_evidence_retry_wide VALUES(?,?)",
                           [(pid, now) for pid in selected if pid in revisit])
            db.executemany("INSERT OR IGNORE INTO ranked_evidence_retry VALUES(?,?)",
                           [(pid, now) for pid in selected if pid in revisit])
        if retries and os.getenv("NOTE_WATCH_QUOTA") == "1":
            db.executemany("INSERT OR IGNORE INTO ranked_once_retry VALUES(?,?)",
                           [(pid, now) for pid in selected if pid in retries])
        db.executemany("INSERT OR IGNORE INTO ranked_once_attempt VALUES(?,?)", [(pid,now) for pid in selected])
    record(args.log, event="public_quota_batch", selected=len(selected), saved=len(saved), remaining=budget,
           alternate=len(revisit.intersection(selected)), available_alternate=len(revisit.intersection(visible)))
    def publish_ready(reviewed):
        nonlocal budget
        reviewed.sort(key=lambda item: (item[0], item[1].score), reverse=True)
        record(args.log,event="ranked_shortlist",scores=[{"post_id": d.note.post_id, "score": d.score,
                                                          "priority": rank, "evidence": d.evidence}
                                                         for rank, d, _ in reviewed])
        for rank, d, result in reviewed:
            pid = d.note.post_id
            if budget <= 0 or time.time() >= end:
                return False
            if db.execute("SELECT 1 FROM submissions WHERE mode='public' AND (stage='sending' OR post=?)",(pid,)).fetchone():
                continue
            record(args.log,event="ranked_check",post_id=pid,score=d.score,passed=bool(result[0]))
            if not result[0]:
                continue
            draft, route, checked, _ = result
            item = visible[pid]
            with db:
                db.execute("INSERT OR IGNORE INTO public_quota_candidates(post,level) VALUES(?,0)",(pid,))
                db.execute("""UPDATE public_quota_candidates SET score=?,verified=?,scored_digest=?,
                            review_basis='single_pass',last_attempt=?,attempts=attempts+1 WHERE post=?""",
                           (draft.score,route,selection.digest(draft),time.time(),pid))
                trial = rsi.Trial(serving.generation,args.model,narrow if pid in revisit else policy,"",q.ARM)
                remember(db,"public",item,trial,(draft,None,q.ARM,draft),"public/"+args.model+"/"+q.ARM)
            token = q.current_review.set((item,draft,route,checked))
            try:
                flush(db,args.log,"public",selected_post=pid)
            finally:
                q.current_review.reset(token)
            state = db.execute("SELECT stage FROM submissions WHERE mode='public' AND post=?",(pid,)).fetchone()
            if state and state[0] == "confirmed":
                budget -= 1
            elif state and state[0] in ("sending","ready"):
                return False
        return budget > 0

    narrow = policy
    if not saved and weights:
        narrow = replace(rsi.ResearchStrategy.decode(policy), instruction=(
            "Find one material correction to the central claim using one reliable original record. "
            "Write one short sentence in the post language and its URL. Preserve qualifiers. "
            "Omit secondary claims and unsupported conclusions. If the central claim cannot be "
            "corrected or materially clarified, abstain.")).encode()

    pending = {}
    ready = []
    deadline = None
    with ThreadPoolExecutor(max_workers=width) as pool:
        def review(draft):
            pid = draft.note.post_id
            job = pool.submit(check, visible[pid], draft, args.public_scope_publisher or (),
                              model, narrow if pid in revisit else policy, args.log)
            pending[job] = (pid, draft)

        for draft in saved:
            if draft.note.post_id in visible:
                review(draft)
        if not saved:
            reader_posts = {}
            previous = retry_links(args.log, revisit.intersection(selected))
            if os.getenv("NOTE_SOURCE_FIRST") == "1":
                stats = {}
                reader_posts = reader_post_batch([visible[pid] for pid in selected], stats)
                record(args.log, event="reader_post_lookup", candidates=len(reader_posts), **stats)
            for pid in selected:
                job = pool.submit(research, assess, visible[pid], args.log,
                                  narrow if pid in revisit else policy, model, pid in revisit,
                                  reader_posts.get(pid, ()), previous.get(pid, ()))
                pending[job] = (pid, None)
        # Compare completed drafts against other already scored contenders.
        # Never wait for a new search or let a failed review start the clock.
        while pending:
            timeout = None if deadline is None else max(0., deadline - time.monotonic())
            done, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            for job in done:
                pid, draft = pending.pop(job)
                try:
                    result = job.result()
                except Exception as exc:
                    record(args.log, event="ranked_check_error" if draft else "ranked_draft_error",
                           error=type(exc).__name__, post_id=pid)
                    if draft:
                        continue
                    result = Draft("error")
                if draft is None:
                    score = public_rank.research_priority(initial_scores[pid], result.outcome,
                                                          result.evidence, result.score)
                    record(args.log, event="ranked_candidate_score", post_id=pid, outcome=result.outcome,
                           priority=score, evidence=result.evidence, x_score=result.score)
                    if selection.scored(result) and result.note.post_id == pid:
                        review(result)
                elif result[0]:
                    ready.append((result[3], draft, result))
                else:
                    record(args.log, event="ranked_check", post_id=pid, score=draft.score, passed=False)
            if ready and deadline is None:
                deadline = time.monotonic() + min(4., max(0., end - time.time() - 2.))
            comparing = any(candidate is not None for _, candidate in pending.values())
            if ready and (not comparing or time.monotonic() >= deadline):
                if not publish_ready(ready):
                    for job in pending:
                        job.cancel()
                    break
                ready.clear()
                deadline = None
    return len(selected)

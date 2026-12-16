"""Opt-in, one-pass session. No rewrites, debate, or repeated scoring."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from note_writer.reader_sources import request_leads
from note_writer.source_records import citation_links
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
        len(audit.get("opened_citations", [])), audit.get("supported") is True,
        selection.intact(post), audit.get("all_citations_checked") is True)
    if log is not None:
        record(log, event="ranked_evidence_review", post_id=note.post_id,
               relation=audit.get("relation"), supported=audit.get("supported"),
               opened=audit.get("all_citations_checked"), scope_failure=audit.get("scope_failure"),
               claims=audit.get("claim_verdict"), priority=review_priority)
    if not (route and audit.get("supported") is True and audit.get("all_citations_checked") is True
            and audit.get("relation") in selection.DIRECT):
        return None, route, time.monotonic(), review_priority
    review = QuotaReview(selection.digest(draft), draft.score, route, audit["relation"], "single_pass", policy)
    priority = public_rank.draft_priority(
        draft.score, len(citation_links(note.note_text)),
        len(audit.get("opened_citations", [])), audit.get("supported") is True,
        selection.intact(post), audit.get("all_citations_checked") is True)
    return replace(draft, quota_review=review, all_citations_opened=True), route, time.monotonic(), priority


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


def research(assess, post, log, policy, model, alternate):
    from note_writer.paratera import fresh_research
    metrics = {"alternate": True} if alternate else None
    token = fresh_research.set(metrics)
    try:
        return assess(post, log, policy, mode="public", trace_stage="alternate_evidence" if alternate else "ranked_once",
                      research_model=model, verification_model=model)
    finally:
        fresh_research.reset(token)
        if alternate:
            record(log, event="alternate_research", post_id=post.post.post_id, **metrics)


def run(db, args, posts, assess, remember, flush, end, serving, budget, horizon):
    now = time.time()
    db.execute("CREATE TABLE IF NOT EXISTS ranked_once_attempt(post TEXT PRIMARY KEY, checked REAL)")
    attempted = {row[0] for row in db.execute("SELECT post FROM ranked_once_attempt")}
    retries = set()
    if os.getenv("NOTE_WATCH_QUOTA") == "1":
        db.execute("CREATE TABLE IF NOT EXISTS ranked_once_retry(post TEXT PRIMARY KEY, checked REAL)")
        retried = {row[0] for row in db.execute("SELECT post FROM ranked_once_retry")}
        retries = (attempted - retried) & retryable(args.log)
    revisit = set()
    if os.getenv("NOTE_RECOVER_EVIDENCE") == "1":
        db.execute("CREATE TABLE IF NOT EXISTS ranked_evidence_retry(post TEXT PRIMARY KEY, checked REAL)")
        done = {row[0] for row in db.execute("SELECT post FROM ranked_evidence_retry")}
        # A wider retry pass can revisit earlier abstentions. The selection history
        # still prevents concurrent duplicate work, while a separate round table
        # bounds this recovery pass to one additional attempt per post.
        db.execute("CREATE TABLE IF NOT EXISTS ranked_evidence_retry_wide(post TEXT PRIMARY KEY, checked REAL)")
        wide_done = {row[0] for row in db.execute("SELECT post FROM ranked_evidence_retry_wide")}
        revisit = (attempted - wide_done) & recoverable_candidates(args.log)
    recovery = set()
    if os.getenv("NOTE_BROAD_NEWS") == "1" and os.getenv("NOTE_RECOVER_EVIDENCE") == "1":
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
    seen = (attempted - retries - revisit) | {row[0] for row in db.execute("SELECT post FROM submissions WHERE mode='public'")}
    # Every unsubmitted, in-quota post remains rankable. Age, lead availability,
    # and missing context lower priority smoothly instead of deleting candidates.
    visible = {p.post.post_id:p for p in posts if p.post.post_id not in seen}
    if not visible:
        return 0
    model = args.public_quota_model or args.model
    rising_posts.observe(db, posts, now)
    pace = rising_posts.measure(db, posts, now, horizon)
    strategy = rsi.ResearchStrategy.decode(q.research_policy(serving.serving_policy, wide=True, expand=True))
    policy = replace(strategy, search_recipe="", reader_query=False, image_query=False,
                     separate_research=True, open_citations=True).encode()
    def priority(p):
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
        return public_rank.priority(
            age_hours=age, has_source_lead=bool(links),
            has_reader_hint=bool(hints), context_complete=selection.intact(p),
            early_growth=growth)
    width = min(16, max(1, args.workers))
    saved = previews(args.log, {k:v for k,v in visible.items() if k not in revisit})[:width]
    selected = list(dict.fromkeys(d.note.post_id for d in saved)) if saved else [
        p.post.post_id for p in sorted(visible.values(),key=priority,reverse=True)[:width]]
    record(args.log, event="public_candidate_priorities",
           items=[{"post_id": pid, "priority": priority(visible[pid])} for pid in selected])
    with db:
        if recovery:
            db.executemany("INSERT OR IGNORE INTO ranked_broad_retry VALUES(?,?)",
                           [(pid, now) for pid in selected if pid in recovery])
        if revisit:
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
    with ThreadPoolExecutor(max_workers=width) as pool:
        def review(draft):
            return pool.submit(check, visible[draft.note.post_id], draft,
                               args.public_scope_publisher or (), model, policy, args.log)
        checks = [(d, review(d)) for d in saved if d.note.post_id in visible]
        if not saved:
            futures = [pool.submit(research, assess, visible[pid], args.log, policy, model, pid in revisit)
                       for pid in selected]
            for future in as_completed(futures):
                try:
                    draft = future.result()
                    if selection.scored(draft) and draft.note.post_id in visible:
                        checks.append((draft, review(draft)))
                except Exception as exc:
                    record(args.log,event="ranked_draft_error",error=type(exc).__name__)
        reviewed = []
        for draft, future in checks:
            try:
                result = future.result()
            except Exception as exc:
                record(args.log,event="ranked_check_error",error=type(exc).__name__,post_id=draft.note.post_id)
                continue
            rank_score = result[3] if result else public_rank.draft_priority(
                draft.score, len(citation_links(draft.note.note_text)), 0, False,
                selection.intact(visible[draft.note.post_id]), False)
            reviewed.append((rank_score, draft, result))
        reviewed.sort(key=lambda item: (item[0], item[1].score), reverse=True)
        record(args.log,event="ranked_shortlist",scores=[{"score": d.score, "priority": rank}
                                                         for rank, d, _ in reviewed])
        for rank, d, result in reviewed:
            pid = d.note.post_id
            if budget <= 0 or time.time() >= end:
                break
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
                trial = rsi.Trial(serving.generation,args.model,policy,"",q.ARM)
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
                break
    return len(selected)

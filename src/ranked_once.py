"""Rank overlapping waves of research, verify independently and publish serially."""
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
import writer_session
from data_models import ProposedMisleadingNote
from draft import Draft, QuotaReview
from iterate import record
from note_writer import agent_panel, reader_value
from note_writer.reader_sources import request_leads
from note_writer.source_records import citation_links, reader_post_batch
from note_writer.write_note import URL_PATTERN


COMPARISON_SECONDS = 25
ROUND_SECONDS = 270


def material_vetoes(log):
    """Key by post AND exact text. Never let an identical retry erase a substantive veto."""
    if not log.is_file():
        return set()
    return {(r["post_id"], r["draft_hash"]) for r in q.read_events(log)
            if r.get("event") == "ranked_evidence_review" and r.get("post_id") and r.get("draft_hash")
            and (r.get("panel") == "withhold" or r.get("claims") == "unsupported"
                 or r.get("scope_failure") in {"claim_mismatch", "unsupported_inference"}
                 or r.get("material_veto") is True)}


def unspent(log):
    """An approved runner-up gets a new review, never a cached approval."""
    available = {}
    for row in q.read_events(log):
        pid, event = row.get("post_id"), row.get("event")
        if event == "ranked_evidence_review" and row.get("passed") and row.get("draft_hash"):
            available[pid] = row["draft_hash"]
        elif event in {"ranked_evidence_review", "ranked_check", "submitted", "submission_error",
                       "ranked_check_error"} or (event == "draft_attempt" and row.get("mode") == "public"):
            available.pop(pid, None)
    return available


def previews(log, visible):
    path = log.with_name("draft-previews.jsonl")
    if not path.exists():
        return []
    history = {(e.get("post_id"), e.get("draft_hash"), e.get("score")): e.get("evidence")
               for e in q.read_events(log) if e.get("event") == "draft_attempt"
               and e.get("mode") == "public" and e.get("verified") is True}
    rejected = material_vetoes(log)
    found = {}
    for row in q.read_events(path):
        pid, score, text = row.get("post_id"), row.get("score"), row.get("note_text")
        if pid not in visible or not selection.valid_score(score) or not isinstance(text, str):
            continue
        digest = sha256(text.encode()).hexdigest()
        if (digest != row.get("draft_hash") or (pid, digest, score) not in history
                or (pid, digest) in rejected):
            continue
        note = ProposedMisleadingNote(post_id=pid, note_text=text,
            misleading_tags=row.get("misleading_tags") or ["missing_important_context"])
        found[pid, digest] = Draft("positive" if score > 0 else "nonpositive", note, score, True,
                                   evidence=history[pid, digest, score])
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
    digest = selection.digest(draft)
    panel = None
    if (route and audit.get("supported") is True and audit.get("all_citations_checked") is True
            and audit.get("claim_verdict") == "supported" and not audit.get("scope_failure")
            and (audit.get("relation") in selection.DIRECT or qualification)):
        panel = agent_panel.review(post, note, audit, model=model, parallel=True)
    proof = audit.get("agent_panel") or {}
    source_kind = (proof.get("judge") or {}).get("source_kind")
    approved = (panel == proof.get("decision") == "approved" and proof.get("draft_hash") == digest
                and source_kind in agent_panel.GROUNDED)
    if source_kind == "attributed_report":
        review_priority = round(review_priority * .94, 6)
    claims = audit.get("claim_review") or {}
    evidence_hash = sha256(json.dumps(claims.get("claims"), sort_keys=True).encode()).hexdigest() if claims else None
    if log is not None:
        record(log, event="ranked_evidence_review", post_id=note.post_id,
               panel=panel, panel_error=proof.get("error"), reason=audit.get("reason"),
               source_kind=source_kind, evidence_hash=evidence_hash, passed=approved,
               material_veto=bool(panel == "withhold" or audit.get("claim_verdict") == "unsupported"
                                  or audit.get("scope_failure") in {"claim_mismatch", "unsupported_inference"}),
               relation=audit.get("relation"), supported=audit.get("supported"),
               opened=audit.get("all_citations_checked"), scope_failure=audit.get("scope_failure"),
               claims=audit.get("claim_verdict"), impact=impact, priority=review_priority,
               draft_hash=selection.digest(draft), reader_score=utility,
               verified_qualification=qualification, citation_mismatch=audit.get("citation_mismatch"),
               reader={k: audit["reader"][k] for k in reader_value.WEIGHTS} if utility is not None else None)
    if not approved:
        return None, route, time.monotonic(), review_priority
    review = QuotaReview(digest, draft.score, route, audit["relation"], "single_pass", policy,
                         verified_qualification=qualification, panel_digest=proof["draft_hash"],
                         source_kind=source_kind)
    return replace(draft, quota_review=review, all_citations_opened=True), route, time.monotonic(), review_priority


def retryable(log):
    """Retry transient failures once. Never re-open an evidence rejection."""
    latest = {}
    pending_retry = {}
    for row in q.read_events(log):
        event, pid = row.get("event"), row.get("post_id")
        if event == "draft_attempt" and row.get("mode") == "public":
            pending_retry.pop(pid, None)
            latest[pid] = row.get("outcome") == "error" and row.get("error_stage") in {
                f"Research failed ({name})" for name in ("TemporaryGatewayError", "MalformedReply", "ReadTimeout", "SchemaMismatch", "JSONDecodeError")
            }
        elif event in {"ranked_check_error", "ranked_draft_error"}:
            latest[pid] = row.get("error") in {"ReadTimeout", "TimeoutError", "SchemaMismatch",
                                               "JSONDecodeError", "MalformedReply", "TemporaryGatewayError"}
        elif event == "ranked_evidence_review":
            latest[pid] = row.get("panel") == "retry"
            pending_retry[pid] = row.get("draft_hash") if latest[pid] else None
        elif event == "ranked_check" and row.get("passed") is not None:
            retry_hash = pending_retry.pop(pid, None)
            latest[pid] = not row["passed"] and bool(
                row.get("technical_retry") or (retry_hash and retry_hash == row.get("draft_hash")))
        elif event in {"submitted", "evaluation_error", "submission_error"}:
            pending_retry.pop(pid, None)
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


def research(assess, post, log, policy, model, alternate, reader_posts=(), prior_urls=(), *,
             helper_blocks=None, rediscover=False, web_recovery=False):
    from note_writer.paratera import fresh_research
    metrics = {"alternate": True} if alternate else None
    token = fresh_research.set(metrics)
    try:
        if rediscover:
            from note_writer.rediscovery import discover

            metrics["rediscovery"] = True
            if web_recovery:
                metrics["web_recovery"] = True
            urls = discover(post, prior_urls, model, metrics, web=web_recovery)
            if not urls:
                return Draft("NOT ENOUGH EVIDENCE")
            direct = writer_session.direct(post, log, urls, model, helper_blocks)
            if direct:
                return direct
            # Full research may find additional context, but it cannot substitute the old
            # draft or its sources for a newly opened article in this extra attempt.
            result = assess(post, log, policy, mode="public", trace_stage="new_source_research",
                            research_model=model, verification_model=model, prior_urls=tuple(urls))
            if result.note and not set(urls).intersection(citation_links(result.note.note_text)):
                metrics["no_new_citation"] = True
                return Draft("NOT ENOUGH EVIDENCE")
            return result
        if helper_blocks is not None:
            leads, _ = request_leads(post)
            urls = tuple(dict.fromkeys([*prior_urls, *leads]))[:2]
            if urls:
                direct = writer_session.direct(post, log, urls, model, helper_blocks)
                if direct:
                    return direct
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
    helpers = writer_session.current.get()
    db.execute("CREATE TABLE IF NOT EXISTS ranked_once_attempt(post TEXT PRIMARY KEY, checked REAL)")
    attempted = {row[0] for row in db.execute("SELECT post FROM ranked_once_attempt")}
    scored_retry = os.getenv("NOTE_SCORE_RETRY", "1") == "1"
    retries = set()
    recover = retryable(args.log) if attempted and args.log.is_file() else set()
    reserves = unspent(args.log) if attempted and args.log.is_file() else {}
    if scored_retry or os.getenv("NOTE_WATCH_QUOTA") == "1":
        db.execute("CREATE TABLE IF NOT EXISTS ranked_once_retry(post TEXT PRIMARY KEY, checked REAL)")
        retried = {row[0] for row in db.execute("SELECT post FROM ranked_once_retry")}
        retries = (attempted - retried) & (recover | reserves.keys())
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
    extra = set()
    web_pass = set()
    if scored_retry:
        db.execute("CREATE TABLE IF NOT EXISTS ranked_narrow_retry(post TEXT PRIMARY KEY, checked REAL)")
        # Cool down repeats instead of permanently removing a post on the second attempt.
        done = {row[0] for row in db.execute("SELECT post FROM ranked_narrow_retry WHERE checked>?", (now-21600,))}
        weights = retry_weights(args.log)
        revisit = {pid for pid in attempted - done - retries if weights.get(pid, .6) > 0}
        if helpers and getattr(args, "public_source_rediscovery", False):
            from note_writer.rediscovery import eligible

            db.execute("CREATE TABLE IF NOT EXISTS ranked_source_retry(post TEXT PRIMARY KEY, checked REAL)")
            used = {row[0] for row in db.execute("SELECT post FROM ranked_source_retry")}
            extra = (done & attempted & eligible(q.read_events(args.log))) - used - retries
            if getattr(args, "public_web_recovery", False):
                from note_writer import web_lookup

                if web_lookup.available():
                    db.execute("CREATE TABLE IF NOT EXISTS ranked_web_retry(post TEXT PRIMARY KEY, checked REAL)")
                    searched = {row[0] for row in db.execute("SELECT post FROM ranked_web_retry")}
                    unread = eligible(q.read_events(args.log), unread_only=True)
                    web_pass = (done & attempted & used & unread) - searched - retries
                    extra.update(web_pass)
            revisit.update(extra)
    supplied = set(helpers.sources) - helpers.used if helpers else set()
    extra.difference_update(supplied)
    web_pass.intersection_update(extra)
    seen = (attempted - retries - revisit - supplied) | {row[0] for row in db.execute("SELECT post FROM submissions WHERE mode='public'")}
    # Every unsubmitted, in-quota post remains rankable. Age, lead availability,
    # and missing context lower priority smoothly instead of deleting candidates.
    visible = {p.post.post_id:p for p in posts if p.post.post_id not in seen
               and (not helpers or rising_posts.fresh(p, now, horizon))}
    if not visible:
        return 0
    model = args.public_quota_model or args.model
    if pace is None:
        rising_posts.observe(db, posts, now)
        pace = rising_posts.measure(db, posts, now, horizon)
    strategy = rsi.ResearchStrategy.decode(q.research_policy(serving.serving_policy, wide=True, expand=True))
    policy = replace(strategy, instruction=strategy.instruction + (
        "\nLook first for the original, accessible record that settles the specific claim. "
        "Distinguish the date of the event from the date it was reported. Check exactly what "
        "each number counts. Avoid treating an ordinary question as a factual assertion."),
                     search_recipe="", reader_query=False, image_query=False,
                     separate_research=True, open_citations=True).encode()
    def initial(p):
        links, hints = request_leads(p)
        age = (now - p.post.created_at.timestamp()) / 3600
        growth = public_rank.growth_signal(pace.get(p.post.post_id))
        base = public_rank.priority(
            age_hours=age, has_source_lead=bool(links),
            has_reader_hint=bool(hints), context_complete=selection.intact(p),
            early_growth=growth)
        return base
    width = min(16, max(1, args.workers))
    initial_scores = {pid: initial(p) for pid, p in visible.items()}
    priorities = {pid: round(score * weights.get(pid, .6), 6) if pid in revisit and scored_retry else score
                  for pid, score in initial_scores.items()}
    # Keep two waves in flight. Technical retries compete with fresh discoveries
    # instead of monopolising the whole research pool. One draft per post.
    vetoed = material_vetoes(args.log)
    reusable = {pid for pid in visible if pid not in attempted or pid in recover or pid in reserves} - supplied - extra
    saved = {}
    for draft in previews(args.log, reusable):
        pid = draft.note.post_id
        if pid in reserves and selection.digest(draft) != reserves[pid]:
            continue
        if pid in reusable and (pid not in saved or draft.score > saved[pid].score):
            saved[pid] = draft
    ordering = sorted(priorities, key=lambda pid: (pid in supplied, priorities[pid]), reverse=True)
    fast = sorted(saved, key=lambda pid: (public_rank.evaluation_signal(saved[pid].score)
                                         + initial_scores[pid]), reverse=True)[:max(1, width // 2)]
    candidates = dict.fromkeys(fast + ordering)
    # Keep the single rate-limited search queue within one worker wave.
    web_wave = set([pid for pid in candidates if pid in web_pass][:width])
    selected = [pid for pid in candidates if pid not in web_pass or pid in web_wave][:2 * width]
    if helpers:
        helpers.used.update(supplied.intersection(selected))
    saved = {k: saved[k] for k in selected if k in saved}
    fresh = [pid for pid in selected if pid not in saved]
    record(args.log, event="public_candidate_priorities",
           items=[{"post_id": pid, "priority": priorities[pid], "wave": 1 + i // width,
                   "age_hours": round((now-visible[pid].post.created_at.timestamp())/3600, 2),
                   "growth": round(public_rank.growth_signal(pace.get(pid)), 4)}
                  for i, pid in enumerate(selected)])
    def mark_started(started):
        if recovery:
            db.executemany("INSERT OR IGNORE INTO ranked_broad_retry VALUES(?,?)",
                           [(pid, now) for pid in started if pid in recovery])
        if scored_retry:
            db.executemany("INSERT OR REPLACE INTO ranked_narrow_retry VALUES(?,?)",
                           [(pid, now) for pid in started if pid not in extra and (pid in revisit or pid in retries)])
        if extra:
            db.executemany("INSERT OR IGNORE INTO ranked_source_retry VALUES(?,?)",
                           [(pid, now) for pid in started if pid in extra])
            if web_pass:
                db.executemany("INSERT OR IGNORE INTO ranked_web_retry VALUES(?,?)",
                               [(pid, now) for pid in started if pid in web_pass])
        elif revisit and not scored_retry:
            db.executemany("INSERT OR IGNORE INTO ranked_evidence_retry_wide VALUES(?,?)",
                           [(pid, now) for pid in started if pid in revisit])
            db.executemany("INSERT OR IGNORE INTO ranked_evidence_retry VALUES(?,?)",
                           [(pid, now) for pid in started if pid in revisit])
        if retries and (scored_retry or os.getenv("NOTE_WATCH_QUOTA") == "1"):
            db.executemany("INSERT OR IGNORE INTO ranked_once_retry VALUES(?,?)",
                           [(pid, now) for pid in started if pid in retries])
        db.executemany("INSERT OR IGNORE INTO ranked_once_attempt VALUES(?,?)", [(pid,now) for pid in started])
    record(args.log, event="public_quota_batch", selected=len(selected), saved=len(saved), remaining=budget,
           rediscovery=len(extra.intersection(selected)),
           web_recovery=len(web_pass.intersection(selected)),
           alternate=len(revisit.intersection(selected)), available_alternate=len(revisit.intersection(visible)))
    source_hosts = tuple(dict.fromkeys([*(args.public_scope_publisher or ()),
                                        *(getattr(args, "public_review_publisher", None) or ())]))

    def review_candidate(item, draft):
        instruction = narrow if item.post.post_id in revisit else policy
        result = check(item, draft, source_hosts, model, instruction, args.log)
        if helpers and result[0] and not writer_session.language_ok(item, result[0], args.log):
            return None, None, time.monotonic(), result[3]
        return result

    def publish_ready(reviewed):
        nonlocal budget
        reviewed.sort(key=lambda item: (item[0], item[1].score, item[1].note.post_id), reverse=True)
        record(args.log,event="ranked_shortlist",scores=[{"post_id": d.note.post_id, "score": d.score,
                                                          "priority": rank, "evidence": d.evidence,
                                                          "draft_hash": selection.digest(d),
                                                          "wave": 1 + selected.index(d.note.post_id) // width}
                                                         for rank, d, _ in reviewed])
        for rank, d, result in reviewed:
            pid = d.note.post_id
            if budget <= 0 or time.time() >= end:
                return False
            if db.execute("SELECT 1 FROM submissions WHERE mode='public' AND (stage='sending' OR post=?)",(pid,)).fetchone():
                continue
            if helpers and time.monotonic() - result[2] >= 100:
                # A previous send's live receipt check can outlast a runner-up's approval.
                try:
                    result = review_candidate(visible[pid], d)
                except Exception as exc:  # noqa: BLE001 - isolate a failed provider before queueing
                    record(args.log, event="ranked_check_error", post_id=pid, error=type(exc).__name__,
                           draft_hash=selection.digest(d))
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
    if weights:
        narrow = replace(rsi.ResearchStrategy.decode(policy), instruction=(
            "Find one material correction to the central claim using one reliable original record. "
            "Write one short sentence in the post language and its URL. Preserve qualifiers. "
            "Use the date of the specific event, never a nearby event or the publication date. "
            "Retain the units and exact scope. A question or opinion alone needs no correction. "
            "Omit secondary claims and unsupported conclusions. If the central claim cannot be "
            "corrected or materially clarified, abstain.")).encode()

    pending = {}
    scheduled = {}
    ready = []
    deadline = None
    stop = time.monotonic() + min(ROUND_SECONDS, max(0., end - time.time()))
    # Only this owner can submit. A stuck provider call must not hold up the
    # next wave or send late results after the budget has been spent.
    pool = ThreadPoolExecutor(max_workers=width)
    reviewers = ThreadPoolExecutor(max_workers=min(6, width))
    try:
        def review(draft):
            pid = draft.note.post_id
            if (pid, selection.digest(draft)) in vetoed:
                record(args.log, event="ranked_prior_veto", post_id=pid, draft_hash=selection.digest(draft))
                return
            job = reviewers.submit(review_candidate, visible[pid], draft)
            pending[job] = (pid, draft)
            scheduled.setdefault(pid, job)

        for draft in saved.values():
            review(draft)
        if fresh:
            reader_posts = {}
            previous = retry_links(args.log, revisit.intersection(fresh) - extra)
            if extra.intersection(fresh):
                from note_writer.rediscovery import known_urls

                history = args.log.with_name("draft-previews.jsonl")
                previous.update(known_urls(q.read_events(history) if history.is_file() else (),
                                           extra.intersection(fresh)))
            if helpers:
                previous.update({pid: helpers.sources[pid] for pid in supplied.intersection(fresh)})
            if os.getenv("NOTE_SOURCE_FIRST") == "1":
                stats = {}
                reader_posts = reader_post_batch([visible[pid] for pid in fresh if pid not in extra], stats)
                record(args.log, event="reader_post_lookup", candidates=len(reader_posts), **stats)
            for pid in fresh:
                job = pool.submit(research, assess, visible[pid], args.log,
                                  narrow if pid in revisit else policy, model, pid in revisit,
                                  reader_posts.get(pid, ()), previous.get(pid, ()),
                                  **({"helper_blocks": vetoed} if helpers else {}),
                                  **({"rediscover": True} if pid in extra else {}),
                                  **({"web_recovery": True} if pid in web_pass else {}))
                pending[job] = (pid, None)
                scheduled[pid] = job
        # Compare drafts across both research waves. Do not let the wait for
        # additional contenders restart on every new arrival.
        while pending:
            timeout = max(0., min(stop, deadline or stop) - time.monotonic())
            done, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            for job in done:
                pid, draft = pending.pop(job)
                try:
                    result = job.result()
                except Exception as exc:
                    record(args.log, event="ranked_check_error" if draft else "ranked_draft_error",
                           error=type(exc).__name__, post_id=pid,
                           draft_hash=selection.digest(draft) if draft else None)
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
                    rank = public_rank.publication_priority(
                        result[3], draft.score, early_growth=public_rank.growth_signal(pace.get(pid)),
                        age_hours=(time.time() - visible[pid].post.created_at.timestamp()) / 3600)
                    ready.append((rank, draft, result))
                else:
                    record(args.log, event="ranked_check", post_id=pid, score=draft.score,
                           draft_hash=selection.digest(draft), passed=False)
            if ready and deadline is None:
                _, first, _ = max(ready, key=lambda item: item[0])
                growth = public_rank.growth_signal(pace.get(first.note.post_id))
                window = COMPARISON_SECONDS * public_rank.comparison_fraction(first.score, growth)
                deadline = min(stop, time.monotonic() + window)
                record(args.log, event="ranked_comparison", seconds=round(window, 2),
                       pending=len(pending), ready=len(ready))
            if ready and (not pending or len(ready) >= min(4, budget + 1) or time.monotonic() >= deadline):
                if not publish_ready(ready):
                    break
                ready.clear()
                deadline = None
            if pending and time.monotonic() >= stop:
                for job, (pid, draft) in pending.items():
                    if job.cancel() and job is scheduled[pid]:
                        continue
                    record(args.log, event="ranked_check_error" if draft else "ranked_draft_error",
                           post_id=pid, error="ReadTimeout", draft_hash=selection.digest(draft) if draft else None)
                break
    finally:
        for executor in (pool, reviewers):
            executor.shutdown(wait=False, cancel_futures=True)
        with db:
            mark_started([pid for pid, job in scheduled.items() if not job.cancelled()])
    return len(selected)

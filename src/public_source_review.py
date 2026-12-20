"""Spend a spare formal search on a frozen, previously verified X-negative draft."""

import math
from collections import Counter, defaultdict
from hashlib import sha256
from typing import NamedTuple
from urllib.parse import urlsplit

from cnapi.get_api_eligible_posts import get_original_for_review
from draft import Draft
from note_writer import agent_panel
from note_writer.citation_support import citation_page_key, review_claims
from note_writer.cited_pdf import short_pdf_record
from note_writer.reader_sources import status_id
from note_writer.source_records import citation_links, pdf_urls
from note_writer.write_note import (
    URL_PATTERN,
    _get_post_with_context_description_for_prompt,
    _verify_note,
    attached_images,
)
from public_fresh_reach import FRESH, HIGH
from public_scope_revision import direct_sources
from quality import rating_label, snowflake_timestamp

PHASE = "public_source_review_v1"
LIMIT = 8 * 3600


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS public_source_reviews(
        post TEXT PRIMARY KEY, model TEXT NOT NULL, generation INTEGER NOT NULL,
        parent TEXT NOT NULL, digest TEXT NOT NULL, parent_score REAL NOT NULL,
        enrolled REAL NOT NULL, cohort TEXT NOT NULL, arm TEXT NOT NULL,
        outcome TEXT, drafted INTEGER NOT NULL DEFAULT 0, new_url INTEGER,
        first_score REAL, evidence TEXT, final_digest TEXT)""")


def activate(db, model, now):
    with db:
        db.execute(
            "INSERT OR IGNORE INTO state VALUES(?,?)", (PHASE + "/" + model, str(now))
        )


class Parent(NamedTuple):
    post: str
    text: str
    digest: str
    score: float
    generation: int
    seen: float
    arm: str | None
    created: float


def candidates(db, model, now):
    # An interrupted assignment can resume solely from its persisted text and policy.
    rows = db.execute(
        """
        WITH parents(post,draft,digest,score,generation,arm) AS (
            SELECT post,parent,digest,parent_score,generation,arm FROM public_source_reviews
                WHERE model=:model AND outcome IS NULL
            UNION ALL
            SELECT e.post,e.draft,e.digest,e.score,e.generation,NULL FROM learning_examples e
                WHERE e.mode='public' AND e.model=:model AND e.positive=0 AND e.score<=0
                AND NOT EXISTS(SELECT 1 FROM public_source_reviews c WHERE c.post=e.post)
        )
        SELECT p.post,p.draft,p.digest,p.score,p.generation,i.seen_at,p.arm,i.created FROM parents p
        JOIN public_feed_impressions i USING(post)
        JOIN work w ON w.post=p.post AND w.mode='public/'||:model AND w.retry_at IS NULL
        LEFT JOIN public_early_reach h USING(post)
        WHERE i.created>:now-:limit AND i.created<=:now AND i.seen_at<=:now
        AND EXISTS(SELECT 1 FROM public_attempts a WHERE a.post=p.post AND a.drafted=1)
        AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=p.post)
        AND NOT EXISTS(SELECT 1 FROM learning_examples e WHERE e.mode='public' AND e.model=:model
                       AND e.post=p.post AND e.positive=1)
        AND NOT EXISTS(SELECT 1 FROM quality_assignments q WHERE q.post=p.post AND q.mode='public'
                       AND q.outcome IS NOT 'skipped')
        AND NOT EXISTS(SELECT 1 FROM pairs a JOIN experiments g USING(generation) WHERE g.mode='public'
                       AND a.model=:model AND a.post=p.post AND a.challenger='shadow_pending')
        AND NOT EXISTS(SELECT 1 FROM public_evidence_retry a WHERE a.post=p.post AND (a.outcome IS NULL OR a.outcome='error'))
        AND NOT EXISTS(SELECT 1 FROM public_shadow_rechecks a WHERE a.post=p.post AND (a.outcome IS NULL OR a.outcome='error'))
        AND NOT EXISTS(SELECT 1 FROM public_revision_cases a WHERE a.post=p.post AND (a.outcome IS NULL OR a.outcome='error'))
        AND NOT EXISTS(SELECT 1 FROM public_reach_trials a WHERE a.post=p.post AND a.arm='search'
                       AND a.outcome IS NULL AND i.created>:now-:fresh)
        AND NOT EXISTS(SELECT 1 FROM public_post_priority a JOIN public_priority_trials t ON t.id=a.trial_id
                       WHERE a.post=p.post AND t.outcome IS NULL)
        ORDER BY p.arm IS NULL,
            CASE WHEN i.created>:now-:fresh AND (i.impressions>=:high OR h.observed<=:now) THEN 0 ELSE 1 END,
            i.created DESC,p.post,p.score DESC,p.digest
        """,
        {"model": model, "now": now, "limit": LIMIT, "fresh": FRESH, "high": HIGH},
    )
    found = {}
    for row in rows:
        parent = Parent(*row)
        if (
            parent.post not in found
            and parent.text
            and math.isfinite(parent.score)
            and sha256(parent.text.encode()).hexdigest() == parent.digest
            and citation_links(parent.text)
        ):
            found[parent.post] = parent
    return found


def assign(db, model, parent, now, start):
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute(
            "SELECT 1 FROM submissions WHERE mode='public' AND post=?", (parent.post,)
        ).fetchone():
            return None
        prior = db.execute(
            "SELECT arm,outcome FROM public_source_reviews WHERE post=?", (parent.post,)
        ).fetchone()
        if prior:
            return prior[0] if prior[1] is None else None
        activated = db.execute(
            "SELECT value FROM state WHERE key=?", (PHASE + "/" + model,)
        ).fetchone()
        cohort = "new_arrival" if parent.seen >= float(activated[0]) else "already_seen"
        count = db.execute(
            """SELECT count(*) FROM public_source_reviews WHERE model=? AND cohort=?
                              AND (enrolled>=?)=?""",
            (model, cohort, start, now >= start),
        ).fetchone()[0]
        seed = f"{PHASE}/{model}/{cohort}/{now >= start}/{count // 2}"
        arm = ("original", "expand")[(sha256(seed.encode()).digest()[0] + count) % 2]
        db.execute(
            """INSERT INTO public_source_reviews(post,model,generation,parent,digest,parent_score,enrolled,cohort,arm)
                      VALUES(?,?,?,?,?,?,?,?,?)""",
            (
                parent.post,
                model,
                parent.generation,
                parent.text,
                parent.digest,
                parent.score,
                now,
                cohort,
                arm,
            ),
        )
        return arm


def verify_positive(post, note, hosts, *, model=None, audit=None, final=False, require_primary=False):
    if require_primary and not final:
        raise ValueError("Primary source review needs claim-level verification")
    links = set(citation_links(note.note_text))
    x_links = {url for url in links if status_id(url)}
    # Local network retrieval is restricted to official X lookups and operator-specified publisher hosts.
    local = x_links | {url for url in links if urlsplit(url).netloc in hosts}
    records, images = [], ()
    if x_links:
        material = direct_sources(
            post.post.post_id, sorted(x_links), note.note_text, hosts
        )
        if not material:
            return None
        records, images = material
    local_pdfs = set(pdf_urls(note.note_text)) & local if final else set()
    if local_pdfs and audit is not None:
        audit["pdf_capture_status"] = {}
    for url in sorted(local_pdfs):
        diagnostics = audit["pdf_capture_status"] if audit is not None else None
        record = short_pdf_record(url, hosts, diagnostics=diagnostics)
        if record:
            records.append(record)
    for url in sorted(local - x_links - local_pdfs):
        material = direct_sources(
            post.post.post_id, [url], URL_PATTERN.sub("", note.note_text), hosts, whole_short_pages=final
        )
        if material:
            records.extend(material[0])
    opened = []
    supported = _verify_note(
        _get_post_with_context_description_for_prompt(post),
        note.note_text,
        (*attached_images(post), *images),
        page_actions=opened,
        open_citations=True,
        material_review=audit if audit is not None else {},
        source_records=records,
        **({"model": model} if model else {}),
    )
    direct = {r["url"] for r in records}
    checked = {citation_page_key(u) for u in opened}
    all_checked = bool(links) and all(citation_page_key(u) in checked for u in links - direct)
    if final and audit is not None:
        audit.update(citations=sorted(links), direct_records=sorted(direct),
                     opened_citations=sorted(url for url in links if citation_page_key(url) in checked))
    if audit is not None:
        audit.update(supported=supported, all_citations_checked=all_checked)
    if not supported or not all_checked:
        return None
    if final:
        # The material reader sees all roles together. A quotation found only
        # in another author's text cannot establish the post's own assertion.
        target = audit.get("target_claim")
        if (target and not agent_panel.author_contains(post.post.text, target)
                and any(other and agent_panel.author_contains(other.text, target)
                        for other in (post.quoted_post, post.in_reply_to_post))):
            audit.update(scope_failure="claim_mismatch", supported=False, reason="quoted_target_only")
            return None
        if require_primary and audit.get("relation") not in {"direct_evidence", "complete_record"}:
            audit["reason"] = "indirect_evidence"
            return None
        claim_verdict = review_claims(
            _get_post_with_context_description_for_prompt(post), note.note_text, records,
            (*attached_images(post), *images), audit, model=model,
            **({"require_primary": True} if require_primary else {}),
        )
        audit["claim_verdict"] = claim_verdict
        if claim_verdict != "supported":
            return None
    return (
        "direct_records" if links <= direct else "mixed" if direct else "gateway_pages"
    )


def review_for_public_send(note, hosts, audit, *, expected_post=None, require_primary=False, multi_agent=False,
                           parallel=False):
    """Review the exact, already queued text without executing a write or using its precheck score."""
    if expected_post is not None and expected_post != note.post_id:
        audit["reason"] = "queued_identity_mismatch"
        return "withhold"
    prose = URL_PATTERN.sub("", note.note_text).strip()
    if not (note.trustworthy_sources and note.misleading_tags and citation_links(note.note_text)
            and 0 < len(prose) <= 280):
        audit["reason"] = "invalid_note"
        return "withhold"
    post = get_original_for_review(note.post_id)
    if not post or post.post.post_id != note.post_id or post.unavailable_references or any(
        item and len(item.media) < (item.attachment_count or 0)
        for item in (post.post, post.quoted_post, post.in_reply_to_post)
    ):
        audit["reason"] = "original_context_unavailable"
        return "retry"
    route = verify_positive(post, note, hosts, audit=audit, final=True,
                            **({"require_primary": True} if require_primary else {}))
    if route:
        audit["evidence"] = route
        if multi_agent:
            return agent_panel.review(post, note, audit, **({"parallel": True} if parallel else {}))
        return "approved"
    if audit.get("claim_verdict") == "insufficient":
        audit["reason"] = audit.get("citation_mismatch", "incomplete_claim_evidence")
        # A completed substantive audit requires revised wording or better evidence.
        # Reserve automatic retries for a source/response that could not be obtained.
        if (audit.get("claim_review") or {}).get("verdict") in {"supported", "insufficient"}:
            return "withhold"
        return "retry"
    if audit.get("all_citations_checked") is not True:
        audit["reason"] = "incomplete_citation_check"
        return "retry"
    audit.setdefault("reason", "material_review_not_supported")
    return "withhold"


def gate(post, parent, arm, draft, hosts, precheck):
    """Keep the first precheck and actual citation change independent of the final verdict."""
    text = draft.note.note_text if draft.note else draft.failed_evidence
    new_url = (
        bool(set(citation_links(text)) - set(citation_links(parent.text)))
        if text
        else None
    )
    audit = (draft.score, new_url, None)
    if draft.outcome != "positive":
        return draft, audit
    if (
        not draft.note
        or draft.note.post_id != parent.post
        or not draft.note.misleading_tags
        or not draft.score
        or not math.isfinite(draft.score)
        or draft.score <= 0
        or not citation_links(text)
        or not 0 < len(URL_PATTERN.sub("", text).strip()) <= 280
        or text.strip() == parent.text.strip()
        or (arm == "original" and new_url)
    ):
        return Draft("INVALID REVISION", generated=True), audit
    route = verify_positive(post, draft.note, hosts)
    if not route:
        return Draft("INCOMPLETE VERIFIED EVIDENCE", generated=True), audit
    audit = (draft.score, new_url, route)
    score = precheck(draft.note)
    if score is None or not math.isfinite(score):
        return Draft("error", generated=True), audit
    return Draft(
        "positive" if score > 0 else "nonpositive", draft.note, score, generated=True
    ), audit


def finish(db, pid, draft, audit):
    digest = (
        sha256(draft.note.note_text.encode()).hexdigest()
        if draft.outcome == "positive"
        else None
    )
    db.execute(
        """UPDATE public_source_reviews SET outcome=?,drafted=?,first_score=?,new_url=?,evidence=?,final_digest=?
                  WHERE post=? AND outcome IS NULL""",
        (draft.outcome, bool(draft.generated or draft.note), *audit, digest, pid),
    )


def metrics(db, start, end, now):
    groups = defaultdict(Counter)
    rows = db.execute(
        """
        SELECT c.model,c.cohort,c.arm,c.enrolled,i.created,c.outcome,c.drafted,c.new_url,c.first_score,s.stage,s.note_id,
               s.draft_digest=s.receipt_digest,s.rating,r.rating,r.observed_age,w.rating,w.observed_age
        FROM public_source_reviews c JOIN public_feed_impressions i USING(post)
        LEFT JOIN submissions s ON s.mode='public' AND s.post=c.post AND s.generation=c.generation
          AND s.arm=?||'/'||c.arm AND s.draft_digest=c.final_digest
        LEFT JOIN public_rating_receipts r ON r.note_id=s.note_id AND r.post=s.post AND r.digest=c.final_digest AND r.age_hours=72
        LEFT JOIN public_rating_receipts w ON w.note_id=s.note_id AND w.post=s.post AND w.digest=c.final_digest AND w.age_hours=168
        WHERE c.enrolled<=?""",
        (PHASE, now),
    )
    for (
        model,
        cohort,
        arm,
        at,
        created,
        outcome,
        drafted,
        new_url,
        score,
        stage,
        nid,
        exact,
        current,
        early,
        ea,
        week,
        wa,
    ) in rows:
        period = "before_scoring" if at < start else "scoring_window"
        c = groups[model, cohort, period, arm]
        c["assigned"] += 1
        c["drafted"] += drafted
        c["first_positive"] += int(score is not None and score > 0)
        c["drafts_with_observed_links"] += int(new_url is not None)
        c["used_new_url"] += int(bool(new_url))
        deadline = min(created + LIMIT, end)
        c[
            "outcome/"
            + (outcome or ("unfinished" if now < deadline else "expired_unfinished"))
        ] += 1
        published = (
            snowflake_timestamp(nid)
            if stage == "confirmed" and str(nid).isascii() and str(nid).isdecimal()
            else None
        )
        if published is not None:
            c["confirmed"] += 1
            c["confirmed_during_scoring"] += int(start <= published < end)
            c[
                "current/"
                + ((rating_label(current) if exact else None) or "unobserved")
            ] += 1
        for hours, rating, observed_age in ((72, early, ea), (168, week, wa)):
            # Mature assigned/drafted denominators all get the full research and rating windows.
            if now < deadline + (hours + 12) * 3600:
                c[f"pending_{hours}h"] += 1
                continue
            c[f"mature_assigned_{hours}h"] += 1
            c[f"mature_drafted_{hours}h"] += drafted
            if published is not None:
                c[f"mature_confirmed_{hours}h"] += 1
                if (
                    observed_age is None
                    or not hours * 3600 <= observed_age < (hours + 12) * 3600
                    or published + observed_age > now
                ):
                    rating = None
            state = rating or (
                "missing"
                if stage in ("ready", "sending", "confirmed")
                else "no_submission"
            )
            c[f"{state}_{hours}h"] += 1
    return [
        dict(model=m, cohort=h, period=p, arm=a, **c)
        for (m, h, p, a), c in sorted(groups.items())
    ]

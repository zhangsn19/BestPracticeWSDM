"""Choose an exact quota draft without turning the X precheck into a reader rating."""

import math
from dataclasses import replace
from hashlib import sha256

from draft import Draft, QuotaReview
from iterate import record
from note_writer import pair_review
from note_writer.source_records import citation_links
from note_writer.write_note import NO_NOTE_NEEDED, URL_PATTERN

# Provisional lower edge of the existing fresh-score experiment. This is a local
# limit on extra research, not a platform requirement or a fitted CRH threshold.
REVIEW_FLOOR = -0.5
DIRECT = {"direct_evidence", "complete_record"}
PRIMARY = "primary_passage"
EXPANDED = "expanded_primary"
SOURCED = "sourced_primary"
LEGACY_FOCUSED = "focused_primary"  # Queued hashes from older releases still need strict review.
BLIND_GUIDE = (
    "Start from the original post alone. Look for the strongest evidence that the author is right. "
    "Find the issuing authority's actual rule, dated data table, transcript or original record. "
    "If a material error remains, lead with the single missing condition, actual figure or exact "
    "attribution. State who or what qualifies and preserve exceptions. Use the shortest adequate "
    "firsthand citation. Do not infer events from comments or a video preview. Abstain if unsure."
)


def source_gap(audit):
    if audit.get("relation") in ("silence_only", "background_only") or audit.get("claim_review"):
        return None
    if "unreadable" in (audit.get("citation_capture") or {}).values():
        return "unreadable_citation"
    if audit.get("all_citations_checked") is False:
        return "incomplete_citation_check"
    if audit.get("relation") == "unresolved":
        return "unresolved_material"
    return None


def digest(draft):
    return sha256(draft.note.note_text.encode()).hexdigest()


def valid_score(number):
    return type(number) in (int, float) and math.isfinite(number)


def scored(draft):
    return (draft.note is not None and valid_score(draft.score)
            and draft.outcome == ("positive" if draft.score > 0 else "nonpositive"))


def intact(post):
    return not post.unavailable_references and all(
        len(p.media) >= (p.attachment_count or 0)
        for p in (post.post, post.quoted_post, post.in_reply_to_post) if p
    )


def verified_qualification(audit):
    """A limitation needs both an explicit record and independent, grounded claim review."""
    review = audit.get("claim_review") or {}
    return (audit.get("relation") == "documented_limitation" and audit.get("impact") == "qualification"
            and audit.get("supported") is True and audit.get("all_citations_checked") is True
            and audit.get("explicit_spans") is True and audit.get("claim_verdict") == "supported"
            and not audit.get("scope_failure") and not audit.get("citation_mismatch")
            and review.get("subject_match") == "established" and review.get("verdict") == "supported"
            and bool((review.get("material_correction") or "").strip()))


def eligible(draft, route, *, wide):
    if not route or not scored(draft):
        return False
    review = draft.quota_review
    if review and (review.digest != digest(draft) or review.score != draft.score or review.route != route):
        return False
    if review and review.basis == "single_pass":
        grounded = (review.relation in DIRECT or
                    (review.relation == "documented_limitation" and review.verified_qualification is True))
        return (wide and grounded and draft.all_citations_opened
                and review.panel_digest == review.digest
                and review.source_kind in ("firsthand", "attributed_report"))
    if draft.outcome == "positive":
        return True
    if not review:
        return False
    if review.basis == PRIMARY:
        return draft.score >= REVIEW_FLOOR and review.relation in DIRECT
    if review.basis in {EXPANDED, SOURCED}:
        return wide and draft.score < REVIEW_FLOOR and review.relation in DIRECT
    return not wide and review.basis == "quota_fill"


def preference(draft, route):
    """Keep the shortlist order for ties, with direct corrections ahead of indirect context."""
    if draft.outcome == NO_NOTE_NEEDED:
        return (2, 0, 0)
    if not eligible(draft, route, wide=True):
        return (0, 0, 0)
    return (1, int(bool(draft.quota_review and draft.quota_review.relation in DIRECT)), draft.score)


def verify_variant(post, log, draft, policy, hosts, model, verify, *, wide, expand=False, sourced=False,
                   rank_pairs=False):
    if draft.outcome not in ("positive", "nonpositive"):
        return draft, None
    if not scored(draft):
        return Draft("error", generated=draft.generated), None
    note = draft.note
    if (note.post_id != post.post.post_id or not note.trustworthy_sources or not note.misleading_tags
            or not citation_links(note.note_text)
            or not 0 < len(URL_PATTERN.sub("", note.note_text).strip()) <= 280):
        return Draft("invalid", generated=True), None
    extra = wide and draft.outcome == "nonpositive"
    if extra and ((not (expand or sourced) and draft.score < REVIEW_FLOOR) or not intact(post)):
        record(log, event="public_quota_screen", post_id=note.post_id, draft_hash=digest(draft),
               score=draft.score, reason="missing_context" if not intact(post) else "below_review_band")
        return draft, None
    audit = {}
    options = {"model": model} if model else {}
    if extra:
        options.update(final=True, require_primary=True)
    elif rank_pairs:
        options.update(final=True)
    route = verify(post, note, hosts, audit=audit, **options)
    relation = audit.get("relation")
    if extra and not (
        relation in DIRECT and audit.get("all_citations_checked") is True
        and audit.get("supported") is True and audit.get("claim_verdict") == "supported"
        and (audit.get("claim_review") or {}).get("primary_source") in citation_links(note.note_text)
    ):
        route = None
    basis = PRIMARY if extra else ("positive" if draft.score > 0 else "quota_fill")
    if extra and draft.score < REVIEW_FLOOR:
        basis = EXPANDED if expand else SOURCED
    quality = None
    if rank_pairs and route:
        try:
            quality = pair_review.grade(post, note, audit, model)
        except Exception as exc:
            audit["pair_error"] = type(exc).__name__
        if quality is None:
            route = None
    if log is not None:
        record(log, event="public_quota_material_review", post_id=note.post_id, draft_hash=digest(draft),
               score=draft.score, basis=basis, evidence=route, **audit)
    if not route:
        if "pair_error" in audit:
            return Draft("error", generated=True), None
        if "pair_review" in audit:
            return Draft("pair_withheld", generated=True, score=draft.score,
                         revision_focus=pair_review.focus_for_revision(audit)), None
        gap = source_gap(audit) if rank_pairs else None
        target = audit.get("target_claim")
        return Draft("unverified", generated=True, score=draft.score, source_gap=gap,
                     source_target=target if gap and isinstance(target, str) and target.strip()
                     and target in post.post.text else None), None
    review = QuotaReview(digest(draft), draft.score, route, relation, basis, policy, quality)
    return replace(draft, quota_review=review), route


def choose(post, log, variants, hosts, model, verify, *, wide, expand=False, sourced=False, rank_pairs=False):
    """In ranked review an abstention cannot erase an earlier independently verifiable draft."""
    last, _ = variants[-1]
    if last.outcome == NO_NOTE_NEEDED and not (wide and rank_pairs):
        return last, None
    if not wide:
        variants = variants[-1:]
    # Keep every distinct evaluated text, even when a later attempt fails to produce one.
    unique = {}
    for draft, policy in variants:
        if scored(draft):
            unique.setdefault(digest(draft), (draft, policy))
    if not unique:
        return verify_variant(post, log, *variants[-1], hosts, model, verify, wide=wide, expand=expand, sourced=sourced)
    rejected = None
    finalists = []
    for draft, policy in sorted(unique.values(), key=lambda pair: pair[0].score, reverse=True):
        checked, route = verify_variant(post, log, draft, policy, hosts, model, verify,
                                        wide=wide, expand=expand, sourced=sourced, rank_pairs=rank_pairs)
        if route:
            if not rank_pairs:
                return checked, route
            finalists.append((checked, route))
            continue
        if rejected is None or (checked.revision_focus and not rejected.revision_focus):
            rejected = checked
    if finalists:
        return max(finalists, key=lambda pair: pair_review.priority(
            pair[0].quota_review.quality, pair[0].score, 0))
    return rejected, None

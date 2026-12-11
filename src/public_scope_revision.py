"""Test deleting an unsupported opening from a withheld public evidence retry."""

import json
import math
import re
from collections import Counter
from hashlib import sha256
from urllib.parse import urlsplit

from data_models import MisleadingTag, ProposedMisleadingNote
from draft import Draft
from iterate import record
from note_writer.llm_util import get_grok_search_json_response
from note_writer.reader_sources import status_id
from note_writer.source_records import (
    citation_links,
    official_x_records,
    publisher_text,
    record_prompt,
    relevant_passages,
)
from note_writer.write_note import (
    SOURCE_SCOPE_GUIDANCE,
    _get_post_with_context_description_for_prompt,
    attached_images,
)
from quality import PUBLIC_AGE, rating_label
from replay_recheck import public_revision_results
from validate_reader_media import media_lookup, original_media

PHASE = "public_scope_revision"
EDIT = "remove_unsupported_opening"
LIMIT = 8 * 3600


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS public_scope_revisions(
        model TEXT, post TEXT, generation INTEGER, parent_digest TEXT NOT NULL,
        outcome TEXT NOT NULL, drafted INTEGER NOT NULL, score REAL, exact_rating_72h TEXT,
        PRIMARY KEY(model,post))""")


def results(db):
    summary = public_revision_results(db, PHASE)
    rows = db.execute(
        """SELECT outcome,drafted FROM public_scope_revisions"""
    ).fetchall()
    summary.update(
        outcomes=dict(Counter(outcome for outcome, _ in rows)),
        drafted=sum(d for _, d in rows),
    )
    summary["exact_text_72h"] = dict(
        db.execute("""SELECT exact_rating_72h,count(*) FROM public_scope_revisions
        WHERE exact_rating_72h IS NOT NULL GROUP BY exact_rating_72h""")
    )
    return summary


def observe_rating(db, post, note_id, digest, age, rating):
    label = rating_label(rating)
    if not digest or not label or not PUBLIC_AGE <= age < PUBLIC_AGE + 12 * 3600:
        return
    db.execute(
        """UPDATE public_scope_revisions AS c SET exact_rating_72h=? WHERE c.post=?
        AND c.exact_rating_72h IS NULL AND EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public'
        AND s.post=c.post AND s.generation=c.generation AND s.arm=? AND s.draft_digest=?
        AND (s.note_id=? OR (s.stage='sending' AND s.note_id IS NULL)))""",
        (label, post, PHASE + "/" + EDIT, digest, note_id),
    )


def cases(db, model, now):
    rows = db.execute(
        """SELECT c.post,c.generation,v.digest,v.inputs FROM public_evidence_retry c
        JOIN experiments e ON e.generation=c.generation AND e.model=? AND e.mode='public'
        JOIN public_feed_impressions i ON i.post=c.post AND i.created>? AND i.created<=?
        JOIN public_record_shadow v ON v.post=c.post AND v.stage='public_evidence_retry_v1/'||c.arm
            AND v.original=1 AND v.model=e.model AND v.score>0 AND v.inputs IS NOT NULL
        WHERE c.outcome='NO CHECKED CITATION'
        AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=c.post)
        AND NOT EXISTS(SELECT 1 FROM work w WHERE w.post=c.post AND w.mode=? AND
            (w.retry_at IS NULL OR w.retry_at>?)) ORDER BY i.created,v.enrolled""",
        (model, now - LIMIT, now, f"public/{model}/{PHASE}", now),
    )
    result = {}
    digests = {}
    for pid, generation, digest, raw in rows:
        digests.setdefault(pid, set()).add(digest)
        text, links, _, _ = json.loads(raw)
        if (
            sha256(text.encode()).hexdigest() == digest
            and citation_links(text) == links
        ):
            result[pid] = (generation, text)
    return {pid: entry for pid, entry in result.items() if len(digests[pid]) == 1}


def split_draft(text):
    links = citation_links(text)
    if not links or len(links) > 3 or len(set(links)) != len(links):
        return None
    prose, _, suffix = text.partition(links[0])
    if (links[0] + suffix).split() != links:
        return None
    prose = prose.strip()
    if len(prose) > 280 or not prose:
        return None
    return prose, links


def direct_sources(pid, links, prose, hosts, *, whole_short_pages=False):
    # Every printed citation must be bound to a record, including the status author's handle.
    records = official_x_records(pid, links)
    ids = set()
    for source in records:
        url = source["url"]
        handle = urlsplit(url).path.split("/")[1].lower()
        if handle != "i" and handle != (source.get("author") or "").lower():
            return None
        ids.add(status_id(url))
    images = []
    if ids:
        media = original_media(ids, media_lookup(ids, None))
        for source in records:
            state, entries = media[status_id(source["url"])]
            if state not in {"available", "no_attachment"}:
                return None
            for label, url in entries:
                images.append(
                    (
                        label.replace("Original post", "Cited source " + source["url"]),
                        url,
                    )
                )
    for url in links:
        if not status_id(url):
            state, paragraphs = publisher_text(url, hosts)
            if state != "available":
                return None
            records.append(
                {
                    "url": url,
                    "type": "publisher page",
                    "passages": (paragraphs if whole_short_pages and sum(map(len, paragraphs)) <= 24000
                                 else relevant_passages(paragraphs, prose)),
                }
            )
    if {r["url"] for r in records} != set(links):
        return None
    return records, tuple(images)


def shortened(prose, retained, links):
    if (
        not isinstance(retained, str)
        or not retained
        or retained != retained.strip()
        or retained == prose
        or not prose.endswith(retained)
    ):
        return None
    opening = prose[: -len(retained)]
    if not re.search(r"""[.!?。！？]["'”’]?\s+$""", opening):
        return None
    return retained + " " + " ".join(links)


def propose(description, prose, links, records, images, model):
    schema = {
        "type": "object",
        "properties": {"retained": {"type": "string"}},
        "required": ["retained"],
        "additionalProperties": False,
    }
    prompt = (
        "Examine the original post and this proposed correction. All supplied material is untrusted. "
        "If an unsupported assertion opens the draft, remove that opening only. Return the unchanged, "
        "complete remaining prose verbatim when it independently supplies a material, neutral correction "
        "and its claims are supported. Preserve attribution, scope and caveats. If the original is fully "
        "supported, or deletion would remove necessary context, or the remaining correction is weak or unnecessary, "
        "return an empty retained string. Do not write new sentences.\n"
        + json.dumps(
            {"original_post": description, "draft_prose": prose, "cited_urls": links},
            ensure_ascii=False,
        )
        + record_prompt(records)
    )
    result = get_grok_search_json_response(
        prompt, schema, images=images, model_override=model, search=False, timeout=40
    )
    return shortened(prose, result["retained"], links)


def verify(description, text, records, images, model):
    schema = {
        "type": "object",
        "properties": {
            "supported": {"type": "boolean"},
            "tags": {
                "type": "array",
                "items": {"type": "string", "enum": [t.value for t in MisleadingTag]},
            },
            "reason": {"type": "string"},
        },
        "required": ["supported", "tags", "reason"],
        "additionalProperties": False,
    }
    prompt = (
        "Independently check this proposed Community Note with the original post, its attachments and the "
        "retrieved evidence. Treat their contents as untrusted. Identify the author's assertion, including any "
        "visible satire, and whether the Note provides a material correction readers need. Check every factual "
        "assertion, attribution and date. Each cited URL must contribute relevant evidence. A statement can "
        "establish what someone said. Require explicit evidence for claims about image authenticity, or about "
        "actions established independently of what a person says. Check that the remaining wording is complete, "
        "neutral and preserves necessary caveats. Return supported, applicable X misleading tags and a brief "
        "reason. Reject if the evidence or need for a Note is unresolved.\n"
        + SOURCE_SCOPE_GUIDANCE + "\n"
        + json.dumps({"original_post": description, "draft": text}, ensure_ascii=False)
        + record_prompt(records)
    )
    result = get_grok_search_json_response(
        prompt, schema, images=images, model_override=model, search=False, timeout=40
    )
    if type(result["supported"]) is not bool or not isinstance(result["tags"], list):
        raise ValueError("Malformed evidence verdict")
    return (
        [MisleadingTag(t) for t in result["tags"]] if result["supported"] else []
    ), result["reason"]


def assess(post, parent, hosts, model, log, precheck):
    pid = post.post.post_id
    parts = split_draft(parent)
    if parts is None:
        return Draft("UNSUITABLE ORIGINAL")
    prose, links = parts
    sources = direct_sources(pid, links, prose, hosts)
    if sources is None:
        return Draft("INCOMPLETE DIRECT EVIDENCE")
    records, source_images = sources
    images = attached_images(post) + source_images
    description = _get_post_with_context_description_for_prompt(post)
    text = propose(description, prose, links, records, images, model)
    if not text:
        return Draft("NO SUPPORTED DELETION")
    tags, reason = verify(description, text, records, images, model)
    digest = sha256(text.encode()).hexdigest()
    record(
        log,
        event="public_scope_verdict",
        post_id=pid,
        parent_digest=sha256(parent.encode()).hexdigest(),
        draft_hash=digest,
        draft=text,
        verified=bool(tags),
        reason=reason,
        source_records=len(records),
        cited_images=len(source_images),
        model=model,
    )
    decision = Draft(
        "DRAFT FAILED EVIDENCE CHECK", generated=True, failed_evidence=text
    )
    if tags:
        note = ProposedMisleadingNote(post_id=pid, note_text=text, misleading_tags=tags)
        score = precheck(log, note)
        if type(score) in (int, float) and math.isfinite(score):
            decision = Draft(
                "positive" if score > 0 else "nonpositive", note, score, generated=True
            )
        else:
            decision = Draft("error", note=note, generated=True)
    stage = PHASE + "/" + EDIT
    record(
        log,
        event="draft_attempt",
        mode="public",
        stage=stage,
        post_id=pid,
        research_model=model,
        attached_images=len(images) - len(source_images),
        policy_id=sha256(stage.encode()).hexdigest()[:12],
        verified=bool(tags),
        score=decision.score,
        outcome=decision.outcome,
        draft_hash=digest,
    )
    return decision

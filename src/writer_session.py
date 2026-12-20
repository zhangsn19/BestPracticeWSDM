"""Optional, account-independent helpers for a bounded public session."""

import json
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
from urllib.parse import urlsplit

from cnapi.get_api_eligible_posts import personal_feed
from draft import Draft
from iterate import evaluate, record
from note_writer.direct_draft import propose_from_sources
from note_writer.draft_language import check_language, currency_risk
from note_writer.source_records import citation_links
from quota_selection import intact, valid_score


@dataclass
class Session:
    sources: dict = field(default_factory=dict)
    used: set = field(default_factory=set)


current = ContextVar("writer_session", default=None)


class AuditStop(RuntimeError):
    """A write was confirmed. Never retry that write after an audit failure."""


def read_sources(path):
    # Non-contest only. Input URLs are untrusted leads, never proof or an approval.
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON mapping of post IDs to source URLs")
    for pid, urls in data.items():
        if (
            not re.fullmatch(r"[0-9]{1,20}", pid)
            or not isinstance(urls, list)
            or not urls
        ):
            raise ValueError("Invalid source mapping")
        for url in urls:
            if (
                not isinstance(url, str)
                or len(url) > 2048
                or not url.startswith("https://")
            ):
                raise ValueError("Expected HTTPS source URLs")
            parts = urlsplit(url)
            if not parts.hostname or parts.netloc != parts.hostname:
                raise ValueError("Invalid source host")
    return {pid: tuple(dict.fromkeys(urls))[:2] for pid, urls in data.items()}


@contextmanager
def activate(*, personal_language=None, sources=None):
    if personal_language is not None and not re.fullmatch(
        r"all|[a-z]{2}", personal_language
    ):
        raise ValueError("Invalid personal feed language")
    if sources is not None and personal_language is None:
        raise ValueError("External source files require a personal feed")
    session = Session(read_sources(sources) if sources is not None else {})
    token = current.set(session)
    feed = personal_feed.set(personal_language)
    # Set once before creating the worker pools. Worker threads do not inherit ContextVars.
    flags = (
        "NOTE_RANKED_ONCE",
        "NOTE_PANEL_RECOVERY",
        "NOTE_SOURCE_FIRST",
        "NOTE_SAVE_DRAFTS",
        "NOTE_RECOVER_EVIDENCE",
        "NOTE_NEWS_LOOKUP",
        "NOTE_BROAD_NEWS",
        "NOTE_GLM_REVIEW",
    )
    original = {name: os.environ.get(name) for name in flags}
    try:
        os.environ.update(dict.fromkeys(flags, "1"))
        yield session
    finally:
        for name, value in original.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        personal_feed.reset(feed)
        current.reset(token)


def language_ok(item, draft, log):
    author, prose = item.post.text, draft.note.note_text
    if currency_risk(author, prose):
        reason = "mixed_currency"
    elif not check_language(author, prose):
        reason = "language_not_confirmed"
    else:
        return True
    record(
        log,
        event="draft_language_hold",
        post_id=item.post.post_id,
        reason=reason,
        draft_hash=sha256(prose.encode()).hexdigest(),
    )
    return False


def direct(item, log, urls, model, blocked):
    """Produce an independently verified, scored contender. No publication authority."""
    if not urls or not intact(item):
        return None
    pid = item.post.post_id
    note = propose_from_sources(item, urls, model=model)
    if (
        not note
        or note.post_id != pid
        or not set(urls).intersection(citation_links(note.note_text))
    ):
        return None
    digest = sha256(note.note_text.encode()).hexdigest()
    if (pid, digest) in blocked:
        return None
    score = evaluate(log, note)
    if not valid_score(score):
        return None
    outcome = "positive" if score > 0 else "nonpositive"
    metadata = {
        "post_id": pid,
        "draft_hash": digest,
        "outcome": outcome,
        "score": score,
    }
    record(
        log,
        event="draft_attempt",
        mode="public",
        stage="direct_sources",
        verified=True,
        **metadata,
    )
    if os.getenv("NOTE_SAVE_DRAFTS") == "1":
        record(
            log.with_name("draft-previews.jsonl"),
            event="draft_preview",
            note_text=note.note_text,
            misleading_tags=[tag.value for tag in note.misleading_tags],
            **metadata,
        )
    return Draft(outcome, note, score, True)


def confirm(results, note_id, note, log):
    digest = sha256(note.note_text.encode()).hexdigest()
    row = next(
        (
            r
            for r in results
            if str(r.get("note_id")) == str(note_id)
            and r.get("post_id") == note.post_id
        ),
        {},
    )
    matched = row.get("draft_matches") is True and row.get("digest") == digest
    passed = matched and row.get("verdict") == "approved"
    record(
        log,
        event="writer_receipt_check",
        post_id=note.post_id,
        note_id=str(note_id),
        matched=matched,
        passed=passed,
        reason=row.get("reason"),
    )
    if not passed:
        raise AuditStop("Submission recorded, stopping session to inspect its receipt")

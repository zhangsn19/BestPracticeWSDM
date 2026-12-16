from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ProposedNote(BaseModel):
    post_id: str
    note_text: str
    trustworthy_sources: bool = True


class MisleadingTag(str, Enum):
    factual_error = "factual_error"
    manipulated_media = "manipulated_media"
    outdated_information = "outdated_information"
    missing_important_context = "missing_important_context"
    disputed_claim_as_fact = "disputed_claim_as_fact"
    misinterpreted_satire = "misinterpreted_satire"
    other = "other"


class ProposedMisleadingNote(ProposedNote):
    misleading_tags: List[MisleadingTag]


class Media(BaseModel):
    media_key: str
    media_type: str
    url: Optional[str] = None
    preview_image_url: Optional[str] = None
    height: Optional[int] = None
    width: Optional[int] = None
    duration_ms: Optional[int] = None
    view_count: Optional[int] = None


class Post(BaseModel):
    post_id: str
    author_id: str
    author_username: Optional[str] = None
    author_name: Optional[str] = None
    created_at: datetime
    impression_count: int | None = None
    attachment_count: int | None = None
    text: str
    media: List[Media]


class UnavailableReference(BaseModel):
    relation: Literal["quoted", "replied_to"]
    post_id: str


class PostWithContext(BaseModel):
    post: Post
    # Transient search lead for the researcher only. Never part of a receipt or evidence digest.
    probe_record_url: str | None = Field(default=None, exclude=True)
    quoted_post: Optional[Post] = None
    in_reply_to_post: Optional[Post] = None
    unavailable_references: list[UnavailableReference] = []
    # From the note requests on this post (un-vetted user input). Available as optional research leads.
    # note_request_suggestions: [{"suggestion_id": str, "suggestion": str, "source_link": str}]
    note_request_suggestions: List[Dict[str, Any]] = []
    # suggested_source_links_with_counts: [{"url": str, "count": str}]
    suggested_source_links_with_counts: List[Dict[str, Any]] = []


ABSTENTION_REASONS = (
    "no_checkable_claim",
    "already_accurate",
    "context_sufficient",
    "opinion_or_satire",
    "other",
)


def normalize_abstention_reason(value: object) -> str:
    """Keep free text and invalid or missing gateway fields out of the audit log."""
    return value if isinstance(value, str) and value in ABSTENTION_REASONS else "unspecified"


class NoteResult(BaseModel):
    failure_site: Optional[str] = None
    draft: Optional[str] = None
    note: Optional[ProposedMisleadingNote] = None
    refusal: Optional[str] = None
    error: Optional[str] = None
    post: Optional[PostWithContext] = None
    context_description: Optional[str] = None
    abstention_reason: Optional[str] = None

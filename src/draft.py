"""Evidence and evaluation result for one competition research attempt."""

from __future__ import annotations

from dataclasses import dataclass

from data_models import ProposedMisleadingNote


@dataclass(frozen=True)
class QuotaReview:
    """A publication candidate's review, bound to one exact draft and X evaluation."""

    digest: str
    score: float
    route: str
    relation: str | None
    basis: str
    policy: str
    quality: float | None = None
    verified_qualification: bool = False
    panel_digest: str | None = None
    source_kind: str | None = None


@dataclass
class Draft:
    outcome: str
    note: ProposedMisleadingNote | None = None
    score: float | None = None
    generated: bool = False
    failed_evidence: str | None = None
    research_urls: tuple[str, ...] = ()
    all_citations_opened: bool = False
    scored_revision: Draft | None = None
    abstention_reason: str | None = None
    quota_review: QuotaReview | None = None
    revision_focus: str | None = None
    source_gap: str | None = None
    source_target: str | None = None
    evidence: dict | None = None

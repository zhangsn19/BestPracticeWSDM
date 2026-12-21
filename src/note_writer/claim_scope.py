"""Validate the scope of a correction in the existing material review."""
import re
from urllib.parse import urlsplit

from note_writer.citation_support import (
    STRING,
    blocks,
    contains_excerpt,
    display_key,
    excerpt_key,
    object_schema,
    prose_only,
    span_end,
)
from note_writer.source_records import citation_links

GUIDANCE = (
    " Use natural language matching the original author's language. Keep names, handles, technical "
    "abbreviations and genuine quotations intact. Remove stray translation fragments. "
    "Check each clause separately, including relative clauses and implications. Keep the useful "
    "verified part and omit unsupported inferences. A photo's origin does not establish another "
    "person's attendance, experience, intent or absence. Attribute statements to the account that "
    "made them. A display name alone does not authenticate a real-world identity. "
    "A program, series or family label can describe a specific member. For a disputed name, "
    "seek the issuing organization's description of the relationship and the exact item involved. "
    "Do not infer exclusion from a broader name or an omitted name. "
    "Absence in a clip or report cannot prove an event never happened. Limit observations to "
    "what is visible in this recording. To deny the event require an independent explicit record. "
    "Do not use chatbot answers as evidence of external facts. Follow their underlying sources. "
    "For an edit allegation, require a reliable source explicitly identifying the alteration of "
    "this exact asset. A different shot, pose, crop or participant list cannot prove an edit. "
    "For missing credit, cite the creator's original work and attribute their account of reuse "
    "only when it refers to this repost. Do not infer theft, intent or lack of permission. "
)

REVIEW = (
    GUIDANCE + "Set fluent true only if the wording is idiomatic and matches the original author's "
    "own language, ignoring links, quotations and source language. Check event dates, procedural "
    "stage and uncertainty. A different vote, earlier forecast or later update cannot by itself "
    "show the original account was wrong. Do not correct claims the author never made. "
    "For reported speech, first check whether the report is accurate. The source of an "
    "underlying claim or a different person's circumstances alone do not contradict the "
    "speaker's statement. A draft that merely explains how the statement could be true is background. "
    "For a compound attribution confirm each attributed detail occurs in the cited source. "
    "Do not apply a cause to a second event merely because the source mentions both. "
    "An announced or ongoing action does not establish that it was completed. "
    "Do not import an extra cause from the original post. Support counts do not resolve claims "
    "about motives or merit unless the post actually claims a distribution of support. "
    "Divide the entire Note prose excluding URLs into consecutive verbatim spans, including punctuation. "
    "Use one scope_checks item per atomic assertion. Separate provenance from conclusions about a person. "
    "kind is personal_conduct for claims about what someone did, knew or experienced, including negatives; "
    "media_edit for assertions about alterations; attribution for faithful accounts of authorship or "
    "what a source reports; otherwise fact. Use basis explicit_record only for text directly establishing "
    "the precise assertion for the same subject and occasion. For media_edit require an explicit finding "
    "about the very same image or recording. Never treat a visual comparison alone as explicit_record. "
    "Use direct_observation for facts directly visible, inference for conclusions without direct proof. "
    "For each attribution, check that the source actually quotes or reports that speaker. "
    "Reject an inferred statement of knowledge or a legal conclusion broader than the specific "
    "question addressed in the source. When the post only describes an earlier event, do not "
    "assume the author claims it justified a later event. "
    "Give exact printed source URLs used for each span, with a continuous verbatim excerpt per source "
    "in the source language (empty excerpt only for direct observation). For a rejected draft use [] if needed."
)

CHECK = object_schema({
    "span": STRING,
    "kind": {"type": "string", "enum": ["personal_conduct", "media_edit", "attribution", "fact"]},
    "basis": {"type": "string", "enum": ["explicit_record", "direct_observation", "inference"]},
    "evidence": {"type": "array", "items": object_schema({"url": STRING, "excerpt": STRING})},
})


class OpenedPages(list):
    """The gateway can supply actual page bodies alongside its ordinary URL trace."""
    def __init__(self):
        super().__init__()
        self.bodies = {}
        self.prior_urls = ()


def mixed_fragment(text, original, *, for_rewrite=False):
    """Flag stray script fragments, keeping named or quoted terms from the post intact."""
    prose = prose_only(text)
    plain = re.sub(r'「[^」]+」|『[^』]+』|“[^”]+”|"[^"]+"|@[\w]+', " ", prose)
    # An unexpected change of alphabet within a Latin word can survive both
    # JSON validation and the model's own fluency check.
    if not re.search(r"[\u0400-\u052f]", original) and re.search(
        r"[a-zA-Z]{2,}[\u0400-\u052f]{2,}[a-zA-Z]{2,}", plain
    ):
        return True
    # A new script next to Latin prose could also be a legitimate name. Ask
    # for an idiomatic rendering once but let the substantive review decide.
    if (for_rewrite and not re.search(r"[ぁ-ヿ一-鿿\u0400-\u052f]", original)
            and re.search(r"[A-Za-z]{2,}[ぁ-ヿ一-鿿\u0400-\u052f]{2,}", plain)):
        return True
    if not re.search(r"[\u3040-\u30ff]", prose):
        return False
    return any(m.group() not in original for m in re.finditer(
        r"(?<![A-Za-z])[a-z]{2,}(?: +[a-z]{2,})+(?![A-Za-z])", plain))


def chatbot_link(url):
    parsed = urlsplit(url)
    return (parsed.hostname in {"x.com", "www.x.com", "twitter.com", "www.twitter.com"}
            and parsed.path.lower().startswith("/grok/status/"))


def rejection(draft, result, records, opened):
    if result.get("fluent") is not True:
        return "language"
    checks = result.get("scope_checks")
    if not isinstance(checks, list) or not checks:
        return "missing_scope"
    links = set(citation_links(draft))
    if links and all(chatbot_link(link) for link in links):
        return "chatbot_only"
    sources = {r["url"]: [excerpt_key(s) for _, s in blocks(r)] for r in records}
    for url, body in opened.bodies.items():
        sources.setdefault(url, []).append(excerpt_key(body))
    used = set()
    prose, cursor = display_key(prose_only(draft)), 0
    for check in checks:
        if not isinstance(check, dict) or not isinstance(check.get("span"), str):
            return "invalid_span"
        span = display_key(check["span"])
        end = span_end(prose, cursor, span)
        if end is None:
            return "invalid_span"
        cursor = end
        kind, basis = check.get("kind"), check.get("basis")
        if kind not in CHECK["properties"]["kind"]["enum"] or basis not in ("explicit_record", "direct_observation"):
            return "unsupported_inference"
        if basis == "direct_observation" and re.search(
                r"\b(?:never|did not|was not|were not|didn’t|didn't|wasn't|weren't)\b", span, re.I
        ) and not re.search(r"\b(?:shown|visible|seen|depicted|recorded)\b", span, re.I):
            return "unsupported_inference"
        sensitive = kind in ("personal_conduct", "media_edit")
        if sensitive and basis != "explicit_record":
            return "missing_direct_record"
        evidence = check.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            return "missing_source"
        for entry in evidence:
            if not isinstance(entry, dict) or not isinstance(entry.get("excerpt"), str):
                return "invalid_evidence"
            url, excerpt = entry.get("url"), excerpt_key(entry["excerpt"])
            if not isinstance(url, str) or url not in links:
                return "uncited_source"
            if basis == "explicit_record" and not excerpt:
                return "missing_excerpt"
            if (sensitive or (excerpt and url in sources)) and not any(
                    contains_excerpt(s, excerpt) for s in sources.get(url, ())):
                return "unmatched_excerpt"
            used.add(url)
    if prose[cursor:] not in ("", ".", "。"):
        return "incomplete_scope"
    if used != links:
        return "unused_citation"
    return None

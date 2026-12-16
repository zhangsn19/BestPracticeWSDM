"""Validate the scope of a correction in the existing material review."""
import re

from note_writer.citation_support import STRING, blocks, normalized, object_schema, prose_only
from note_writer.source_records import citation_links

GUIDANCE = (
    " Use natural language matching the original author's language. Keep names, handles, technical "
    "abbreviations and genuine quotations intact. Remove stray translation fragments. "
    "Check each clause separately, including relative clauses and implications. Keep the useful "
    "verified part and omit unsupported inferences. A photo's origin does not establish another "
    "person's attendance, experience, intent or absence. Attribute statements to the account that "
    "made them. A display name alone does not authenticate a real-world identity. "
    "For an edit allegation, require a reliable source explicitly identifying the alteration of "
    "this exact asset. A different shot, pose, crop or participant list cannot prove an edit. "
    "For missing credit, cite the creator's original work and attribute their account of reuse "
    "only when it refers to this repost. Do not infer theft, intent or lack of permission. "
)

REVIEW = (
    GUIDANCE + "Set fluent true only if the wording is idiomatic, with no accidental code switching. "
    "Divide the entire Note prose excluding URLs into consecutive verbatim spans, including punctuation. "
    "Use one scope_checks item per atomic assertion. Separate provenance from conclusions about a person. "
    "kind is personal_conduct for claims about what someone did, knew or experienced, including negatives; "
    "media_edit for assertions about alterations; attribution for faithful accounts of authorship or "
    "what a source reports; otherwise fact. Use basis explicit_record only for text directly establishing "
    "the precise assertion for the same subject and occasion. For media_edit require an explicit finding "
    "about the very same image or recording. Never treat a visual comparison alone as explicit_record. "
    "Use direct_observation for facts directly visible, inference for conclusions without direct proof. "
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


def mixed_fragment(text, original):
    """Flag new unquoted lower-case prose embedded in Japanese, excluding links and handles."""
    prose = prose_only(text)
    if not re.search(r"[\u3040-\u30ff]", prose):
        return False
    plain = re.sub(r'「[^」]+」|『[^』]+』|“[^”]+”|"[^"]+"|@[\w]+', " ", prose)
    return any(m.group() not in original for m in re.finditer(
        r"(?<![A-Za-z])[a-z]{2,}(?: +[a-z]{2,})+(?![A-Za-z])", plain))


def rejection(draft, result, records, opened):
    if result.get("fluent") is not True:
        return "language"
    checks = result.get("scope_checks")
    if not isinstance(checks, list) or not checks:
        return "missing_scope"
    links = set(citation_links(draft))
    sources = {r["url"]: [normalized(s) for _, s in blocks(r)] for r in records}
    for url, body in opened.bodies.items():
        sources.setdefault(url, []).append(normalized(body))
    used = set()
    remaining = prose_only(draft)
    for check in checks:
        if not isinstance(check, dict) or not isinstance(check.get("span"), str):
            return "invalid_span"
        span = normalized(check["span"])
        if not span or not remaining.startswith(span):
            return "invalid_span"
        remaining = remaining[len(span):].lstrip()
        kind, basis = check.get("kind"), check.get("basis")
        if kind not in CHECK["properties"]["kind"]["enum"] or basis not in ("explicit_record", "direct_observation"):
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
            url, excerpt = entry.get("url"), normalized(entry["excerpt"])
            if not isinstance(url, str) or url not in links:
                return "uncited_source"
            if basis == "explicit_record" and not excerpt:
                return "missing_excerpt"
            if sensitive or (excerpt and url in sources):
                if not any(excerpt in s for s in sources.get(url, ())):
                    return "unmatched_excerpt"
            used.add(url)
    if remaining:
        return "incomplete_scope"
    if used != links:
        return "unused_citation"
    return None

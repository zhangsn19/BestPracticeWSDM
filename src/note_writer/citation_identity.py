"""Check suspected partial paths against observed URLs before drafting."""

from hashlib import sha256
from urllib.parse import urlsplit

from note_writer.citation_support import normalized, page_capture


def fingerprint(url):
    return sha256(url.encode()).hexdigest()[:16]


def plain_page(url):
    try:
        parts = urlsplit(url)
        if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                or parts.port not in (None, 443) or "?" in url or "#" in url
                or "\\" in url or any(c.isspace() or ord(c) < 32 for c in url)
                or any(segment in (".", "..") for segment in parts.path.split("/"))):
            return None
        return parts
    except ValueError:
        return None


def longer_pages(url, observed):
    part = plain_page(url)
    if not part or not part.path or part.path.endswith("/"):
        return []
    matches = set()
    for other in observed:
        if not other.startswith(url) or other == url:
            continue
        page = plain_page(other)
        if not page or page.netloc != part.netloc:
            continue
        suffix = page.path[len(part.path):]
        # Keep sibling IDs, section indexes and ordinary file variants separate.
        if suffix and suffix[0].isalnum() and "/" in suffix.rstrip("/"):
            matches.add(other)
    return sorted(matches)


def resolve_sources(sources, opened, previous, subject, model, audit):
    """Only replace a partial path when one observed alternative contains the quote."""
    opened, previous = set(opened), set(previous)
    resolved = []
    for source in sources:
        url = source["url"]
        trace = {"url_hash": fingerprint(url), "opened": url in opened}
        audit.append(trace)
        candidates = longer_pages(url, previous if url in opened else previous | opened)
        if not candidates:
            resolved.append(source)
            continue
        trace["alternatives"] = [fingerprint(u) for u in candidates]
        # A shorter path may be a real, distinct document. Never silently switch
        # away from a readable page, even if its text is inconvenient.
        if page_capture(url, subject, model):
            trace["action"] = "kept_readable"
            resolved.append(source)
            continue
        if len(candidates) != 1:
            trace["action"] = "ambiguous"
            return None
        alternative = candidates[0]
        capture = page_capture(alternative, subject, model)
        quote = normalized(source["support"])
        if not capture or not quote or not any(quote in normalized(p) for p in capture["passages"]):
            trace["action"] = "unconfirmed"
            return None
        trace["action"] = "restored_and_rechecked"
        resolved.append(dict(source, url=alternative))
    return resolved

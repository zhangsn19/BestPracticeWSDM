"""Build an independent public evidence cache; match eligible posts entirely on-device."""

import html
import json
import re
import unicodedata
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from urllib.parse import urlsplit
from xml.etree import ElementTree

import requests

from data_models import MisleadingTag, ProposedMisleadingNote

FEED = "https://fullfact.org/feed/"
SITEMAP = "https://fullfact.org/sitemap.xml"
PREFIX_PATTERN = r"^(?:(?:breaking(?: news)?|just in|news alert|update)\s*:\s*)"
CITATION = re.compile(r"https?://\S+", re.IGNORECASE)
# These forms require visual identity, context beyond the text, or attribution of a quotation.
CONTEXTUAL = re.compile(
    r'["“”‘’]|\b(this|these|today|yesterday|tomorrow|now|last (?:week|month|year)|'
    r"video|footage|clip|image|photo|pictured|satire|fake|rumou?r|hoax|debunked)\b",
    re.IGNORECASE,
)
# Curated policies, each with a precise interpretation independent of feed data.
LITERAL = "case-and-whitespace"
PUNCTUATION = "terminal-period"
NEWS_PREFIX = "news-prefix-and-period"


class StructuredReviews(HTMLParser):
    def __init__(self):
        super().__init__()
        self.buffer = None
        self.reviews = []

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("type") == "application/ld+json":
            self.buffer = []

    def handle_data(self, data):
        if self.buffer is not None:
            self.buffer.append(data)

    def handle_endtag(self, tag):
        if tag != "script" or self.buffer is None:
            return
        raw = "".join(self.buffer)
        self.buffer = None
        try:
            nodes = [json.loads(raw)]
        except ValueError:
            return
        while nodes:
            node = nodes.pop()
            if isinstance(node, list):
                nodes.extend(node)
            elif isinstance(node, dict):
                if node.get("@type") == "ClaimReview":
                    self.reviews.append(node)
                else:
                    nodes.extend(node.values())


def article_url(url):
    if not isinstance(url, str):
        return False
    parts = urlsplit(url)
    return (
        parts.scheme == "https"
        and parts.netloc == "fullfact.org"
        and not parts.query
        and not parts.fragment
    )


def read_public(url):
    if not article_url(url):
        raise ValueError("Outside public evidence source")
    # All URLs originate from this publisher's feed. No search terms or post URLs leave this process.
    response = requests.get(url, timeout=(5, 15), allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Unexpected publisher response")
    return response.content


def entries(raw, source):
    parser = StructuredReviews()
    parser.feed(raw.decode("utf-8"))
    for row in parser.reviews:
        claim = row.get("claimReviewed", "")
        correction = (row.get("reviewRating") or {}).get("alternateName", "")
        # Require an explicit negative verdict AND the publisher's explanation.
        verdict = re.fullmatch(
            r"(?:False|Incorrect|This is false|This is incorrect)\.\s+(.+)",
            correction.strip(),
            re.IGNORECASE | re.DOTALL,
        )
        if (
            not verdict
            or not claim
            or row.get("url", "").rstrip("/") != source.rstrip("/")
        ):
            continue
        text = " ".join(html.unescape(verdict[1]).split())
        if not (12 <= len(text) <= 265) or any(
            x in text for x in ("<", ">", "#", "://")
        ):
            continue
        try:
            published = datetime.fromisoformat(row["datePublished"]).date().isoformat()
        except (KeyError, ValueError):
            continue
        yield {
            "claim": html.unescape(claim),
            "correction": text,
            "url": source,
            "published": published,
        }


def archive_links(raw, since):
    root = ElementTree.fromstring(raw)
    recent = []
    for item in root.findall("{*}url"):
        url = item.findtext("{*}loc") or ""
        modified = (item.findtext("{*}lastmod") or "")[:10]
        if (
            modified >= since
            and article_url(url)
            and len(urlsplit(url).path.strip("/").split("/")) >= 2
        ):
            recent.append((modified, url))
    return sorted(recent, reverse=True)


def refresh(db, *, include_archive=False):
    db.execute("""CREATE TABLE IF NOT EXISTS evidence (
        url TEXT, claim TEXT, correction TEXT, published TEXT, PRIMARY KEY(url,claim))""")
    tree = ElementTree.fromstring(read_public(FEED))
    urls = {(elem.text or "").strip(): None for elem in tree.findall(".//item/link")}
    if include_archive:
        db.execute(
            "CREATE TABLE IF NOT EXISTS fetched (url TEXT PRIMARY KEY, modified TEXT)"
        )
        seen = dict(db.execute("SELECT url, modified FROM fetched"))
        since = (datetime.now(UTC).date() - timedelta(days=35)).isoformat()
        try:
            recent = archive_links(read_public(SITEMAP), since)
        except (requests.RequestException, ValueError, ElementTree.ParseError):
            recent = []
        for modified, url in recent:
            if seen.get(url) != modified:
                urls[url] = modified
            if len(urls) >= 45:
                break
    processed = failed = 0
    for url, modified in urls.items():
        if not article_url(url):
            continue
        try:
            articles = list(entries(read_public(url), url))
        except (requests.RequestException, ValueError):
            failed += 1
            continue
        with db:
            db.execute("DELETE FROM evidence WHERE url=?", (url,))
            db.executemany(
                "INSERT OR REPLACE INTO evidence VALUES(:url,:claim,:correction,:published)",
                articles,
            )
            if modified:
                db.execute(
                    "INSERT OR REPLACE INTO fetched VALUES(?,?)", (url, modified)
                )
        processed += 1
    if not processed:
        raise RuntimeError("Public corpus refresh unavailable")
    return processed, failed


def normal(text, policy):
    text = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    if policy == NEWS_PREFIX:
        text = re.sub(PREFIX_PATTERN, "", text)
    if policy in {PUNCTUATION, NEWS_PREFIX}:
        text = text.removesuffix(".")
    return text


def match(post, corpus, policy=LITERAL):
    if post.quoted_post or post.in_reply_to_post or post.post.media:
        return None
    text = post.post.text.strip()
    if (
        len(text.split()) < 6
        or CONTEXTUAL.search(text)
        or CITATION.search(text)
        or "?" in text
    ):
        return None
    key = normal(text, policy)
    matches = [entry for entry in corpus if key == normal(entry["claim"], policy)]
    if len(matches) != 1:
        return None
    entry = matches[0]
    # Keep both time references bounded; do not transplant a correction to an older claim.
    if (
        abs(
            (
                post.post.created_at.date()
                - datetime.fromisoformat(entry["published"]).date()
            ).days
        )
        > 30
    ):
        return None
    prose = "Full Fact reports: " + entry["correction"]
    if len(prose) > 280:
        return None
    return ProposedMisleadingNote(
        post_id=post.post.post_id,
        note_text=prose + "\n" + entry["url"],
        misleading_tags=[MisleadingTag.factual_error],
    )


def propose(parent, history, feedback):
    tried = {row["challenger"] for row in history}
    return next(
        (p for p in (PUNCTUATION, NEWS_PREFIX) if p != parent and p not in tried), None
    )

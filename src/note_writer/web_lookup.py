"""Web discovery only. The reader must open and verify each publisher page."""
import re
from html.parser import HTMLParser
from threading import Event, Lock
from time import monotonic
from urllib.parse import parse_qs, urlencode

import urllib3

from note_writer.news_lookup import _publisher

_gate = Lock()
_suspended = Event()
_next_request = 0.0
_DENIED = re.compile(
    r"(?:403 |429 )?(?:forbidden|captcha|access denied|too many requests|just a moment|"
    r"verify you are human|unfortunately, bots use duckduckgo too)[.!…\s]*$",
    re.IGNORECASE,
)


class _Results(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = {}
        self.denied = False
        self.skip_tag = ""
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        if self.depth:
            self.depth += tag == self.skip_tag
            return
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if (any(c.startswith("anomaly-modal") for c in classes)
                or attrs.get("id") in {"challenge-form", "captcha"}
                or "anomaly.js" in (attrs.get("action") or "")):
            self.denied = True
        # Sponsored results can also have a result__a inside their container.
        if {"result--ad", "result__ad", "result--sponsored", "result__snippet"}.intersection(classes):
            self.skip_tag, self.depth = tag, 1
            return
        if tag != "a" or "result__a" not in classes or len(self.links) >= 4:
            return
        url = (attrs.get("href") or "").split("#", 1)[0]
        if re.match(r"^(?:(?:https:)?//(?:html\.)?duckduckgo\.com)?/l/\?", url):
            targets = parse_qs(url.partition("?")[2]).get("uddg", [])
            if len(targets) != 1:
                return
            url = targets[0].split("#", 1)[0]
        host = _publisher(url)
        if host and host != "duckduckgo.com" and not host.endswith(".duckduckgo.com"):
            self.links.setdefault(host, url)

    def handle_endtag(self, tag):
        if self.depth and tag == self.skip_tag:
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth and _DENIED.match(data.strip()):
            self.denied = True


def available() -> bool:
    return not _suspended.is_set()


def lookup(query: str) -> list[str]:
    from note_writer.paratera import read_page

    global _next_request
    query = query.strip()[:180]
    if not query or not available() or not _gate.acquire(timeout=52):
        return []
    try:
        # Space request starts across workers without serializing the reads.
        if _suspended.wait(max(0, _next_request - monotonic())):
            return []
        _next_request = monotonic() + 3
    finally:
        _gate.release()

    try:
        url = "https://html.duckduckgo.com/html/?" + urlencode({"q": query})
        html = read_page(url, "", index=True)
        # The reader returns None on HTTP denials as well as transport errors.
        results = _Results()
        results.feed(html or "")
        results.close()
        if not html or results.denied:
            _suspended.set()
            return []
        return list(results.links.values())
    except (AssertionError, ValueError, OSError, urllib3.exceptions.HTTPError):
        _suspended.set()
        return []

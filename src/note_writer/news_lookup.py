"""News discovery only. The article reader must fetch and verify every lead."""
import re
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.parse import urlencode, urljoin, urlsplit
from xml.etree import ElementTree

import requests
import urllib3


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.href = None
        self.links = {}

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href = dict(attrs).get("href")
            if self.href:
                self.links.setdefault(self.href, [])

    def handle_endtag(self, tag):
        if tag == "a":
            self.href = None

    def handle_data(self, data):
        if self.href:
            self.links[self.href].append(data)


def words(text):
    return set(re.findall(r"[^\W_]{3,}", text.casefold()))


def article(item, *, recovery=False):
    from note_writer.paratera import read_page
    home, title = item
    try:
        origin = urlsplit(home)
        if origin.scheme != "https" or not origin.hostname or origin.netloc != origin.hostname:
            return None
        html = read_page(home, "", index=True)
        if not html:
            return None
        links = Links()
        links.feed(html)
        target = words(title)
        # Headlines in scripts without word boundaries can be one token.
        compact = re.sub(r"[\W_]+", "", title.casefold()) if recovery else ""
        best, match = 0, None
        for href, labels in links.links.items():
            url = urljoin(home, href).split("#")[0]
            dest = urlsplit(url)
            if dest.scheme != "https" or dest.netloc != origin.netloc or len(dest.path) < 5:
                continue
            if recovery and not _publisher(url):
                continue
            if len(compact) >= 8 and compact in re.sub(r"[\W_]+", "", "".join(labels).casefold()):
                return url
            overlap = len(target & words(" ".join(labels) + " " + dest.path))
            score = overlap / max(1, len(target))
            if overlap >= 3 and score >= 0.52 and score > best:
                best, match = score, url
        return match
    except (ValueError, AssertionError, TypeError, requests.RequestException):
        return None


def _google_news(query, locale=None):
    if not query.strip():
        return []
    try:
        lang, region = locale or ("en", "US")
        # Google canonicalizes e.g. ja-JP to ja with a redirect, which is disabled.
        hl = f"{lang}-{region}" if lang in {"en", "zh", "pt"} else lang
        edition = lang
        if lang == "zh":
            edition = "zh-Hant" if region in {"HK", "TW"} else "zh-Hans"
        elif lang == "pt":
            edition = "pt-419" if region == "BR" else "pt-150"
        elif lang == "es" and region != "ES":
            hl = edition = "es-419"
        params = {"q": query[:180], "hl": hl, "gl": region, "ceid": f"{region}:{edition}"}
        with requests.get("https://news.google.com/rss/search", params=params, timeout=6,
                          stream=True, allow_redirects=False) as response:
            if response.status_code != 200:
                return []
            data = response.raw.read(512000, decode_content=True)
        if b"<!DOCTYPE" in data.upper():
            return []
        items = {}
        direct = {}
        for item in ElementTree.fromstring(data).findall("./channel/item"):
            source = item.find("source")
            if source is not None and source.get("url"):
                home = source.get("url")
                if locale:
                    host = _publisher(home, home=True)
                    if not host:
                        continue
                    url = (item.findtext("link") or "").split("#", 1)[0]
                    if _publisher(url) == host:
                        direct.setdefault(home, url)
                items.setdefault(home, (item.findtext("title") or "").rsplit(" - ", 1)[0])
            if len(items) >= (4 if locale else 5):
                break

        def resolve(item):
            return direct.get(item[0]) or article(item, recovery=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            return [url for url in pool.map(resolve if locale else article, items.items()) if url]
    except (ElementTree.ParseError, urllib3.exceptions.HTTPError, OSError, ValueError, LookupError,
            requests.RequestException):
        return []


def lookup(query):
    return _google_news(query)


_REGIONS = {
    "ar": "EG", "bn": "IN", "de": "DE", "el": "GR", "en": "US", "es": "ES",
    "fa": "IR", "fr": "FR", "he": "IL", "hi": "IN", "id": "ID", "it": "IT",
    "ja": "JP", "ko": "KR", "mr": "IN", "ms": "MY", "nl": "NL", "pl": "PL",
    "pt": "BR", "ru": "RU", "ta": "IN", "te": "IN", "th": "TH", "tr": "TR",
    "uk": "UA", "ur": "PK", "vi": "VN", "zh": "CN",
}


def _locale(query, language):
    lang, _, region = (language or "").strip().lower().replace("_", "-").partition("-")
    if lang not in _REGIONS:
        scripts = (
            ("ja", "[ぁ-ヿ]"), ("ko", "[가-힣]"), ("zh", "[一-鿿]"), ("hi", r"[\u0900-\u097f]"),
            ("ar", r"[\u0600-\u06ff]"), ("ru", r"[\u0400-\u04ff]"), ("he", "[א-ת]"), ("th", "[ก-๛]"),
        )
        lang = next((code for code, pattern in scripts if re.search(pattern, query)), "en")
        region = ""
    if lang == "zh" and region == "hant":
        region = "tw"
    return lang, region.upper() if re.fullmatch("[a-z]{2}", region) else _REGIONS[lang]


def _publisher(url, *, home=False):
    """Filter leads. The pinned reader still checks public DNS, TLS and each redirect."""
    if not url or len(url) > 2048 or re.search(r'[\s\\<>"\x00-\x1f]', url):
        return None
    try:
        dest = urlsplit(url)
        host = dest.hostname or ""
    except ValueError:
        return None
    if (dest.scheme != "https" or dest.netloc.lower() != host
            or not re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,}", host)
            or dest.path.startswith("//") or (not home and not dest.path.strip("/"))
            or re.search(r"(?:^|\.)(?:bing\.com|msn\.com|news\.google\.com|localhost|internal|local)$", host)):
        return None
    return host


class _Headlines(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = {}

    def handle_starttag(self, tag, attrs):
        if tag != "a" or len(self.links) >= 4:
            return
        attrs = dict(attrs)
        if "title" in (attrs.get("class") or "").split():
            url = (attrs.get("href") or "").split("#", 1)[0]
            if host := _publisher(url):
                self.links.setdefault(host, url)


def recovery_lookup(query: str, *, language: str = "") -> list[str]:
    """Discover up to four article leads. Never pass search text to the verifier."""
    from note_writer.paratera import read_page

    query = query.strip()[:180]
    if not query:
        return []
    lang, region = _locale(query, language)
    params = urlencode({"q": query, "setlang": f"{lang}-{region}", "cc": region})
    # Bing News headline links go straight to publishers even for older stories.
    try:
        html = read_page("https://www.bing.com/news/search?" + params, "", index=True)
        if html:
            results = _Headlines()
            results.feed(html)
            if results.links:
                return list(results.links.values())
    except (AssertionError, ValueError, OSError, urllib3.exceptions.HTTPError):
        pass
    return _google_news(query, locale=(lang, region))

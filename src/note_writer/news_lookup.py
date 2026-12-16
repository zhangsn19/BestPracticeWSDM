"""News discovery only. The article reader must fetch and verify every lead."""
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import re
from urllib.parse import urljoin, urlsplit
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


def article(item):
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
        best, match = 0, None
        for href, labels in links.links.items():
            url = urljoin(home, href).split("#")[0]
            dest = urlsplit(url)
            if dest.scheme != "https" or dest.netloc != origin.netloc or len(dest.path) < 5:
                continue
            overlap = len(target & words(" ".join(labels) + " " + dest.path))
            score = overlap / max(1, len(target))
            if overlap >= 3 and score >= 0.52 and score > best:
                best, match = score, url
        return match
    except (ValueError, AssertionError, TypeError, requests.RequestException):
        return None


def lookup(query):
    if not query.strip():
        return []
    try:
        params = dict(q=query[:180], hl="en-US", gl="US", ceid="US:en")
        with requests.get("https://news.google.com/rss/search", params=params, timeout=6,
                          stream=True, allow_redirects=False) as response:
            if response.status_code != 200:
                return []
            data = response.raw.read(512000, decode_content=True)
        if b"<!DOCTYPE" in data.upper():
            return []
        items = {}
        for item in ElementTree.fromstring(data).findall("./channel/item"):
            source = item.find("source")
            if source is not None and source.get("url"):
                items.setdefault(source.get("url"), (item.findtext("title") or "").rsplit(" - ", 1)[0])
            if len(items) >= 5:
                break
        with ThreadPoolExecutor(max_workers=4) as pool:
            return [url for url in pool.map(article, items.items()) if url]
    except (ElementTree.ParseError, urllib3.exceptions.HTTPError, OSError, ValueError, requests.RequestException):
        return []

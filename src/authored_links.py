"""Recover external destinations X supplies for short links in author or reference text."""

import re
from urllib.parse import urlsplit

from cnapi.get_api_eligible_posts import (
    _fetch_posts_eligible_for_notes,
    _parse_posts_eligible_response,
)

SHORT_URL = re.compile(r"https://t\.co/[A-Za-z0-9]+")
X_HOSTS = ("x.com", "twitter.com", "twimg.com", "t.co")


def destinations(tweet):
    note = tweet.get("note_tweet") or {}
    text = note.get("text") or tweet["text"]
    visible = set(SHORT_URL.findall(text))
    links = {}
    for source in (tweet, note):
        for entity in (source.get("entities") or {}).get("urls") or ():
            short = entity.get("url")
            if short not in visible or entity.get("media_key"):
                continue
            target = entity.get("unwound_url") or entity.get("expanded_url")
            if not isinstance(target, str) or re.search(r"[\s<>\\]", target):
                continue
            try:
                parts = urlsplit(target)
                host = (parts.hostname or "").rstrip(".")
            except ValueError:
                continue
            if (
                parts.scheme not in {"https", "http"}
                or not host
                or parts.username is not None
            ):
                continue
            if not any(host == h or host.endswith("." + h) for h in X_HOSTS):
                links[short] = target
    return links


def expanded_case(context, by_post):
    updates = {}
    targets = set()
    for role in ("post", "quoted_post", "in_reply_to_post"):
        post = getattr(context, role)
        if post is None:
            continue
        mapping = by_post.get(post.post_id, {})
        used = {s: mapping[s] for s in SHORT_URL.findall(post.text) if s in mapping}
        if used:
            targets.update(used.values())
            text = SHORT_URL.sub(lambda m, urls=used: urls.get(m[0], m[0]), post.text)
            updates[role] = post.model_copy(update={"text": text})
    if updates:
        return context.model_copy(update=updates), targets


def link_destinations(raw):
    return {
        tweet["id"]: destinations(tweet)
        for tweet in [
            *(raw.get("data") or []),
            *((raw.get("includes") or {}).get("tweets") or []),
        ]
    }


def formal_cases():
    raw = _fetch_posts_eligible_for_notes(
        100, test_mode=False, include_link_entities=True
    )
    if not raw.get("data") and (
        raw.get("errors") or (raw.get("meta") or {}).get("result_count") != 0
    ):
        raise ValueError(
            "No identifiable formal feed page for the authored-link comparison"
        )
    by_post = link_destinations(raw)
    page = _parse_posts_eligible_response(raw)
    return page, {
        p.post.post_id: case for p in page if (case := expanded_case(p, by_post))
    }

"""Find source URLs from older helpful notes about different posts using a dated full-text index."""

import argparse
import json
import os
import re
import sqlite3
import unicodedata
from contextlib import closing
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urldefrag, urlsplit

from quality import rating_label
from rating_lag import statuses, tables
from source_history import SHORTENERS, URL

WORD = re.compile(r"[^\W_]{2,}", re.UNICODE)


def tokens(text):
    clean = URL.sub(" ", unicodedata.normalize("NFKC", text).casefold())
    return WORD.findall(clean)


def citation_urls(text):
    links = []
    for raw in URL.findall(text):
        try:
            url = urldefrag(raw.rstrip(".,;!?")).url
            parts = urlsplit(url)
            host = (parts.hostname or "").lower()
            if (
                parts.scheme not in {"https", "http"}
                or "." not in host
                or parts.username
                or parts.password
                or host in SHORTENERS
                or not parts.path.strip("/")
                and not parts.query
            ):
                continue
        except ValueError:
            continue
        if url not in links:
            links.append(url)
    return links


def build(db, notes, history, available):
    midnight = datetime.combine(available, time.min, UTC)
    cutoff = int((midnight - timedelta(hours=48)).timestamp() * 1000)
    helpful = set()
    for row in history:
        if rating_label(row["firstNonNMRStatus"]) != "CRH":
            continue
        stamp = row["timestampMillisOfFirstNonNMRStatus"]
        if stamp and int(row["createdAtMillis"]) <= int(stamp) < cutoff:
            helpful.add(row["noteId"])
    db.executescript("""
        CREATE VIRTUAL TABLE notes USING fts5(body, post UNINDEXED, links UNINDEXED,
                                              tokenize='unicode61 remove_diacritics 0');
        CREATE VIRTUAL TABLE terms USING fts5vocab(notes, 'row');
        CREATE TABLE metadata(as_of TEXT, indexed INTEGER);
    """)
    count = 0
    with db:
        for row in notes:
            nid = row["noteId"]
            if nid not in helpful:
                continue
            helpful.remove(nid)
            if (
                row["classification"] != "MISINFORMED_OR_POTENTIALLY_MISLEADING"
                or int(row["createdAtMillis"]) >= cutoff
                or not row["tweetId"].isdecimal()
            ):
                continue
            links = citation_urls(row["summary"])
            body = tokens(row["summary"])
            if not links or not body:
                continue
            db.execute(
                "INSERT INTO notes(body,post,links) VALUES(?,?,?)",
                (" ".join(body), row["tweetId"], json.dumps(links)),
            )
            count += 1
        db.execute("INSERT INTO notes(notes) VALUES('optimize')")
        db.execute("INSERT INTO metadata VALUES(?,?)", (available.isoformat(), count))
    return count


class SourceIndex:
    def __init__(self, db):
        self.db = db
        day, self.count = db.execute("SELECT as_of,indexed FROM metadata").fetchone()
        self.as_of = datetime.combine(date.fromisoformat(day), time.min, UTC)

    def lookup(self, post, method="rank"):
        if post.post.created_at < self.as_of:
            return []
        context = [p for p in (post.post, post.quoted_post, post.in_reply_to_post) if p]
        excluded = {p.post_id for p in context}
        excluded.update(r.post_id for r in getattr(post, "unavailable_references", ()))
        return self.search([p.text for p in context], excluded, method)

    def search(self, texts, excluded, method):
        hits = self.matching_notes(texts, excluded)
        return rank_urls([(pid, urls) for pid, urls, _ in hits], method)

    def matching_notes(self, texts, excluded):
        query_terms = list(dict.fromkeys(t for text in texts for t in tokens(text)))[
            :800
        ]
        if len(query_terms) < 2:
            return []
        placeholders = ",".join("?" for _ in query_terms)
        rare = [
            t
            for (t,) in self.db.execute(
                f"""SELECT term FROM terms WHERE term IN ({placeholders})
                    AND doc<=? ORDER BY doc,term LIMIT 10""",
                (*query_terms, max(2, self.count // 100)),
            )
        ]
        if len(rare) < 2:
            return []
        expression = " OR ".join('"' + w + '"' for w in rare)
        marks = ",".join("?" for _ in excluded)
        rows = self.db.execute(
            f"""SELECT body,post,links FROM notes WHERE notes MATCH ?
                AND post NOT IN ({marks}) ORDER BY rank,rowid LIMIT 40""",
            (expression, *sorted(excluded)),
        )
        return [
            (pid, json.loads(links), body)
            for body, pid, links in rows
            if len(set(body.split()).intersection(rare)) >= 2
        ]


def rank_urls(hits, method):
    if method not in {"rank", "repeat"}:
        raise ValueError("Unknown citation ranking method")
    sources = {}
    votes = {}
    for rank, (post, links) in enumerate(hits, 1):
        for url in links:
            sources.setdefault(url, post)
            votes.setdefault(url, {}).setdefault(post, 1 / (5 + rank))
    ordered = list(sources)
    if method == "repeat":
        ordered.sort(key=lambda u: -sum(votes[u].values()))
    return [(sources[url], url) for url in ordered[:3]]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--as-of", type=date.fromisoformat, required=True)
    cli.add_argument("--snapshot", type=date.fromisoformat, required=True)
    cli.add_argument("--notes", type=Path, nargs="+", required=True)
    cli.add_argument("--status", type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.as_of > args.snapshot:
        cli.error("The retrieval date must be on or before the source snapshot")
    rows = tables(
        args.notes,
        {"noteId", "tweetId", "classification", "summary", "createdAtMillis"},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        NamedTemporaryFile(dir=args.output.parent, suffix=".sqlite3") as temp,
        closing(sqlite3.connect(temp.name)) as db,
    ):
        n = build(db, rows, statuses(args.status), args.as_of)
        os.link(temp.name, args.output)
    print(
        json.dumps(
            {
                "indexed": n,
                "as_of": args.as_of.isoformat(),
                "snapshot": args.snapshot.isoformat(),
            }
        )
    )

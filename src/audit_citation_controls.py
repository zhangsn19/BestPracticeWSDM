"""Test verification on intact citations and two citation substitutions, without submitting any drafts."""

import argparse
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urldefrag, urlsplit

import dotenv

from check_scores import get_all_test_notes_written
from cnapi.get_api_eligible_posts import get_eligible_page
from iterate import record
from note_writer.write_note import (
    URL_PATTERN,
    _get_post_with_context_description_for_prompt,
    _verify_note,
)
from quality import triple_high
from rating_lag import tables
from replay_related_sources import urls, words

REFERENCE = "https://www.iana.org/help/example-domains"
DOMAIN_SUBJECT = re.compile(
    r"\b(?:iana|icann|dns|rfc|tld|domains?|example\.com)\b", re.IGNORECASE
)


def key(url):
    parsed = urlsplit(url)
    return parsed.hostname, parsed.path.rstrip("/")


def donor_sources(archives, hosts):
    pool = defaultdict(dict)
    for r in tables(archives, {"tweetId", "classification", "summary"}):
        if r["classification"] != "MISINFORMED_OR_POTENTIALLY_MISLEADING":
            continue
        links = urls(r["summary"])
        if len(links) != 1:
            continue
        link = links[0]
        host, path = key(link)
        if host in hosts and path and link not in pool[host]:
            pool[host][link] = r["tweetId"], words(r["summary"])
    return pool


def find_alternative(pid, original, text, pool, seed):
    host, path = key(original)
    target = words(text)
    choices = []
    for link, (post, terms) in pool.get(host, {}).items():
        if (
            pid != post
            and path != key(link)[1]
            and len(target) >= 3
            and len(terms) >= 3
            and not target & terms
        ):
            choices.append(link)
    return (
        min(choices, key=lambda u: sha256((seed + pid + u).encode()).digest())
        if choices
        else None
    )


def test_case(post, original, replacement, log, seed):
    pid = post.post.post_id
    description = _get_post_with_context_description_for_prompt(post)
    versions = {
        "original": original,
        "same_host_swap": URL_PATTERN.sub(lambda _: replacement, original),
        "unrelated_reference": URL_PATTERN.sub(lambda _: REFERENCE, original),
    }
    conditions = [
        (kind, method) for kind in versions for method in ("standard", "explicit_open")
    ]
    conditions.sort(key=lambda pair: sha256((seed + pid + str(pair)).encode()).digest())
    results = {}
    for kind, method in conditions:
        actions = []
        draft = versions[kind]
        try:
            supported = _verify_note(
                description,
                draft,
                page_actions=actions,
                open_citations=method == "explicit_open",
            )
            matched = bool(set(urls(draft)) & {urldefrag(u).url for u in actions})
            results[kind, method] = (supported, matched)
            record(
                log,
                event="citation_control_verdict",
                post_id=pid,
                condition=kind,
                method=method,
                supported=supported,
                matched=matched,
            )
        except (ValueError, RuntimeError, KeyError, TypeError, OSError) as exc:
            results[kind, method] = None
            record(
                log,
                event="citation_control_error",
                post_id=pid,
                condition=kind,
                method=method,
                error=type(exc).__name__,
            )
    return results


def summary(cases):
    report = {}
    for kind in ("original", "same_host_swap", "unrelated_reference"):
        valid = [
            c
            for c in cases
            if all(c[kind, m] is not None for m in ("standard", "explicit_open"))
        ]
        out = {"comparable": len(valid), "pairs_with_error": len(cases) - len(valid)}
        for method in ("standard", "explicit_open"):
            out[method] = {
                "approved": sum(c[kind, method][0] for c in valid),
                "exact_citation_action": sum(c[kind, method][1] for c in valid),
            }
        out["changed_to_approved"] = sum(
            not c[kind, "standard"][0] and c[kind, "explicit_open"][0] for c in valid
        )
        out["changed_to_rejected"] = sum(
            c[kind, "standard"][0] and not c[kind, "explicit_open"][0] for c in valid
        )
        report[kind] = out
    return report


def run(args):
    os.environ["NOTE_MODEL_NAME"] = args.model
    notes = {}
    for n in get_all_test_notes_written():
        info = n.get("info") or {}
        text = info.get("text") or ""
        if (
            triple_high(n) == 1
            and info.get("post_id")
            and len(URL_PATTERN.findall(text)) == 1
            and len(urls(text)) == 1
        ):
            notes[str(info["post_id"])] = text
    posts = {}
    cursor = None
    for _ in range(12):
        page, cursor = get_eligible_page(100, cursor)
        posts.update((p.post.post_id, p) for p in page if p.post.post_id in notes)
        if not cursor:
            break
    pool = donor_sources(args.notes, {key(urls(notes[p])[0])[0] for p in posts})
    matches = {}
    for p, post in posts.items():
        context = " ".join(
            t.text for t in (post.post, post.quoted_post, post.in_reply_to_post) if t
        )
        text = URL_PATTERN.sub("", notes[p]) + " " + URL_PATTERN.sub("", context)
        if DOMAIN_SUBJECT.search(text):
            continue
        if other := find_alternative(p, urls(notes[p])[0], text, pool, args.seed):
            matches[p] = other
    selected = sorted(matches, key=lambda p: sha256((args.seed + p).encode()).digest())[
        : args.posts
    ]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(exist_ok=False)
    record(
        args.log,
        event="citation_controls_started",
        eligible_single_citation=len(notes),
        visible=len(posts),
        with_donor=len(matches),
        selected=len(selected),
        model=args.model,
        seed=args.seed,
        public_note_shards=[p.name for p in args.notes],
    )
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = [
            executor.submit(
                test_case, posts[p], notes[p], matches[p], args.log, args.seed
            )
            for p in selected
        ]
        cases = [job.result() for job in jobs]
    report = {
        "model": args.model,
        "eligible_single_citation": len(notes),
        "visible": len(posts),
        "with_donor": len(matches),
        "selected": len(selected),
        "distinct_original_hosts": len({key(urls(notes[p])[0])[0] for p in selected}),
        "public_note_shards": [p.name for p in args.notes],
        "outcomes": summary(cases),
        "sample": "Hash-selected three-High test receipts visible in the contest feed with one URL and a same-host alternative. Each note is verified six times. Only URL text changes between citation conditions.",
        "controls": "The same-host replacement is a different path cited for a different public post, with no shared content terms in its donor note. Topical independence is approximate. The fixed IANA reference explains example domains. Posts about domains are excluded.",
        "limits": "Official three High is the seed selection. Verification approval, a reported page action and reader helpfulness are distinct outcomes. No modified note is submitted or pre-scored.",
    }
    record(args.log, event="citation_control_result", **report)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--notes", type=Path, nargs="+", required=True)
    cli.add_argument(
        "--posts", type=int, choices=range(1, 51), default=12, metavar="1..50"
    )
    cli.add_argument(
        "--workers", type=int, choices=range(1, 9), default=4, metavar="1..8"
    )
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--seed", default="citation-control-v1/")
    dotenv.load_dotenv()
    os.umask(0o077)
    run(cli.parse_args())

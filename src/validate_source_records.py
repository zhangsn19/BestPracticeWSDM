"""Check an archived draft with and without directly retrieved text at intact and substituted citations."""

import argparse
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import requests

from diagnose_reader_media import archived_drafts, rejected_cases
from iterate import record
from note_writer.reader_sources import fetch_excerpt, status_id
from note_writer.source_records import (
    citation_links,
    citation_url,
    publisher_text,
    records_for,
    x_texts,
)
from note_writer.write_note import URL_PATTERN, _verify_note
from replay_related_sources import words
from validate_reader_media import media_lookup, original_media
from validate_reader_verifier import description

ARMS = ("links", "records")
CONDITIONS = ("intact", "substituted")


def donor_for(nid, texts, owners):
    original = citation_links(texts[nid])
    terms = words(texts[nid])
    ids = {sid for url in original if (sid := status_id(url))} | {owners[nid]}
    choices = []
    for other, text in texts.items():
        links = citation_links(text)
        if (
            owners[other] == owners[nid]
            or len(links) != len(original)
            or set(links) & set(original)
            or terms & words(text)
            or any(status_id(url) in ids | {owners[other]} for url in links)
        ):
            continue
        choices.append(other)
    return min(
        choices,
        key=lambda other: sha256((nid + "/" + other).encode()).digest(),
        default=None,
    )


def compare(nid, target, text, donor, desc, images, posts, pages):
    versions = {"intact": text}
    if donor is not None:
        links = iter(citation_links(donor))
        versions["substituted"] = URL_PATTERN.sub(
            lambda m: next(links) + m.group()[len(citation_url(m.group())) :], text
        )
    inputs = {
        kind: records_for(
            target,
            citation_links(version),
            URL_PATTERN.sub(" ", text),
            posts,
            pages,
        )
        for kind, version in versions.items()
    }
    row = {
        kind: {
            "urls": len(set(citation_links(version))),
            "sources_returned": len(inputs[kind]),
            "source_types": dict(Counter(r["type"] for r in inputs[kind])),
            "verdicts": {},
        }
        for kind, version in versions.items()
    }
    calls = sorted(
        ((kind, arm) for kind in versions for arm in ARMS),
        key=lambda x: sha256((nid + "/" + "/".join(x)).encode()).digest(),
    )
    for kind, arm in calls:
        try:
            row[kind]["verdicts"][arm] = _verify_note(
                desc,
                versions[kind],
                images=images,
                source_records=inputs[kind] if arm == "records" else (),
            )
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            row[kind]["verdicts"][arm] = type(exc).__name__
    return row


def summarize(cases):
    result = {}
    for kind in CONDITIONS:
        available = [
            c["conditions"][kind] for c in cases if kind in c.get("conditions", {})
        ]
        finished = [
            c
            for c in available
            if all(type(v) is bool for v in c["verdicts"].values())
            and set(c["verdicts"]) == set(ARMS)
        ]
        paired = [c for c in finished if c["sources_returned"]]
        outcomes = Counter(tuple(c["verdicts"][k] for k in ARMS) for c in paired)
        by_coverage = {}
        for name, rows in (
            (
                "full",
                [
                    c
                    for c in finished
                    if c["urls"] > 0 and c["sources_returned"] == c["urls"]
                ],
            ),
            ("partial", [c for c in finished if 0 < c["sources_returned"] < c["urls"]]),
            ("none", [c for c in finished if not c["sources_returned"]]),
        ):
            by_coverage[name] = {
                "paired": len(rows),
                **{
                    arm + "_accepted": sum(c["verdicts"][arm] for c in rows)
                    for arm in ARMS
                },
            }
        result[kind] = {
            "selected_notes": len(cases),
            "cases_with_context_and_links": len(available),
            "completed_checks": len(finished),
            "paired_with_any_source_text": len(paired),
            "with_text_from_every_url": sum(
                c["sources_returned"] == c["urls"] for c in paired
            ),
            "links_accepted": sum(n for (a, b), n in outcomes.items() if a),
            "records_accepted": sum(n for (a, b), n in outcomes.items() if b),
            "newly_accepted": outcomes[False, True],
            "newly_rejected": outcomes[True, False],
            "by_source_coverage": by_coverage,
        }
    return result


def run(args):
    parent, groups, eligible = rejected_cases(args.parent, args.media_run)
    os.environ["NOTE_MODEL_NAME"] = parent["model"]
    texts = archived_drafts(eligible, args.notes)
    owners = {nid: pid for pid, grp in eligible.items() for nid in grp.values()}
    grades = {nid: label for grp in eligible.values() for label, nid in grp.items()}
    all_targets = {pid for group in groups.values() for pid in group}
    images = (
        original_media(all_targets, media_lookup(all_targets, args.post_lookup))
        if eligible
        else {}
    )
    donors = {nid: donor_for(nid, texts, owners) for nid in texts}
    urls = {u for t in texts.values() for u in citation_links(t)}
    ids = {k for u in urls if (k := status_id(u))}
    web = sorted(u for u in urls if not status_id(u))
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    record(
        args.log,
        event="source_record_sample",
        parents=[args.parent.name, args.media_run.name],
        model=parent["model"],
        snapshot=parent["snapshot"],
        selected=eligible,
        donors=donors,
        web_hosts=sorted(args.web_host),
    )
    posts = x_texts(ids)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pages = dict(
            zip(
                web,
                pool.map(lambda u: publisher_text(u, set(args.web_host)), web),
                strict=True,
            )
        )

        def fetch_target(pid):
            try:
                post = fetch_excerpt(
                    "https://x.com/i/status/" + pid, verify_status_id=True
                )
                return description(pid, post["excerpt"]) if post else None
            except (ValueError, TypeError, requests.RequestException):
                return None

        contexts = dict(zip(eligible, pool.map(fetch_target, eligible), strict=True))

        def check(nid):
            pid = owners[nid]
            row = {"note_id": nid, "post_id": pid, "grade": grades[nid]}
            if not contexts[pid] or not images[pid][1]:
                return dict(row, outcome="target_input_unavailable")
            return dict(
                row,
                conditions=compare(
                    nid,
                    pid,
                    texts[nid],
                    texts.get(donors[nid]),
                    contexts[pid],
                    images[pid][1],
                    posts,
                    pages,
                ),
            )

        cases = []
        for row in pool.map(check, texts):
            record(args.log, event="source_record_case", **row)
            cases.append(row)
    report = {
        "model": parent["model"],
        "snapshot": parent["snapshot"],
        "parent": args.media_run.name,
        "posts": len(eligible),
        "notes": len(texts),
        "with_matched_donor": sum(v is not None for v in donors.values()),
        "source_coverage": {
            "x_statuses_requested": len(ids),
            "x_statuses_returned": len(posts),
            "distinct_web_urls": len(web),
            "publisher_results": dict(Counter(v[0] for v in pages.values())),
        },
        "groups": {
            label: summarize([r for r in cases if r["grade"] == label])
            for label in ("first_crh", "other")
        },
        "method": "Freeze both drafts and the original-post visuals from completed historic media checks. Replace URL tokens in place with an equal count of citations from a different post whose indexed words and URLs do not overlap. Compare links alone and directly retrieved X text/publisher passages in each condition; blind the checks to the reader label and substitution.",
        "limits": "All drafts were rejected in the prior visual arm. Substitutions are approximate negative controls. Word-overlap-selected passages can omit crucial context. Counts with any source text include incomplete citation sets. Reader impact on fresh submissions is unmeasured.",
    }
    record(args.log, event="source_record_result", **report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "media-run", "log"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--notes", nargs="+", type=Path, required=True)
    cli.add_argument("--post-lookup", type=Path)
    cli.add_argument(
        "--web-host",
        action="append",
        default=[],
        help="Exact HTTPS publisher hostname for this experiment; repeat as needed.",
    )
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    run(cli.parse_args())

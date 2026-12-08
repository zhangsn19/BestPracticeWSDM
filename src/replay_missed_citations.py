"""Test whether directly reading published citations changes support judgments on unsubmitted cases."""

import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from iterate import record
from note_writer.reader_sources import status_id
from note_writer.source_records import publisher_text, records_for, x_texts
from public_priority_ties import ERRORS
from research_plan import save_plan
from validate_cited_excerpts import choose_donor
from validate_query_support import verify
from validate_source_records import summarize


def material(pid, prose, links, posts, pages):
    states = {}
    allowed = []
    for url in links:
        sid = status_id(url)
        if not sid:
            states[url] = pages[url][0]
        elif sid == pid or sid not in posts:
            states[url] = "target_post" if sid == pid else "no_x_record"
        else:
            handle = urlsplit(url).path.split("/")[1].casefold()
            actual = (posts[sid].get("author") or "").casefold()
            states[url] = "available" if handle in ("i", actual) else "author_mismatch"
        if states[url] == "available":
            allowed.append(url)
    return {
        "links": links,
        "states": states,
        "records": records_for(pid, allowed, prose, posts, pages),
    }


def capture(args):
    if args.sources.exists():
        raise FileExistsError(args.sources)
    raw = args.plan.read_bytes()
    data = json.loads(raw)
    rows = data["rows"]
    if len({r["post"] for r in rows}) != len(rows):
        raise ValueError("Duplicate posts in reference cohort")
    links = {u for r in rows for u in r["links"]}
    ids = {sid for u in links if (sid := status_id(u))}
    posts = x_texts(ids) if ids else {}
    web = sorted(u for u in links if not status_id(u))
    hosts = set(args.web_host)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pages = dict(
            zip(web, pool.map(lambda u: publisher_text(u, hosts), web), strict=True)
        )
    groups = {}
    for offset, split in enumerate(("discovery", "holdout")):
        refs = {r["post"]: (r["note"], r["prose"], r["links"]) for r in rows[offset::2]}
        cases = {}
        for pid, (_, prose, urls) in refs.items():
            donor = choose_donor(pid, refs, refs)
            case = {
                "prose": prose,
                "donor": donor,
                "intact": material(pid, prose, urls, posts, pages),
            }
            if donor:
                case["substituted"] = material(pid, prose, refs[donor][2], posts, pages)
            cases[pid] = case
        groups[split] = cases
    info = {
        "plan_digest": sha256(raw).hexdigest(),
        "snapshot": data["snapshot"],
        "mode": data["mode"],
        "fetched_at": time.time(),
        "selected_hosts": sorted(hosts),
        "groups": groups,
    }
    save_plan(args.sources, info)
    for split, cases in groups.items():
        states = Counter(
            state for c in cases.values() for state in c["intact"]["states"].values()
        )
        print(split, len(cases), dict(states))


def literal_cases(cases):
    """Use one exact, bounded quotation per available case and its previously frozen donor."""
    selected = {}
    for pid, case in cases.items():
        for row in case["intact"]["records"]:
            passages = row.get("passages") or [row.get("text", "")]
            match = next(
                (
                    m
                    for text in passages
                    if (
                        m := re.search(
                            r"(?<!\S)(?:[^\s<>]{1,35}\s+){7}[^\s<>]{1,35}(?!\S)", text
                        )
                    )
                ),
                None,
            )
            if match is None or "http" in match[0].casefold():
                continue
            quote = match[0]
            control = {
                "prose": "The cited source contains the exact phrase "
                + json.dumps(quote, ensure_ascii=False)
                + ".",
                "intact": {"links": [row["url"]], "records": [row]},
            }
            for donor in case.get("substituted", {}).get("records", []):
                body = " ".join(donor.get("passages") or [donor.get("text", "")])
                if (
                    row["url"] != donor["url"]
                    and quote.casefold() not in body.casefold()
                ):
                    control["substituted"] = {
                        "links": [donor["url"]],
                        "records": [donor],
                    }
                    break
            selected[pid] = control
            break
    return selected


def check(pid, case, model, *, repeat_intact=True):
    conditions = {}
    schedule = []
    for kind in ("intact", "substituted"):
        if kind not in case:
            continue
        mat = case[kind]
        conditions[kind] = {
            "urls": len(mat["links"]),
            "sources_returned": len(mat["records"]),
            "verdicts": {},
            "reported_all_opened": {},
        }
        schedule.append((kind, "links"))
        if mat["records"]:
            schedule.append((kind, "records"))
            if kind == "intact" and repeat_intact:
                schedule.append((kind, "repeat_links"))
    schedule.sort(key=lambda item: sha256(("/".join((pid, *item))).encode()).digest())
    for kind, arm in schedule:
        c = conditions[kind]
        mat = case[kind]
        try:
            result = verify(
                case["prose"],
                mat["links"],
                model,
                source_records=mat["records"] if arm == "records" else (),
            )
            verdict = result["verdict"] == "supported"
            c["reported_all_opened"][arm] = result["all_opened"]
        except ERRORS as exc:
            verdict = type(exc).__name__
        if arm == "repeat_links":
            c["repeat_links"] = verdict
        else:
            c["verdicts"][arm] = verdict
    for c in conditions.values():
        if not c["sources_returned"]:
            c["verdicts"]["records"] = c["verdicts"]["links"]
    return {"conditions": conditions}


def summary(cases):
    result = summarize(cases)
    complete = [
        c["conditions"]["intact"]
        for c in cases
        if "repeat_links" in c["conditions"]["intact"]
        and type(c["conditions"]["intact"]["repeat_links"]) is bool
        and all(type(v) is bool for v in c["conditions"]["intact"]["verdicts"].values())
    ]
    result["intact_three_way"] = {
        "paired": len(complete),
        "links_accepted": sum(c["verdicts"]["links"] for c in complete),
        "repeat_links_accepted": sum(c["repeat_links"] for c in complete),
        "records_accepted": sum(c["verdicts"]["records"] for c in complete),
        "links_repeats_disagreed": sum(
            c["repeat_links"] != c["verdicts"]["links"] for c in complete
        ),
        "only_records_accepted": sum(
            c["verdicts"]["records"]
            and not c["repeat_links"]
            and not c["verdicts"]["links"]
            for c in complete
        ),
        "only_records_rejected": sum(
            not c["verdicts"]["records"]
            and c["repeat_links"]
            and c["verdicts"]["links"]
            for c in complete
        ),
    }
    return result


def compare(args):
    raw = args.sources.read_bytes()
    data = json.loads(raw)
    original = data["groups"][args.split]
    cases = literal_cases(original) if args.literal else original
    endpoint = "literal" if args.literal else "historical"
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    args.trace.touch(mode=0o600, exist_ok=False)
    record(
        args.trace,
        event="citation_access_start",
        endpoint=endpoint,
        split=args.split,
        cohort=data["plan_digest"],
        sources=sha256(raw).hexdigest(),
        selected=list(cases),
        model=args.model,
    )
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pid, res in zip(
            cases,
            pool.map(
                lambda p: check(
                    p, cases[p], args.model, repeat_intact=not args.literal
                ),
                cases,
            ),
            strict=True,
        ):
            record(args.trace, event="citation_access_pair", post_id=pid, **res)
            results.append(res)
    report = {
        "split": args.split,
        "snapshot": data["snapshot"],
        "sample_mode": data["mode"],
        "model": args.model,
        "selected": len(cases),
        "cohort_posts": len(original),
        "endpoint": endpoint,
        "source_states": dict(
            Counter(
                s for c in original.values() for s in c["intact"]["states"].values()
            )
        ),
        **summary(results),
        "limits": "Historical reader CRH defines the sample. This is a current-web test of support for the same prose. Repeated link checks measure model variation. Swapped citation sets are approximate negative controls. A returned passage may omit relevant text or media.",
    }
    if args.literal:
        report.pop("intact_three_way")
        report["limits"] = (
            "An exact quotation tests whether the verifier recognizes words in one directly retrieved source. Donor quotations were absent from the supplied donor record. An entire donor page might contain other text. This does not test the broader factual correction or reader helpfulness."
        )
    save_plan(args.output, report)
    record(args.trace, event="citation_access_result", **report)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="task", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--plan", type=Path, required=True)
    f.add_argument("--web-host", nargs="+", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--split", choices=("discovery", "holdout"), required=True)
    c.add_argument("--model", required=True)
    c.add_argument(
        "--literal",
        action="store_true",
        help="Test recognition of short verbatim phrases from the frozen records",
    )
    for name in ("trace", "output"):
        c.add_argument("--" + name, type=Path, required=True)
    for parser in (f, c):
        parser.add_argument("--sources", type=Path, required=True)
        parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = cli.parse_args()
    (capture if args.task == "fetch" else compare)(args)

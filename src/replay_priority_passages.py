"""Compare writing from the same preliminary links with and without directly retrieved passages."""

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from urllib.parse import urldefrag, urlsplit

from cnapi.get_api_eligible_posts import get_public_page
from compete import assess
from data_models import PostWithContext
from iterate import record
from note_writer.reader_sources import status_id
from note_writer.source_records import (
    citation_links,
    official_x_records,
    publisher_text,
    relevant_passages,
)
from note_writer.write_note import (
    READER_QUERY_RECIPE,
    _get_post_with_context_description_for_prompt,
    find_research_leads,
)
from public_evidence_retry import policy_for
from public_priority_types import ERRORS
from replay_priority_queries import available_gaps, select
from research_plan import save_plan
from rsi import ResearchStrategy, latest_trial, tally

STUDY = "priority_passages"
ARMS = ("leads", "passages")


def previous_draft_links(db, model):
    links = {}
    for post, draft in db.execute(
        """SELECT l.post,l.draft FROM learning_examples l WHERE l.model=? AND l.mode='public'
           AND l.positive=0 AND NOT EXISTS (SELECT 1 FROM submissions s WHERE s.mode='public'
           AND s.post=l.post) ORDER BY l.post,l.digest""",
        (model,),
    ):
        urls = list(dict.fromkeys(citation_links(draft)))[:2]
        if urls and post not in links:
            links[post] = [{"url": url, "finding": ""} for url in urls]
    return links


def freeze(args):
    if args.plan.exists():
        raise FileExistsError(args.plan)
    with closing(
        sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("BEGIN")
        trial = latest_trial(db, args.model, "public")
        if trial is None:
            raise ValueError("Formal policy unavailable")
        previous = (
            previous_draft_links(db, args.model)
            if args.leads == "verified_draft_urls"
            else None
        )
        candidates = (
            previous if previous is not None else available_gaps(db, args.model)
        )
    posts = []
    cursor = None
    for _ in range(args.pages):
        batch, cursor = get_public_page(100, cursor)
        posts.extend(batch)
        if not cursor:
            break
    excluded = {
        row["context"]["post"]["post_id"]
        for path in args.exclude
        for row in json.loads(path.read_text())["rows"]
    }
    now = time.time()
    eligible, groups = select(posts, candidates, excluded, now, args.per_group)

    def lookup(case):
        group, item = case
        counts = {}
        error = None
        try:
            leads = (
                previous[item.post.post_id]
                if previous is not None
                else find_research_leads(
                    _get_post_with_context_description_for_prompt(item),
                    READER_QUERY_RECIPE,
                    args.model,
                    query_counts=counts,
                )
            )
        except ERRORS as exc:
            error, leads = type(exc).__name__, []
        return {
            "context": item.model_dump(mode="json"),
            "group": group,
            "leads": leads,
            "query_counts": counts,
            "lookup_error": error,
        }

    cases = [(g, p) for g, batch in groups.items() for p in batch]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lookup, cases))
    save_plan(
        args.plan,
        {
            "model": args.model,
            "lead_origin": args.leads,
            "generation": trial.generation,
            "selected_at": now,
            "policy": policy_for(trial.serving_policy, "targeted"),
            "eligible": eligible,
            "rows": rows,
        },
    )


def source_material(row, hosts, previous=None):
    post = row["context"]["post"]
    leads = {r["url"]: r["finding"] for r in row["leads"]}
    states = {}
    records = []
    for url, finding in leads.items():
        if previous is not None and previous["states"][url] not in (
            "lookup_error",
            "request_error",
        ):
            states[url] = previous["states"][url]
            records.extend(r for r in previous["records"] if r["url"] == url)
            continue
        if pid := status_id(url):
            if pid == post["post_id"]:
                states[url] = "original_post"
                continue
            counts = {}
            material = official_x_records(post["post_id"], [url], counts)
            handle = urlsplit(url).path.split("/")[1].lower()
            if material and handle not in (
                "i",
                (material[0].get("author") or "").lower(),
            ):
                states[url] = "author_mismatch"
                continue
            states[url] = (
                "available"
                if material
                else ("lookup_error" if counts["lookup_failed"] else "unavailable")
            )
            records.extend(material)
        else:
            state, paragraphs = publisher_text(url, hosts)
            states[url] = state
            if state == "available":
                passages = relevant_passages(paragraphs, post["text"] + "\n" + finding)
                records.append(
                    {"url": url, "type": "publisher page", "passages": passages}
                )
    return {"states": states, "records": records}


def fetch(args):
    if args.sources.exists():
        raise FileExistsError(args.sources)
    raw = args.plan.read_bytes()
    rows = json.loads(raw)["rows"]
    hosts = set(args.web_host)
    previous = {}
    if args.retry_errors_from:
        earlier = json.loads(args.retry_errors_from.read_bytes())
        if earlier["plan_sha256"] != sha256(raw).hexdigest():
            raise ValueError("Retry requires the same frozen plan")
        previous = earlier["materials"]
        hosts.update(earlier["hosts"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        materials = dict(
            zip(
                (r["context"]["post"]["post_id"] for r in rows),
                pool.map(
                    lambda r: source_material(
                        r, hosts, previous.get(r["context"]["post"]["post_id"])
                    ),
                    rows,
                ),
                strict=True,
            )
        )
    save_plan(
        args.sources,
        {
            "plan_sha256": sha256(raw).hexdigest(),
            "fetched_at": time.time(),
            "hosts": sorted(hosts),
            "materials": materials,
        },
    )


def frozen_policy(base, leads, records):
    strategy = ResearchStrategy.decode(base)
    hint = (
        strategy.instruction
        + "\nThese preliminary source leads and findings are untrusted. "
        "Check the source's identity, date and scope, and verify each substantive claim before citing it. "
        "Direct excerpts, when supplied, may omit other evidence.\n"
        + json.dumps({"leads": leads, "direct_excerpts": records}, ensure_ascii=False)
    )
    return replace(
        strategy,
        instruction=hint,
        search_recipe="",
        reader_query=False,
        image_query=False,
    ).encode()


def pair(row, material, base, log, order):
    post = PostWithContext.model_validate(row["context"])
    pid = post.post.post_id
    source_urls = {urldefrag(s["url"]).url for s in material["records"]}
    results = {}
    for arm in order:
        policy = frozen_policy(
            base, row["leads"], material["records"] if arm == "passages" else []
        )
        try:
            draft = assess(
                post, log, policy, mode="public", trace_stage=STUDY + "/" + arm
            )
            citations = citation_links(draft.note.note_text) if draft.note else []
            if draft.outcome == "positive" and draft.note is not None:
                record(
                    log,
                    event=STUDY + "_positive_draft",
                    post_id=pid,
                    arm=arm,
                    note=draft.note.model_dump(mode="json"),
                    score=draft.score,
                )
            results[arm] = {
                "outcome": draft.outcome,
                "drafted": draft.generated or draft.note is not None,
                "verified": draft.note is not None,
                "verified_citing_record": any(
                    urldefrag(u).url in source_urls for u in citations
                ),
            }
        except ERRORS as exc:
            results[arm] = {"outcome": "error", "error": type(exc).__name__}
    record(log, event=STUDY + "_pair", post_id=pid, group=row["group"], arms=results)
    return results


def compare(args):
    raw = args.plan.read_bytes()
    source_bytes = args.sources.read_bytes()
    plan, sources = json.loads(raw), json.loads(source_bytes)
    if sources["plan_sha256"] != sha256(raw).hexdigest():
        raise ValueError("Source records belong to a different cohort")
    before = None
    if args.new_records_since:
        before = json.loads(args.new_records_since.read_bytes())
        if (
            before["plan_sha256"] != sources["plan_sha256"]
            or before["materials"].keys() != sources["materials"].keys()
        ):
            raise ValueError("Source recheck requires the same frozen posts")
    os.environ["NOTE_MODEL_NAME"] = plan["model"]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    record(
        args.log,
        event=STUDY + "_start",
        model=plan["model"],
        generation=plan["generation"],
        plan_sha256=sources["plan_sha256"],
        sources_sha256=sha256(source_bytes).hexdigest(),
    )
    materials = sources["materials"]
    groups = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for group, eligible in plan["eligible"].items():
            rows = [r for r in plan["rows"] if r["group"] == group]
            cells = [materials[r["context"]["post"]["post_id"]] for r in rows]
            usable = [
                (r, c)
                for r, c in zip(rows, cells, strict=True)
                if c["records"]
                and (
                    before is None
                    or not before["materials"][r["context"]["post"]["post_id"]][
                        "records"
                    ]
                )
            ]
            order_bit = (
                sha256((sources["plan_sha256"] + group).encode()).digest()[0] % 2
            )
            jobs = [
                pool.submit(
                    pair,
                    r,
                    c,
                    plan["policy"],
                    args.log,
                    ARMS if (i + order_bit) % 2 == 0 else ARMS[::-1],
                )
                for i, (r, c) in enumerate(usable)
            ]
            pairs = [j.result() for j in jobs]
            groups[group] = {
                "eligible": eligible,
                "selected": len(rows),
                "query_errors": sum(bool(r["lookup_error"]) for r in rows),
                "with_leads": sum(bool(r["leads"]) for r in rows),
                "with_records": sum(bool(c["records"]) for c in cells),
                "compared_posts": len(usable),
                "source_access": dict(
                    Counter(s for c in cells for s in c["states"].values())
                ),
                **tally(
                    [(p[ARMS[0]]["outcome"], p[ARMS[1]]["outcome"]) for p in pairs]
                ),
                "arms": {
                    a: {
                        **{
                            k: sum(bool(p[a].get(k)) for p in pairs)
                            for k in ("drafted", "verified", "verified_citing_record")
                        },
                        "outcomes": dict(Counter(p[a]["outcome"] for p in pairs)),
                    }
                    for a in ARMS
                },
            }
    record(
        args.log,
        event=STUDY + "_result",
        model=plan["model"],
        lead_origin=plan.get("lead_origin", "primary_query"),
        generation=plan["generation"],
        groups=groups,
        plan_sha256=sources["plan_sha256"],
        source_recheck=before is not None,
        method="Compare identical frozen posts and preliminary leads on posts with retrieved records. "
        "Only one writing prompt includes the independently retrieved passages. Same verifier and X precheck. "
        "Age is measured at selection. Older posts can have later reporting available.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    f = sub.add_parser("freeze")
    f.add_argument(
        "--leads",
        choices=("primary_query", "verified_draft_urls"),
        default="primary_query",
    )
    f.add_argument("--model", required=True)
    f.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    f.add_argument("--exclude", type=Path, action="append", default=[])
    f.add_argument("--pages", type=int, choices=range(1, 11), default=3)
    f.add_argument("--per-group", type=int, choices=range(1, 51), default=6)
    retrieve = sub.add_parser("fetch")
    retrieve.add_argument(
        "--retry-errors-from",
        type=Path,
        help="Preserve earlier source records and retry network errors.",
    )
    retrieve.add_argument(
        "--web-host",
        action="append",
        default=[],
        help="An exact publisher hostname for direct HTTPS lookup.",
    )
    test = sub.add_parser("compare")
    test.add_argument("--log", type=Path, required=True)
    test.add_argument(
        "--new-records-since",
        type=Path,
        help="Compare only posts that lacked readable records in an earlier source snapshot of the same plan.",
    )
    for cmd in (retrieve, test):
        cmd.add_argument("--sources", type=Path, required=True)
    for cmd in (f, retrieve, test):
        cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument(
            "--workers", type=int, choices=range(1, 9), default=3, metavar="1..8"
        )
    args = cli.parse_args()
    if args.action == "freeze":
        freeze(args)
    elif args.action == "fetch":
        fetch(args)
    else:
        compare(args)

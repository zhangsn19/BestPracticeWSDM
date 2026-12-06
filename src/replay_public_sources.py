"""Audit historical URL retrieval against official test receipts and compare it on unseen drafts."""

import argparse
import json
import os
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import dotenv

import research_plan
import rsi
from check_scores import get_all_test_notes_written
from cnapi.get_api_eligible_posts import get_eligible_page
from iterate import record
from public_source_index import SourceIndex, citation_urls
from quality import triple_high
from replay_related_sources import GUIDANCE, assess_links


def receipt_recall(receipts, matches, visible):
    cited = {}
    for note in receipts:
        info = note.get("info") or {}
        pid = str(info.get("post_id") or note.get("post_id") or "")
        if pid and info.get("text") and triple_high(note) == 1:
            cited[pid] = set(citation_urls(info["text"]))
    common = sorted(cited.keys() & visible)
    leads = {pid: {url for _, url in matches.get(pid, ())} for pid in common}
    matched = [pid for pid in common if leads[pid]]
    unrelated_hits = sum(
        bool(cited[p] & leads[q]) for p in common for q in common if p != q
    )
    pairs = len(common) * (len(common) - 1)
    return {
        "official_posts_with_text": len(cited),
        "visible_official_posts": len(common),
        "visible_official_posts_with_leads": len(matched),
        "with_an_exact_cited_url": sum(bool(cited[p] & leads[p]) for p in matched),
        "different_post_pairs": pairs,
        "different_post_pairs_sharing_an_exact_cited_url": unrelated_hits,
    }


def compare(post, candidates, base, log, seed):
    links = [url for _, url in candidates]
    drafts = assess_links(post, links, base, log, seed)
    cited = {
        arm: bool(d.note and set(citation_urls(d.note.note_text)).intersection(links))
        for arm, d in drafts.items()
    }
    outcomes = {arm: d.outcome for arm, d in drafts.items()}
    record(
        log,
        event="public_source_pair",
        post_id=post.post.post_id,
        outcomes=outcomes,
        drafted={a: d.generated for a, d in drafts.items()},
        cited=cited,
    )
    return drafts, cited


def run(args):
    os.environ["NOTE_MODEL_NAME"] = args.model
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        trial = rsi.latest_trial(db, args.model)
        if not trial:
            raise ValueError("Missing qualification policy")
        eligible = {
            r[0]
            for r in db.execute(
                """
            SELECT post FROM work WHERE mode=:work AND retry_at IS NULL
            EXCEPT SELECT post FROM submissions WHERE mode='test'
            EXCEPT SELECT post FROM quality_assignments WHERE generation=:gen AND mode='test'
            EXCEPT SELECT post FROM pairs WHERE generation=:gen
            EXCEPT SELECT post FROM research_trait_cases WHERE model=:model
            EXCEPT SELECT post FROM revision_pilot WHERE model=:model
            EXCEPT SELECT post FROM revision_pilot_inputs WHERE model=:model
            EXCEPT SELECT post FROM score_retry_cases WHERE model=:model
            EXCEPT SELECT post FROM author_context_trials WHERE model=:model
        """,
                {
                    "work": "test/" + args.model,
                    "gen": trial.generation,
                    "model": args.model,
                },
            )
        }
    excluded = set()
    for path in args.exclude:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        done = {r["post_id"] for r in rows if r.get("event") == "public_source_pair"}
        if (
            not rows
            or rows[-1].get("dimension") != "public_source_retrieval"
            or len(done) != rows[-1].get("selected")
        ):
            raise ValueError("Expected completed historical source replay")
        excluded.update(done)
    eligible -= excluded
    posts = {}
    cursor = None
    for _ in range(args.pages):
        page, cursor = get_eligible_page(100, cursor)
        posts.update((p.post.post_id, p) for p in page)
        if not cursor:
            break
    receipts = get_all_test_notes_written()
    with sqlite3.connect(args.index.resolve().as_uri() + "?mode=ro", uri=True) as db:
        index = SourceIndex(db)
        matches = {
            pid: leads
            for pid, p in posts.items()
            if (leads := index.lookup(p, args.method))
        }
    audit = receipt_recall(receipts, matches, posts.keys())
    matched = eligible & matches.keys()
    selected = sorted(matched, key=lambda p: sha256((args.seed + p).encode()).digest())[
        : args.posts
    ]
    if args.plan:
        research_plan.write(args.plan, args.plan_name, trial,
                            {pid:[url for _,url in matches[pid]] for pid in selected},
                            GUIDANCE, "Candidate source URLs:", args.seed, len(matched),len(excluded))
        print(json.dumps({"eligible":len(matched),"planned":len(selected),"excluded":len(excluded)}))
        return
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(exist_ok=False)
    stats = {
        "method": args.method,
        "index_as_of": index.as_of.date().isoformat(),
        "indexed_notes": index.count,
        "visible_posts": len(posts),
        "eligible_visible": len(eligible & posts.keys()),
        "eligible_with_leads": len(matched),
        "receipt_recall": audit,
        "excluded_prior_posts": len(excluded),
    }
    record(
        args.log,
        event="public_source_replay_started",
        selected=len(selected),
        model=args.model,
        seed=args.seed,
        **stats,
    )
    base = rsi.ResearchStrategy.decode(trial.serving_policy)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(
            pool.map(
                lambda pid: compare(
                    posts[pid], matches[pid], base, args.log, args.seed
                ),
                selected,
            )
        )
    arms = ("control", "related_sources")
    record(
        args.log,
        event="design_replay_result",
        dimension="public_source_retrieval",
        parent_generation=trial.generation,
        candidate_policy="Search independently with up to three source URLs retrieved from historical helpful notes about different posts.",
        sample="Completed, unsubmitted test posts with retrieval matches outside the current assigned comparison cohorts.",
        model=args.model,
        selected=len(selected),
        **stats,
        arm_outcomes={
            a: dict(Counter(ds[a].outcome for ds, _ in results)) for a in arms
        },
        arm_drafted={a: sum(ds[a].generated for ds, _ in results) for a in arms},
        verified_drafts_citing_a_retrieved_url={
            a: sum(c[a] for _, c in results) for a in arms
        },
        **rsi.tally(
            [
                (ds["control"].outcome, ds["related_sources"].outcome)
                for ds, _ in results
            ]
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--index", type=Path, required=True)
    output=cli.add_mutually_exclusive_group(required=True)
    output.add_argument("--log", type=Path)
    output.add_argument("--plan", type=Path, help="Freeze a disjoint qualification sample before conducting research")
    cli.add_argument("--plan-name",default="public_sources_v1")
    cli.add_argument("--exclude", type=Path, action="append", default=[])
    cli.add_argument(
        "--pages", type=int, choices=range(1, 31), default=12, metavar="1..30"
    )
    cli.add_argument(
        "--posts", type=int, choices=range(1, 101), default=16, metavar="1..100"
    )
    cli.add_argument(
        "--workers", type=int, choices=range(1, 9), default=4, metavar="1..8"
    )
    cli.add_argument("--method", choices=("rank", "repeat"), default="rank")
    cli.add_argument("--seed", default="public-source-retrieval-v1")
    dotenv.load_dotenv()
    os.umask(0o077)
    run(cli.parse_args())

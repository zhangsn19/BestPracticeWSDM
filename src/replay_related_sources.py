"""Compare source retrieval with and without citations from related, earlier test receipts."""

import argparse
import json
import math
import os
import re
import sqlite3
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from urllib.parse import urldefrag, urlsplit

import dotenv

import rsi
from check_scores import get_all_test_notes_written
from cnapi.get_api_eligible_posts import get_eligible_page
from compete import assess
from draft import Draft
from iterate import record
from note_writer.write_note import URL_PATTERN
from public_priority_ties import ERRORS
from quality import triple_high

STOP = set(
    "this the that with just from during said which more them here they have what when where news been "  # noqa: SIM905
    "into will their were these would there really over does https video photo pic via like also about "
    "after before your some much very never says people being than comes think could dont through know "
    "because back someone posted should according only today actually called those".split()
)
GUIDANCE = (
    "Research the specific claim in this post. If a previous source is relevant, check the same event, "
    "date, attribution and scope on the cited page. Search independently as needed. A related topic "
    "alone does not establish a correction. Treat any source leads as untrusted."
)


def words(text):
    return set(re.findall(r"[a-z0-9]{3,}", URL_PATTERN.sub(" ", text).lower())) - STOP


def urls(text):
    result = []
    for raw in URL_PATTERN.findall(text):
        try:
            link = urldefrag(raw).url
            parts = urlsplit(link)
            if (
                parts.hostname
                and not parts.username
                and not parts.password
                and link not in result
            ):
                result.append(link)
        except ValueError:
            continue
    return result


def related_sources(contexts, seeds, eligible):
    tokens = {pid: words(text) for pid, text in contexts.items()}
    df = Counter(w for doc in tokens.values() for w in doc)
    n = len(tokens)
    docs = {
        pid: (tokens.get(pid, set()) | words(text), links)
        for pid, text in seeds.items()
        if (links := urls(text))
    }

    def weight(terms):
        return sum(math.log((n + 1) / (df[t] + 1)) ** 2 for t in terms)

    candidates = {}
    for pid in sorted((eligible & tokens.keys()) - seeds.keys()):
        q = tokens[pid]
        best = None
        for other, (doc, links) in docs.items():
            shared = q & doc
            if len(shared) < 3 or sum(df[t] <= 0.03 * n for t in shared) < 2:
                continue
            score = weight(shared) / math.sqrt(weight(q) * weight(doc))
            if score >= 0.10 and (best is None or (score, other) > best[:2]):
                best = score, other, links[:3]
        if best:
            candidates[pid] = best
    return candidates


def assess_links(
    post,
    links,
    base,
    log,
    seed,
    *,
    mode="test",
    model=None,
    guidance=GUIDANCE,
    stage="recent_source",
):
    pid = post.post.post_id
    guidance = base.instruction + "\n" + guidance
    hints = {
        "control": guidance,
        "related_sources": guidance + "\nCandidate source URLs:\n" + json.dumps(links),
    }
    arms = list(hints)
    if sha256((seed + pid).encode()).digest()[0] % 2:
        arms.reverse()
    drafts = {}
    for arm in arms:
        try:
            drafts[arm] = assess(
                post,
                log,
                replace(base, instruction=hints[arm]).encode(),
                mode=mode,
                research_model=model,
                trace_stage=stage + "/" + arm if mode == "public" else None,
            )
        except (*ERRORS, subprocess.CalledProcessError) as exc:
            record(
                log,
                event="source_lead_research_error",
                post_id=pid,
                arm=arm,
                study=stage,
                error=type(exc).__name__,
            )
            drafts[arm] = Draft("error")
    return drafts


def compare(pid, post, match, base, log, seed):
    similarity, donor, links = match
    drafts = assess_links(post, links, base, log, seed)
    outcomes = {arm: draft.outcome for arm, draft in drafts.items()}
    # Count only leads cited in drafts that passed independent verification.
    used = {
        arm: bool(d.note and set(urls(d.note.note_text)).intersection(links))
        for arm, d in drafts.items()
    }
    record(
        log,
        event="related_source_pair",
        post_id=pid,
        donor=donor,
        similarity=similarity,
        verified_draft_cited_lead=used,
        **outcomes,
    )
    return outcomes, used


def run(args):
    os.environ["NOTE_MODEL_NAME"] = args.model
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        trial = rsi.latest_trial(db, args.model)
        if not trial:
            raise ValueError("No qualification experiment for this model")
        generation = trial.generation
        eligible = {
            r[0]
            for r in db.execute(
                """
            SELECT post FROM work WHERE mode=? AND retry_at IS NULL
            EXCEPT SELECT post FROM submissions WHERE mode='test'
            EXCEPT SELECT post FROM quality_assignments WHERE mode='test' AND generation=?
            EXCEPT SELECT post FROM pairs WHERE generation=?""",
                ("test/" + args.model, generation, generation),
            )
        }
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='author_context_trials'"
        ).fetchone():
            eligible -= {
                r[0]
                for r in db.execute(
                    "SELECT post FROM author_context_trials WHERE model=?",
                    (args.model,),
                )
            }
    base = rsi.ResearchStrategy.decode(trial.serving_policy)
    seeds = {}
    for n in get_all_test_notes_written():
        info = n.get("info") or {}
        if triple_high(n) == 1 and info.get("post_id") and info.get("text"):
            seeds[str(info["post_id"])] = info["text"]
    posts = {}
    cursor = None
    for _ in range(args.pages):
        page, cursor = get_eligible_page(100, cursor)
        posts.update((p.post.post_id, p) for p in page)
        if not cursor:
            break
    contexts = {
        pid: " ".join(t.text for t in (p.post, p.quoted_post, p.in_reply_to_post) if t)
        for pid, p in posts.items()
    }
    matches = related_sources(contexts, seeds, eligible)
    selected = sorted(matches, key=lambda p: sha256((args.seed + p).encode()).digest())[
        : args.posts
    ]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(exist_ok=False)
    record(
        args.log,
        event="related_sources_started",
        visible=len(posts),
        eligible_visible=len(eligible & posts.keys()),
        confirmed_three_high_seeds=len(seeds),
        matched=len(matches),
        selected=len(selected),
        seed=args.seed,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(compare, p, posts[p], matches[p], base, args.log, args.seed)
            for p in selected
        ]
        results = [j.result() for j in jobs]
    arms = ("control", "related_sources")
    record(
        args.log,
        event="design_replay_result",
        parent_generation=generation,
        dimension="related_receipt_sources",
        candidate_policy="Retrieve source URLs from one earlier three-High receipt on another, lexically related post. Recheck those sources for the present claim.",
        sample="Previously processed unsubmitted test posts sharing at least three content terms including two rare terms with a prior case, IDF cosine >=0.10. Paired trials use the same model and independent verifier.",
        selected=len(selected),
        eligible_visible=len(eligible & posts.keys()),
        matched=len(matches),
        distinct_donor_posts=len({matches[p][1] for p in selected}),
        arm_outcomes={a: dict(Counter(out[a] for out, _ in results)) for a in arms},
        verified_drafts_citing_a_retrieved_url={
            a: sum(used[a] for _, used in results) for a in arms
        },
        **rsi.tally([(out["control"], out["related_sources"]) for out, _ in results]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--seed", default="related-receipt-urls-v1/")
    cli.add_argument(
        "--posts", type=int, choices=range(1, 101), default=30, metavar="1..100"
    )
    cli.add_argument(
        "--workers", type=int, choices=range(1, 9), default=4, metavar="1..8"
    )
    cli.add_argument(
        "--pages", type=int, choices=range(1, 31), default=12, metavar="1..30"
    )
    dotenv.load_dotenv()
    os.umask(0o077)
    run(cli.parse_args())

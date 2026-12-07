"""Learn a revision criterion on earlier human-rated notes and evaluate it on later posts."""

import argparse
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import dotenv
import requests

from iterate import record
from public_length_pairs import read_notes
from quality import rate
from rating_lag import enrolled_writers, statuses, tables
from replay_feedback_revisions import TRAITS, compare_traits
from revision_pilot import from_replays
from source_history import HOUR, periods
from validate_public_sources import read_post


def matched_pairs(rows):
    by_post = defaultdict(list)
    for note in rows:
        by_post[note.post].append(note)
    selected = []
    for notes in by_post.values():
        options = (
            (a, b)
            for a, b in combinations(sorted(notes, key=lambda n: (n.at, n.note)), 2)
            if a.writer != b.writer
            and 0 < b.at - a.at <= HOUR
            and a.summary != b.summary
            and set(a.sources).intersection(b.sources)
        )
        closest = min(
            options,
            key=lambda p: (p[1].at - p[0].at, p[0].note, p[1].note),
            default=None,
        )
        if closest:
            selected.append(closest)
    return selected


def sample_pairs(pairs, per_order):
    groups = defaultdict(list)
    for a, b in pairs:
        if (
            None not in (a.helpful, b.helpful)
            and a.helpful != b.helpful
            and a.at != b.at
        ):
            groups["earlier" if a.helpful else "later"].append((a, b))
    selected = []
    for key in ("earlier", "later"):
        groups[key].sort(
            key=lambda p: sha256(
                ("public-revision-traits-v1/" + p[0].post).encode()
            ).digest()
        )
        selected.extend(groups[key][:per_order])
    return selected, {k: len(g) for k, g in groups.items()}


def judge(pair, model):
    earlier, later = pair
    status, excerpt = read_post(earlier.post)
    row = {
        "post_id": earlier.post,
        "context": status,
        "earlier_helpful": earlier.helpful,
        "same_sources": set(earlier.sources) == set(later.sources),
    }
    if status != "available":
        return row
    a, b = pair if sha256(earlier.post.encode()).digest()[0] % 2 else pair[::-1]
    try:
        first = compare_traits(excerpt, a.summary, b.summary, model=model)
        second = compare_traits(excerpt, b.summary, a.summary, model=model)
    except (
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        requests.RequestException,
    ) as exc:
        return dict(row, error=type(exc).__name__)
    swap = {"A": "B", "B": "A", "tie": "tie"}
    winner = "A" if a.helpful else "B"
    results = {}
    for trait, choice in first.items():
        if choice != swap[second[trait]]:
            results[trait] = "order_disagreement"
        elif choice == "tie":
            results[trait] = "tie"
        else:
            results[trait] = "correct" if choice == winner else "incorrect"
    return dict(row, results=results)


def counts(rows, trait):
    votes = Counter(r["results"][trait] for r in rows if "results" in r)
    correct, incorrect = votes["correct"], votes["incorrect"]
    accuracy = rate([1] * correct + [0] * incorrect)
    return {
        "selected_posts": len(rows),
        "post_lookup": dict(Counter(r["context"] for r in rows)),
        "judge_errors": sum("error" in r for r in rows),
        **{k: votes[k] for k in ("correct", "incorrect", "tie", "order_disagreement")},
        "accuracy_on_consistent_choices": accuracy["rate"],
        "wilson95": accuracy["wilson95"],
    }


def nominate(discovery):
    margins = {k: d["correct"] - d["incorrect"] for k, d in discovery.items()}
    high = max(margins.values())
    winners = [k for k, v in margins.items() if v == high]
    return winners[0] if high >= 2 and len(winners) == 1 else None


def run(args):
    bounds = periods(args.snapshot)
    writers = enrolled_writers(args.enrollment)
    cols = {
        "noteId",
        "tweetId",
        "noteAuthorParticipantId",
        "createdAtMillis",
        "summary",
        "classification",
    }
    records = (
        n for n in tables(args.notes, cols) if n["noteAuthorParticipantId"] in writers
    )
    notes, missing, malformed = read_notes(
        records, statuses(args.status), bounds[0], bounds[3], include_missing=True
    )
    history = [n for n in notes if n.at < bounds[1]]
    history_posts = {n.post for n in history}
    later = [n for n in notes if n.at >= bounds[2] and n.post not in history_posts]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    report = {
        "model": args.model,
        "snapshot": args.snapshot.isoformat(),
        "period_bounds_ms": bounds,
        "endpoint": "First non-NMR was CRH within 72 hours of the note. Select the closest same-post pair with a shared explicit source and different authors within one hour before checking outcomes. Both notes were written within eight hours of the post.",
        "method": "Hash-sample discordant labeled posts separately by whether the earlier or later note was helpful. A blind text comparison sees the public post excerpt and both notes in both orders. A trait votes only on agreement across orders.",
        "limits": "Public excerpts can omit media and referenced context. The judge compares writing without verifying the cited pages. Authors, exposure and other sources can differ. Selected-pair accuracy is not a per-submission CRH probability.",
        "all_periods_missing_status_including_gap": missing,
        "invalid_first_crh_time_all_writers_including_gap": malformed,
    }
    selected_trait = None
    stages = [("discovery", history), ("holdout", later)]
    if args.qualification_replays:
        selected_trait = from_replays(args.qualification_replays, args.model, []).trait
        report["selection"] = (
            "Trait previously learned and repeated on disjoint qualification posts. Evaluate only this frozen criterion on the later public cohort."
        )
        report["qualification_replays"] = [p.name for p in args.qualification_replays]
        record(
            args.log,
            event="public_trait_frozen",
            criterion=selected_trait,
            source="qualification",
        )
        stages = [("holdout", later)]
    else:
        report["selection"] = "Pick the unique largest earlier correct-minus-incorrect margin of at least two. Freeze it before evaluating later posts."
    for name, rows in stages:
        pairs = matched_pairs(rows)
        sample, available = sample_pairs(pairs, args.per_order)
        record(
            args.log,
            event="public_trait_sample",
            period=name,
            posts=[a.post for a, b in sample],
        )
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = []
            for row in pool.map(lambda pair: judge(pair, args.model), sample):
                results.append(row)
                record(args.log, event="public_trait_judgment", period=name, **row)
        stage = {
            "matched_posts": len(pairs),
            "discordant_available_by_helpful_order": available,
        }
        if name == "discovery":
            stage["criteria"] = {trait: counts(results, trait) for trait in TRAITS}
            selected_trait = nominate(stage["criteria"])
            record(args.log, event="public_trait_frozen", criterion=selected_trait)
        else:
            stage.update(
                {
                    "all": counts(results, selected_trait),
                    "identical_sources": counts(
                        [r for r in results if r["same_sources"]], selected_trait
                    ),
                    "earlier_note_helpful": counts(
                        [r for r in results if r["earlier_helpful"]], selected_trait
                    ),
                    "later_note_helpful": counts(
                        [r for r in results if not r["earlier_helpful"]], selected_trait
                    ),
                }
            )
        report[name] = stage
        if selected_trait is None:
            break
    report["frozen_criterion"] = selected_trait
    report["revision_instruction"] = TRAITS.get(selected_trait)
    record(args.log, event="public_revision_trait_result", **report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=date.fromisoformat, required=True)
    for field in ("notes", "status", "enrollment"):
        cli.add_argument("--" + field, type=Path, nargs="+", required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument(
        "--qualification-replays",
        nargs=2,
        type=Path,
        metavar=("DISCOVERY", "CONFIRMATION"),
        help="Use the criterion from these prior qualification replays on the later public cohort.",
    )
    cli.add_argument("--per-order", type=int, choices=range(1, 101), default=16)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = cli.parse_args()
    dotenv.load_dotenv()
    os.umask(0o077)
    run(args)

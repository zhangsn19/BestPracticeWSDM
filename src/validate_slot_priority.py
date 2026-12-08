"""Test frozen slot rankings on disjoint pairs of posts already annotated by other API writers."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path

from dotenv import load_dotenv

from public_priority_types import RULE
from public_rating_landmarks import archived_transitions
from public_slot_priority import claim_types
from public_type_shadow import load_fit
from rating_lag import statuses
from research_plan import save_plan
from source_history import periods
from train_public_post_priority import archive_sample


def ranked_choices(earlier, later, earlier_type, later_type, scores):
    if earlier_type is None or later_type is None:
        return earlier, earlier
    x, y = scores[earlier_type], scores[later_type]
    reader = later if y["external_crh_score"] > x["external_crh_score"] else earlier
    slot = later if y["slot_score"] > x["slot_score"] else earlier
    return reader, slot


def compare(rows, tags, scores):
    ordered = sorted(rows, key=lambda row: int(row.post))
    known = Counter()
    coverage = Counter(
        posts=len(ordered),
        classified=sum(r.post in tags for r in ordered),
        pairs=len(ordered) // 2,
        unpaired=len(ordered) % 2,
    )
    contrasts = {
        name: Counter()
        for name in ("reader_vs_fifo", "two_stage_vs_fifo", "two_stage_vs_reader")
    }
    for a, b in zip(ordered[::2], ordered[1::2]):
        reader, slot = ranked_choices(a, b, tags.get(a.post), tags.get(b.post), scores)
        if a.post not in tags or b.post not in tags:
            coverage["fallback_missing_original_or_type"] += 1
        if all(row.helpful is not None for row in (a, reader, slot)):
            known.update(
                pairs=1,
                fifo_crh=int(a.helpful),
                reader_crh=int(reader.helpful),
                two_stage_crh=int(slot.helpful),
            )
        for name, baseline, pick in (
            ("reader_vs_fifo", a, reader),
            ("two_stage_vs_fifo", a, slot),
            ("two_stage_vs_reader", reader, slot),
        ):
            if pick.post == baseline.post:
                continue
            c = contrasts[name]
            before, after = baseline.helpful, pick.helpful
            c.update(
                switched=1,
                net_lower=int(after is True) - int(before is not False),
                net_upper=int(after is not False) - int(before is True),
            )
            if before is not None and after is not None:
                c.update(
                    known_switches=1,
                    gains=int(after and not before),
                    losses=int(before and not after),
                )
    return {
        "coverage": coverage,
        "same_known_pairs": known,
        "all_pair_differences": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("notes", "enrollment", "status"):
        parser.add_argument("--" + name, required=True, type=Path, nargs="+")
    for name in ("plan", "type-study", "tag-cache", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--save-cohort",
        type=Path,
        help="Freeze the private post-level validation rows for a reader-context audit.",
    )
    parser.add_argument(
        "--cached-tags-only",
        action="store_true",
        help="Use existing classifications, leaving cache misses unclassified.",
    )
    parser.add_argument("--offset", required=True, type=int)
    parser.add_argument("--posts", required=True, type=int)
    args = parser.parse_args()
    load_dotenv()
    plan = json.loads(args.plan.read_text())
    prior_study = json.loads(args.type_study.read_text())
    if load_fit(args.type_study, plan["model"])[0] != plan["reader_fit"]:
        parser.error("Claim-type study differs from frozen reader fit")
    prior_end = prior_study["offset"] + sum(
        half["posts"] for half in prior_study["holdout_halves"]
    )
    if args.offset < prior_end or args.posts < 2:
        parser.error("Select at least two posts beyond the earlier validation sample")
    bounds = periods(date.fromisoformat(prior_study["snapshot"]))
    _, holdout = archive_sample(
        args.notes, args.status, args.enrollment, bounds, args.offset + args.posts
    )
    excluded = set(plan["training_post_hashes"])
    selected = [
        r
        for r in holdout[args.offset :]
        if sha256(r.post.encode()).hexdigest() not in excluded
    ]
    transitions = archived_transitions(
        statuses(args.status), {r.note: r.at for r in selected}
    )
    strict = []
    for row in selected:
        status, hours = transitions.get(row.note, ("unknown", None))
        label = None if status == "unknown" else status == "CRH" and hours <= 72
        strict.append(replace(row, helpful=label))
    selected = strict
    if args.cached_tags_only:
        with closing(
            sqlite3.connect(args.tag_cache.resolve().as_uri() + "?mode=ro", uri=True)
        ) as cache:
            tags = dict(
                cache.execute(
                    "SELECT post,tag FROM tags WHERE model=? AND rule=?",
                    (plan["model"], RULE),
                )
            )
    else:
        with closing(sqlite3.connect(args.tag_cache)) as cache:
            tags = claim_types({r.post for r in selected}, cache, plan["model"])
    mid = (bounds[2] + bounds[3]) // 2
    if args.save_cohort:
        save_plan(
            args.save_cohort,
            {
                "snapshot": prior_study["snapshot"],
                "offset": args.offset,
                "middle": mid,
                "fit": plan["reader_fit"],
                "rows": [
                    {
                        "post": r.post,
                        "note": r.note,
                        "at": r.at,
                        "tag": tags.get(r.post),
                        "crh": r.helpful,
                    }
                    for r in selected
                ],
            },
        )
    report = {
        "release": prior_study["snapshot"],
        "model": plan["model"],
        "reader_fit": plan["reader_fit"],
        "frozen_at": plan["frozen_at"],
        "offset": args.offset,
        "requested": args.posts,
        "missing_or_inconsistent_histories": sum(r.helpful is None for r in selected),
        "qualification_overlaps_removed": len(holdout[args.offset :]) - len(selected),
        "groups": {
            name: compare(
                [r for r in selected if (r.at >= mid) == late], tags, plan["scores"]
            )
            for name, late in (("earlier", False), ("later", True))
        },
        "endpoint": "First decisive status was CRH within 72h on the earliest timely sourced API Note, restricted to the archive's later period.",
        "limits": "All candidates had a Note from another API writer. The common comparison retains pairs where every selected outcome is known. Net bounds also include missing reader histories. This study cannot measure the team's probability of completing research.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

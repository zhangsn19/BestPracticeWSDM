"""Check whether ranking original posts for early reader participation also selects more seven-day CRH Notes."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import UTC, date, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from public_priority_followup import read_release, state_at
from public_priority_replication import (
    awaiting_first_decision,
    pair_posts,
    ranked_second,
)
from public_priority_types import RULE, TYPES
from research_plan import save_plan
from source_history import HOUR


def count_window(path, created):
    """Count each reader once in a Note's first 24h. Preserve absent and malformed groups."""
    wanted = {k.encode("ascii"): v for k, v in created.items()}
    seen = set()
    invalid = set()
    early = defaultdict(set)
    fields = [b"raterParticipantId", b"createdAtMillis"]
    with ZipFile(path) as archive:
        members = archive.namelist()
        if members != [path.stem + ".tsv"]:
            raise ValueError("Expected one ratings TSV matching its archive")
        with archive.open(members[0]) as stream:
            header = (
                stream.readline()
                .removeprefix(b"\xef\xbb\xbf")
                .rstrip(b"\r\n")
                .split(b"\t")
            )
            if header[0] != b"noteId":
                raise ValueError("Expected a leading Note ID")
            rater_index, time_index = (header.index(f) for f in fields)
            last = max(rater_index, time_index)
            for line in stream:
                note = line[: line.index(b"\t")]
                if note not in wanted:
                    continue
                seen.add(note)
                parts = line.rstrip(b"\r\n").split(b"\t", last + 1)
                if (
                    len(parts) <= last
                    or not parts[rater_index]
                    or not parts[time_index].isdigit()
                ):
                    invalid.add(note)
                    continue
                at = int(parts[time_index])
                if at < wanted[note]:
                    invalid.add(note)
                elif at <= wanted[note] + 24 * HOUR:
                    early[note].add(parts[rater_index])
    observed = seen - invalid
    return {
        nid: len(early.get(nid.encode(), ())) if nid.encode() in observed else None
        for nid in created
    }


def cohort(training, universe, sample, fit):
    if not (
        training["fit"] == sample["fit"] == fit["reader_fit"]
        and training["snapshot"] == universe["snapshot"]
        and training["model"] == fit["model"]
    ):
        raise ValueError("Inconsistent frozen cohorts or model")
    ids = set(sample["selected"])
    valid = [r for r in universe["rows"] if r["post"] in ids]
    train = training["rows"]
    if (
        len(ids) != len(valid)
        or {r["post"] for r in valid} != ids
        or len(ids) != len(sample["selected"])
    ):
        raise ValueError("Invalid validation cohort")
    boundary = training["holdout_start"]
    prior_training = set(fit["training_post_hashes"])
    if any(sha256(p.encode()).hexdigest() in prior_training for p in ids):
        raise ValueError("Reader-fit training posts in the validation cohort")
    posts = set()
    notes = {}
    for is_train, rows in ((True, train), (False, valid)):
        for row in rows:
            pid = row["post"]
            a, b = row["notes"]
            if pid in posts or a["writer"] == b["writer"] or a["at"] > b["at"]:
                raise ValueError("Repeated post or mismatched writers")
            posts.add(pid)
            for n in (a, b):
                if n["note"] in notes:
                    raise ValueError("Repeated Note ID")
                if is_train and n["at"] + 72 * HOUR >= boundary:
                    raise ValueError(
                        "Training rating window and publication lag overlap holdout"
                    )
                if not is_train and n["at"] < boundary:
                    raise ValueError("Validation Note predates holdout")
                notes[n["note"]] = n["at"]
    return train, valid, notes


def load_tags(path, model):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return dict(
            db.execute(
                "SELECT post,tag FROM tags WHERE model=? AND rule=?", (model, RULE)
            )
        )


def fit_activity(rows, tags, counts):
    cells = defaultdict(Counter)
    for r in rows:
        tag = tags.get(r["post"])
        values = [counts[n["note"]] for n in r["notes"]]
        if tag in TYPES and None not in values:
            cells[tag].update(posts=1, reached=sum(v >= 5 for v in values))
    total = sum(c["posts"] for c in cells.values())
    if not total:
        raise ValueError("No classified training posts with two observed rating groups")
    pooled = sum(c["reached"] for c in cells.values()) / (total * 2)
    scores = {}
    for tag in TYPES:
        c = cells[tag]
        scores[tag] = (
            (c["reached"] / 2 + 20 * pooled) / (c["posts"] + 20)
            if c["posts"] >= 30
            else pooled
        )
    return scores, {
        "sampled_posts": len(rows),
        "training_posts": total,
        "pooled": pooled,
        "by_type": cells,
        "scores": scores,
    }


def compare(rows, tags, scores, counts, statuses, before_decision):
    participation = defaultdict(Counter)
    still_undecided = defaultdict(Counter)
    for row in rows:
        for n in row["notes"]:
            nid = n["note"]
            count = counts[nid]
            band = (
                "missing"
                if count is None
                else "0"
                if count == 0
                else "1_to_4"
                if count < 5
                else "5_plus"
            )
            participation[band][statuses[nid] or "unknown_status"] += 1
            if before_decision[nid] is True:
                still_undecided[band][statuses[nid] or "unknown_status"] += 1
    policies = {k: Counter() for k in ("fifo", "reader", "activity")}
    joint = Counter()
    contrasts = {k: Counter() for k in ("fifo", "reader")}
    for a, b in pair_posts(rows, True):
        picks = {
            "fifo": a,
            **{
                k: (b if ranked_second(a, b, tags, weights) else a)
                for k, weights in scores.items()
            },
        }
        joint["slots"] += 1
        all_ids = [n["note"] for r in (a, b) for n in r["notes"]]
        activity_known = all(counts[nid] is not None for nid in all_ids)
        status_known = all(statuses[nid] is not None for nid in all_ids)
        joint["four_activity_known"] += activity_known
        joint["four_status_known"] += status_known
        joint["four_both_known"] += activity_known and status_known
        for k, r in picks.items():
            ids = [n["note"] for n in r["notes"]]
            if activity_known:
                policies[k]["reached_five"] += sum(counts[n] >= 5 for n in ids)
            if status_known:
                policies[k]["seven_day_crh"] += sum(statuses[n] == "CRH" for n in ids)
            if activity_known and status_known:
                policies[k]["reached_five_on_common_slots"] += sum(
                    counts[n] >= 5 for n in ids
                )
                policies[k]["crh_on_common_slots"] += sum(
                    statuses[n] == "CRH" for n in ids
                )
        for base, c in contrasts.items():
            if picks["activity"]["post"] == picks[base]["post"]:
                continue
            c["changed_slots"] += 1
            for old, new in zip(
                picks[base]["notes"], picks["activity"]["notes"], strict=True
            ):
                x, y = statuses[old["note"]], statuses[new["note"]]
                c["net_crh_lower"] += (y == "CRH") - (x in ("CRH", None))
                c["net_crh_upper"] += (y in ("CRH", None)) - (x == "CRH")
                x, y = counts[old["note"]], counts[new["note"]]
                c["net_reached_lower"] += int(y is not None and y >= 5) - int(
                    x is None or x >= 5
                )
                c["net_reached_upper"] += int(y is None or y >= 5) - int(
                    x is not None and x >= 5
                )
    return {
        "posts": len(rows),
        "classified": sum(tags.get(r["post"]) in TYPES for r in rows),
        "by_raters_at_24h": participation,
        "still_awaiting_first_decisive_status_at_24h": still_undecided,
        "first_decision_by_24h": {
            key: sum(before_decision[n["note"]] is v for r in rows for n in r["notes"])
            for key, v in (
                ("still_awaiting", True),
                ("already_decisive", False),
                ("unknown", None),
            )
        },
        "coverage": joint,
        "policies": policies,
        "activity_contrasts": contrasts,
    }


def run(args):
    training, universe, sample, fit = (
        json.loads(p.read_text())
        for p in (args.training, args.universe, args.sample, args.fit)
    )
    train, valid, notes = cohort(training, universe, sample, fit)
    release = args.release
    if release < date.fromisoformat(training["snapshot"]):
        raise ValueError("Rating release predates cohort")
    directory = args.archive_root / release.strftime("%Y/%m/%d") / "noteRatings"
    path = directory / f"ratings-{args.shard:05}.zip"
    counts = count_window(path, notes)
    model = fit["model"]
    tags = load_tags(args.validation_tags, model)
    records = read_release(
        args.archive_root, release, [n for r in valid for n in r["notes"]]
    )
    horizon = (
        int(datetime.combine(release - timedelta(days=2), time.min, UTC).timestamp())
        * 1000
    )
    statuses = {
        n["note"]: state_at(records.get(n["note"]), n["at"] + 168 * HOUR, horizon)
        for row in valid
        for n in row["notes"]
    }
    counts = {
        nid: value if notes[nid] + 24 * HOUR <= horizon else None
        for nid, value in counts.items()
    }
    weights, learned = fit_activity(train, load_tags(args.training_tags, model), counts)
    pending = {
        n["note"]: awaiting_first_decision(n, n["at"] + 24 * HOUR, records, horizon)
        for r in valid
        for n in r["notes"]
    }
    scores = {
        "activity": weights,
        "reader": {t: c["external_crh_score"] for t, c in fit["scores"].items()},
    }
    halves = {
        name: compare(
            [r for r in valid if (r["notes"][0]["at"] >= universe["middle"]) == later],
            tags,
            scores,
            counts,
            statuses,
            pending,
        )
        for name, later in (("earlier", False), ("later", True))
    }
    return {
        "model": model,
        "release": release.isoformat(),
        "ratings_shard": path.name,
        "reader_fit": fit["reader_fit"],
        "training": learned,
        "validation": halves,
        "method": "Predict five distinct observed raters by 24h from original claim type. Average the two API writers per training post. Pair held-out posts by the same ordered authors. Each policy picks one post; ties and missing classifications use arrival order.",
        "limits": "Participation counts come from one dated ratings shard. An absent or malformed rating group is unknown. Zero refers only to a group present in the shard. A published rating can change or disappear. The seven-day outcome is reconstructed separately and can be missing. Archived posts had already received two timely sourced Notes. Five ratings is a descriptive threshold, not an award of Helpful.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in (
        "training",
        "universe",
        "sample",
        "fit",
        "archive-root",
        "training-tags",
        "validation-tags",
        "output",
    ):
        cli.add_argument("--" + option, type=Path, required=True)
    cli.add_argument("--release", type=date.fromisoformat, required=True)
    cli.add_argument("--shard", type=int, required=True)
    args = cli.parse_args()
    save_plan(args.output, run(args))

"""Compare prolific API writers at equal Note ages using a frozen discovery period."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import date
from math import sqrt
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

from public_count_rate import note_yield
from public_length_pairs import extract
from public_rating_snapshot import merge_vote

DAY = 86_400_000


def first_day_status(note):
    row = note.get("status")
    if not row:
        return "unknown"
    label, stamp = row["first"], row["first_time"]
    if label in {"CRH", "CRNH"} and stamp >= note["at"]:
        return label if stamp - note["at"] <= DAY else "no_transition"
    if row["label"] == "NMR" and not label and not stamp:
        return "no_transition"
    return "unknown"


def lower_confidence(hits, n):
    # Wilson lower endpoint on confirmed hits per all published Notes.
    z = 1.96
    p = hits / n
    return (p + z * z / (2 * n) - z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (
        1 + z * z / n
    )


def domains(note):
    return {
        urlsplit(u).hostname.lower().removeprefix("www.")
        for u in extract(note["text"])[1]
    }


def read_ballots(notes, files):
    rows = {}
    for path in files:
        with path.open() as stream:
            for r in csv.DictReader(stream, delimiter="\t"):
                note = notes.get(r["noteId"])
                at = int(r["createdAtMillis"])
                if note and 0 <= at - note["at"] <= DAY:
                    merge_vote(
                        rows,
                        (note["id"], r["raterParticipantId"]),
                        at,
                        r["helpfulnessLevel"].encode(),
                        None,
                    )
    return {pair: value[1].decode() for pair, value in rows.items()}


def metrics(group, votes):
    status = Counter(first_day_status(n) for n in group)
    counts = [sum(votes[n["id"]].values()) for n in group]
    levels = sum((votes[n["id"]] for n in group), Counter())
    return {
        "notes": len(group),
        "known": len(group) - status["unknown"],
        "crh": status["CRH"],
        "crnh": status["CRNH"],
        "zero": counts.count(0),
        "ten": sum(n >= 10 for n in counts),
        "median_votes": median(counts) if counts else None,
        "votes": sum(counts),
        "helpful_votes": levels["HELPFUL"],
        "unknown_votes": levels["UNKNOWN"],
    }


def split_cohort(cohort):
    stop = cohort["cutoff"] - DAY
    test_start = stop - DAY // 2
    train_end = test_start - DAY
    notes = {
        i: n for i, n in cohort["notes"].items() if cohort["start"] <= n["at"] <= stop
    }
    train = [n for n in notes.values() if not n["team"] and n["at"] < train_end]
    test = [n for n in notes.values() if not n["team"] and test_start <= n["at"]]
    return notes, train, test, train_end, test_start


def prolific(train, minimum):
    groups = defaultdict(list)
    for n in train:
        groups[n["writer"]].append(n)
    eligible = [w for w, rows in groups.items() if len(rows) >= minimum]

    def ranking(writer):
        group = groups[writer]
        hits = sum(first_day_status(n) == "CRH" for n in group)
        return (-lower_confidence(hits, len(group)), writer)

    return sorted(eligible, key=ranking)


def volume_rate_choices(discovery):
    """Select from early observations only. Keep count/rate trade-offs and all exact ties."""
    observed = {
        k: v["crh_per_published"]
        for k, v in discovery.items()
        if v["crh_per_published"]["count"] > 0
    }
    if not observed:
        return {}

    def dominates(left, right):
        higher_count = left["count"] >= right["count"]
        comparison = (
            left["count"] * right["denominator"] - right["count"] * left["denominator"]
        )
        return (
            higher_count
            and comparison >= 0
            and (left["count"] > right["count"] or comparison > 0)
        )

    max_count = max(row["count"] for row in observed.values())
    max_rate = max(row["rate"] for row in observed.values())
    return {
        "highest_count": sorted(
            k for k, v in observed.items() if v["count"] == max_count
        ),
        "highest_rate": sorted(k for k, v in observed.items() if v["rate"] == max_rate),
        "count_and_rate_frontier": sorted(
            k
            for k, v in observed.items()
            if not any(dominates(x, v) for x in observed.values())
        ),
    }


def volume_rate_replay(train, test, topics, eligible_writers):
    """Freeze the selection of writer or correction groups, then count new Notes in later groups."""
    studies = {}
    for feature in ("writer", "topic", "correction"):
        early, late = defaultdict(list), defaultdict(list)
        for rows, buckets in ((train, early), (test, late)):
            for row in rows:
                if feature == "writer":
                    if row["writer"] not in eligible_writers:
                        continue
                    key = row["writer"][:12]
                else:
                    key = topics.get(row["id"], {}).get(feature)
                    if not key:
                        continue
                buckets[key].append(first_day_status(row))
        if not early or not late:
            continue
        earlier = {k: note_yield(v) for k, v in early.items()}
        # Residual subjects and unspecified correction types do not define a research route.
        choices = volume_rate_choices(
            {
                k: v
                for k, v in earlier.items()
                if k not in {"other", "advice_other", "unclassified"}
            }
        )
        later = {
            rule: {
                "frozen_groups": keys,
                **note_yield(label for key in keys for label in late.get(key, [])),
            }
            for rule, keys in choices.items()
        }
        studies[feature] = {
            "discovery": earlier,
            "holdout_by_rule": later,
            "holdout_all_in_scope": note_yield(
                label for group in late.values() for label in group
            ),
        }
    return studies


def matched_originals(groups, votes):
    by_post = defaultdict(lambda: defaultdict(list))
    for k, group in groups.items():
        for n in group:
            by_post[n["pid"]][k].append(n)
    outcomes = Counter()
    for sides in by_post.values():
        pairs = [
            (abs(a["at"] - b["at"]), a["id"], b["id"], a, b)
            for a in sides["leaders"]
            for b in sides["others"]
            if abs(a["at"] - b["at"]) <= DAY / 24
        ]
        if not pairs:
            continue
        _, _, _, a, b = min(pairs, key=lambda pair: pair[:3])
        outcomes["posts"] += 1
        x, y = first_day_status(a), first_day_status(b)
        if "unknown" in (x, y):
            outcomes["status_incomplete"] += 1
        else:
            outcomes[
                f"{'CRH' if x == 'CRH' else 'other'}/{'CRH' if y == 'CRH' else 'other'}"
            ] += 1
        left = sum(votes[a["id"]].values())
        right = sum(votes[b["id"]].values())
        outcomes[
            "votes_higher"
            if left > right
            else "votes_lower"
            if left < right
            else "votes_equal"
        ] += 1
    return outcomes


def summarize(cohort, ballots, topics, minimum=30, top=3):
    notes, train, test, train_end, test_start = split_cohort(cohort)
    ranked = prolific(train, minimum)
    if len(ranked) < top:
        raise ValueError("Discovery period has too few eligible writers")
    votes = defaultdict(Counter)
    for (nid, _), level in ballots.items():
        votes[nid][level] += 1
    selected = set(ranked[:top])
    groups = {
        "leaders": [n for n in test if n["writer"] in selected],
        "others": [n for n in test if n["writer"] not in selected],
    }
    by_writer = {}
    for w in ranked:
        later = [n for n in test if n["writer"] == w]
        by_writer[w[:12]] = {
            "earlier": metrics([n for n in train if n["writer"] == w], votes),
            "later": metrics(later, votes),
            "hosts": Counter(h for n in later for h in domains(n)).most_common(5),
            "topics": Counter(
                topics.get(n["id"], {}).get("topic", "unclassified") for n in later
            ).most_common(),
            "corrections": Counter(
                topics.get(n["id"], {}).get("correction", "unclassified") for n in later
            ).most_common(),
        }
    detail = {}
    for name, group in groups.items():
        buckets = defaultdict(lambda: defaultdict(list))
        for n in group:
            for feature in ("topic", "correction"):
                buckets[feature][
                    topics.get(n["id"], {}).get(feature, "unclassified")
                ].append(n)
            for h in domains(n):
                buckets["host"][h].append(n)
            buckets["citation_count"][str(min(n["urls"], 3))].append(n)
        detail[name] = {
            k: {
                s: metrics(rows, votes)
                for s, rows in sorted(
                    bucket.items(), key=lambda kv: (-len(kv[1]), kv[0])
                )
                if k != "host" or len(rows) >= 4
            }
            for k, bucket in buckets.items()
        }
        detail[name]["overall"] = metrics(group, votes)
    return {
        "train_end_exclusive": train_end,
        "holdout_start": test_start,
        "complete_through": cohort["cutoff"] - DAY,
        "minimum_notes": minimum,
        "ranked_writers": by_writer,
        "leaders": [w[:12] for w in ranked[:top]],
        "team_full": metrics([n for n in notes.values() if n["team"]], votes),
        "team_holdout": metrics(
            [n for n in notes.values() if n["team"] and n["at"] >= test_start], votes
        ),
        "matched_posts": matched_originals(groups, votes),
        "volume_rate_replay": volume_rate_replay(train, test, topics, set(ranked)),
        "holdout": detail,
    }


def design_feedback(result, snapshot):
    holdout = {}
    for arm, data in result["holdout"].items():
        holdout[arm] = {"overall": data["overall"]}
        for key in ("topic", "correction", "host"):
            holdout[arm][key] = {
                name: [v["notes"], v["known"], v["crh"]]
                for name, v in data[key].items()
                if v["notes"] >= (20 if key == "host" else 10)
            }
    return {
        "snapshot": snapshot,
        "metric": "24h first non-NMR transition was CRH",
        "columns": ["all_notes", "known_transition_history", "first_CRH"],
        "minimum_discovery_notes": result["minimum_notes"],
        "holdout": holdout,
        "matched_posts": result["matched_posts"],
        "volume_rate_replay": {
            feature: {
                key: group[key] for key in ("holdout_by_rule", "holdout_all_in_scope")
            }
            for feature, group in result["volume_rate_replay"].items()
        },
        "scope": "Selection uses the earlier period with a 24h gap. Sources can co-occur. "
        "Topic labels describe the correction after drafting. Use a date or source locator "
        "to test retrieval on fresh originals. Score blind passage support, then same-text "
        "reader outcomes. Treat observational category and host rates as hypotheses.",
    }


def verified_shards(directory, count):
    files = sorted(directory.glob("population-*.tsv"))
    if count < 1 or [f.name for f in files] != [
        f"population-{i:05}.tsv" for i in range(count)
    ]:
        raise ValueError("Incomplete ratings shard inventory")
    for i in range(count):
        metadata = json.loads((directory / f"scan-{i:05}.json").read_text())
        if not metadata.get("sha256") or metadata.get("rows", -1) < 0:
            raise ValueError("Missing ratings verification record")
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory",
        type=Path,
        help="Archive extract with note-cohort.json and verified population-*.tsv",
    )
    p.add_argument(
        "--topics",
        type=Path,
        help="Outcome-blind JSON lines keyed by note with topic and correction",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rating-shards", type=int, required=True)
    p.add_argument(
        "--rsi-output", type=Path, help="Compact aggregate for public RSI designs"
    )
    p.add_argument("--snapshot", type=date.fromisoformat)
    args = p.parse_args()
    if args.rsi_output and not args.snapshot:
        p.error("--rsi-output requires --snapshot")
    cohort = json.loads((args.directory / "note-cohort.json").read_text())
    files = verified_shards(args.directory, args.rating_shards)
    notes, *_ = split_cohort(cohort)
    ballots = read_ballots(notes, files)
    topics = (
        {
            r["note"]: r
            for line in args.topics.read_text().splitlines()
            if (r := json.loads(line))
        }
        if args.topics
        else {}
    )
    result = summarize(cohort, ballots, topics)
    if args.rsi_output:
        args.rsi_output.write_text(
            json.dumps(design_feedback(result, args.snapshot.isoformat()), indent=2)
            + "\n"
        )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

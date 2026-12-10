"""Evaluate a pre-submission claim-type ranking for both reader participation and Helpful status."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from statistics import median

from public_priority_followup import read_release
from public_priority_participation import cohort, count_window, load_tags
from public_priority_replication import pair_posts, ranked_second
from public_priority_types import TYPES
from public_rating_landmarks import first_transition
from source_history import HOUR

MIN_RATERS = 10
ENDPOINTS = ("ten_raters_24h", "first_crh_72h", "both", "first_crnh_72h")


def outcomes(note, votes, records, horizon):
    nid, at = note["note"], note["at"]
    activity = None
    if votes[nid] is not None and at + 24 * HOUR <= horizon:
        activity = votes[nid] >= MIN_RATERS
    status, age = (
        first_transition(records[nid], at) if records.get(nid) else ("unknown", None)
    )
    helpful = unhelpful = None
    if status != "unknown" and at + 72 * HOUR <= horizon:
        helpful = status == "CRH" and age <= 72
        unhelpful = status == "CRNH" and age <= 72
    both = (
        activity and helpful if activity is not None and helpful is not None else None
    )
    return {
        **dict(zip(ENDPOINTS, (activity, helpful, both, unhelpful), strict=True)),
        "raters_24h": votes[nid] if activity is not None else None,
    }


def fit(rows, tags, labels):
    counts = defaultdict(Counter)
    for row in rows:
        tag = tags.get(row["post"])
        outcomes_by_writer = [labels[n["note"]] for n in row["notes"]]
        if tag not in TYPES or any(
            result["both"] is None for result in outcomes_by_writer
        ):
            continue
        for result in outcomes_by_writer:
            counts[tag].update({key: int(result[key]) for key in ENDPOINTS})
            counts[tag]["raters_24h_total"] += result["raters_24h"]
            counts[tag]["notes"] += 1
    total = sum(counts.values(), Counter())
    if not total["notes"]:
        raise ValueError("No complete training observations")
    # Each training post contributes two writers, with a prior equivalent to 20 posts.
    pooled = total["both"] / total["notes"]
    activity_prior = total["ten_raters_24h"] / total["notes"]
    volume_prior = total["raters_24h_total"] / total["notes"]
    scores = {}
    activity_scores = {}
    mean_raters = {}
    for tag in TYPES:
        cell = counts[tag]
        mean_raters[tag] = (
            (cell["raters_24h_total"] + 40 * volume_prior) / (cell["notes"] + 40)
            if cell["notes"] >= 60
            else volume_prior
        )
        activity_scores[tag] = (
            (cell["ten_raters_24h"] + 40 * activity_prior) / (cell["notes"] + 40)
            if cell["notes"] >= 60
            else activity_prior
        )
        scores[tag] = (
            (cell["both"] + 40 * pooled) / (cell["notes"] + 40)
            if cell["notes"] >= 60
            else pooled
        )
    return {
        "scores": scores,
        "activity_scores": activity_scores,
        "mean_raters_24h": mean_raters,
        "pooled": pooled,
        "by_type": counts,
        "notes": total["notes"],
    }


def prefer_challenger(control, challenger):
    """Each tuple contains the pre-draft CRH and participation forecasts, respectively."""
    return (
        control is not None
        and challenger is not None
        and challenger[0] > control[0]
        and challenger[1] >= control[1]
    )


def compare(rows, tags, labels, learned, reader_scores):
    total = complete = switches = 0
    arms = ("arrival", "reader", "joint", "both_forecasts", "volume_only", "volume_and_helpful")
    sums = {arm: Counter() for arm in arms}
    bounds = [0, 0]
    volumes = defaultdict(list)
    volume_comparisons = Counter()
    volume_scores = {tag: mean for tag, mean in learned["mean_raters_24h"].items() if tag != "no_claim"}
    trial_bounds = [0, 0]
    trial_switches = 0
    forecasts = {
        t: (reader_scores[t], learned["activity_scores"][t])
        for t in TYPES
        if t != "no_claim"
    }
    for a, b in pair_posts(rows, fixed_writers=True):
        total += 1
        picks = {"arrival": a}
        for arm, scores in (("reader", reader_scores), ("joint", learned["scores"])):
            picks[arm] = b if ranked_second(a, b, tags, scores) else a
        prefer = prefer_challenger(
            forecasts.get(tags.get(a["post"])), forecasts.get(tags.get(b["post"]))
        )
        picks["both_forecasts"] = b if prefer else a
        left, right = tags.get(a["post"]), tags.get(b["post"])
        more_votes = ranked_second(a, b, tags, volume_scores)
        picks["volume_only"] = b if more_votes else a
        picks["volume_and_helpful"] = b if more_votes and prefer else a
        if prefer:
            trial_switches += 1
            for old, new in zip(a["notes"], b["notes"], strict=True):
                x, y = labels[old["note"]]["both"], labels[new["note"]]["both"]
                trial_bounds[0] += int(y is True) - int(x is not False)
                trial_bounds[1] += int(y is not False) - int(x is True)
        if picks["joint"]["post"] != picks["reader"]["post"]:
            switches += 1
            for old, new in zip(
                picks["reader"]["notes"], picks["joint"]["notes"], strict=True
            ):
                x = labels[old["note"]]["both"]
                y = labels[new["note"]]["both"]
                bounds[0] += int(y is True) - int(x is not False)
                bounds[1] += int(y is not False) - int(x is True)
        if any(
            labels[n["note"]]["both"] is None for row in (a, b) for n in row["notes"]
        ):
            continue
        complete += 1
        if left in volume_scores and right in volume_scores and volume_scores[left] != volume_scores[right]:
            higher, lower = (b, a) if more_votes else (a, b)
            for high, low in zip(higher["notes"], lower["notes"], strict=True):
                difference = labels[high["note"]]["raters_24h"] - labels[low["note"]]["raters_24h"]
                volume_comparisons["higher" if difference > 0 else "lower" if difference < 0 else "tied"] += 1
        for arm, row in picks.items():
            for n in row["notes"]:
                result = labels[n["note"]]
                sums[arm].update({k: int(result[k]) for k in ENDPOINTS})
                volumes[arm].append(result["raters_24h"])
    for arm, counts in volumes.items():
        sums[arm]["raters_24h_total"] = sum(counts)
        sums[arm]["raters_24h_median"] = median(counts)
    return {
        "matched_slots": total,
        "complete_slots": complete,
        "notes_per_arm": 2 * complete,
        "actual_rater_count_for_higher_forecast_same_writer": volume_comparisons,
        "joint_changes_vs_reader": switches,
        "joint_gain_bounds_vs_reader": bounds,
        "both_forecasts_changes_vs_arrival": trial_switches,
        "both_forecasts_gain_bounds_vs_arrival": trial_bounds,
        "arms": sums,
    }


def run(args):
    def read(path):
        return json.loads(path.read_text())

    training, universe, reader = map(
        read, (args.training, args.universe, args.reader_fit)
    )
    selected_posts = set()
    valid_groups = []
    for sample_path, tags_path in zip(args.samples, args.validation_tags, strict=True):
        _, valid, _ = cohort(training, universe, read(sample_path), reader)
        ids = {r["post"] for r in valid}
        if selected_posts & ids:
            raise ValueError("Overlapping holdouts")
        selected_posts.update(ids)
        valid_groups.append(
            (sample_path.stem, valid, load_tags(tags_path, reader["model"]))
        )
    notes = [n for r in training["rows"] for n in r["notes"]]
    if any(n["at"] + 120 * HOUR >= training["holdout_start"] for n in notes):
        raise ValueError("Training outcomes overlap the holdout")
    notes.extend(n for _, rows, _ in valid_groups for r in rows for n in r["notes"])
    if args.release < date.fromisoformat(training["snapshot"]):
        raise ValueError("Outcome archive predates the cohort")
    day = args.release
    directory = args.archive_root / day.strftime("%Y/%m/%d")
    votes = count_window(
        directory / "noteRatings" / args.shard, {n["note"]: n["at"] for n in notes}
    )
    records = read_release(args.archive_root, day, notes)
    horizon = int(
        datetime.combine(day - timedelta(days=2), datetime.min.time(), UTC).timestamp()
        * 1000
    )
    labels = {n["note"]: outcomes(n, votes, records, horizon) for n in notes}
    learned = fit(
        training["rows"], load_tags(args.training_tags, reader["model"]), labels
    )
    reader_scores = {
        tag: v["external_crh_score"] for tag, v in reader["scores"].items()
    }
    validation = {
        name: compare(rows, tags, labels, learned, reader_scores)
        for name, rows, tags in valid_groups
    }
    return {
        "release": day.isoformat(),
        "ratings_shard": args.shard,
        "model": reader["model"],
        "type_fit": reader["reader_fit"],
        "sampled_training_posts": len(training["rows"]),
        "sampled_holdout_posts": len(selected_posts),
        "training": learned,
        "validation": validation,
        "target": "At least ten distinct archived raters in 24h and first decisive status CRH by 72h.",
        "scope": "Two writers per historical post. One ratings shard. Absent vote groups and missing status records are unknown. Votes may also arrive after a Note becomes visible as Helpful.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "training",
        "training-tags",
        "universe",
        "reader-fit",
        "archive-root",
        "output",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("samples", "validation-tags"):
        parser.add_argument("--" + key, type=Path, nargs="+", required=True)
    parser.add_argument("--shard", default="ratings-00008.zip")
    parser.add_argument("--release", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2) + "\n")

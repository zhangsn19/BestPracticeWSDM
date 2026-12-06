"""Link a submitted note's own prepublication X score to its official quality outcome."""

import argparse
import json
import math
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

import qualification_ranker_reference
from quality import PUBLIC_AGE, rate
from retry_yield import read_events


def delivery_summary(rows, intake, positive_times, start, end):
    report = {}
    for name, lower, upper in (("before_scoring", 0, start), ("scoring", start, end)):
        coverage = Counter()
        durations = defaultdict(list)
        for mode, post, at, local, receipt, _ in rows:
            if mode != "public" or not lower <= at < upper:
                continue
            coverage["confirmed"] += 1
            if not (local and local == receipt):
                coverage["without_exact_receipt_text"] += 1
                continue
            times = intake.get(post)
            if times is None or not 0 <= times[0] <= times[1] <= at:
                coverage["missing_or_inconsistent_intake"] += 1
                continue
            created, seen = times
            checks = [
                s
                for s in positive_times.get((mode, post, receipt), ())
                if seen <= s <= at
            ]
            if len(checks) != 1:
                coverage[
                    "multiple_matching_positives" if checks else "no_matching_positive"
                ] += 1
                continue
            approved = checks[0]
            coverage["timed"] += 1
            durations["post_creation_to_first_seen"].append(seen - created)
            durations["first_seen_to_positive"].append(approved - seen)
            durations["positive_to_note_creation"].append(at - approved)
            durations["first_seen_to_note_creation"].append(at - seen)
        report[name] = {
            "coverage": {"confirmed": 0, "timed": 0, **coverage},
            "seconds": {
                k: {
                    "n": len(values),
                    "min": round(min(values), 3),
                    "median": round(median(values), 3),
                    "max": round(max(values), 3),
                }
                for k, values in durations.items()
            },
        }
    return report


def audit(db, log, start, end, now):
    rows = db.execute(
        """SELECT s.mode,s.post,s.at,s.draft_digest,s.receipt_digest,q.value FROM submissions s
           LEFT JOIN official_quality q ON q.mode=s.mode AND q.post=s.post
           WHERE s.stage='confirmed' AND s.note_id IS NOT NULL AND s.at<=?""",
        (now,),
    ).fetchall()
    at_by_text = {(m, p, receipt): at for m, p, at, _, receipt, _ in rows if receipt}
    prechecks = defaultdict(set)
    positive_times = defaultdict(list)
    shadow_texts = defaultdict(set)
    reference, frozen = qualification_ranker_reference.read(log.parent)
    receipt_predictions = defaultdict(lambda: defaultdict(set))
    events = read_events(log) if log.is_file() else ()
    for event in events:
        if event.get("event") != "draft_attempt" or event.get("verified") is not True:
            continue
        key = (event.get("mode"), event.get("post_id"), event.get("draft_hash"))
        score = event.get("score")
        try:
            timestamp = datetime.fromisoformat(event["at"])
        except (KeyError, TypeError, ValueError):
            continue
        if not timestamp.tzinfo or timestamp.timestamp() > now:
            continue
        prior = key in at_by_text and timestamp.timestamp() <= at_by_text[key]
        prediction = event.get("draft_ranker_shadow") or {}
        model = prediction.get("model_id")
        above = prediction.get("above_training_median")
        if model and type(above) is bool and all(key):
            shadow_texts[model, key[0]].add((key[1], key[2]))
            if prior:
                receipt_predictions[key][model, "training"].add(above)
                value = prediction.get("value")
                if (
                    model == reference.get("model_id")
                    and frozen is not None
                    and timestamp.timestamp() >= frozen
                    and type(value) in (int, float)
                    and math.isfinite(value)
                ):
                    receipt_predictions[key][model, "qualification"].add(
                        value > reference["qualification_median"]
                    )
        if prior and type(score) in (float, int) and math.isfinite(score):
            prechecks[key].add(score)
            if key[0] == "public" and score > 0 and event.get("outcome") == "positive":
                positive_times[key].append(timestamp.timestamp())

    first_public = min((r[2] for r in rows if r[0] == "public"), default=math.inf)
    samples = defaultdict(list)
    attribution = defaultdict(Counter)
    calibration = []
    shadow_receipts = defaultdict(list)
    for mode, post, at, local, receipt, value in rows:
        if mode == "test":
            period = "qualification"
        elif at < start:
            period = "before_scoring"
        elif at < end:
            period = "scoring"
        else:
            continue
        stats = attribution[period]
        stats["confirmed"] += 1
        if receipt and local == receipt:
            for (ident, reference_type), bands in receipt_predictions.get(
                (mode, post, receipt), {}
            ).items():
                if len(bands) == 1:
                    shadow_receipts[
                        ident, period, reference_type, next(iter(bands))
                    ].append((mode == "test" or now - at >= PUBLIC_AGE, value))
        scores = prechecks.get((mode, post, receipt), set())
        if not receipt:
            stats["receipt_text_unavailable"] += 1
        elif local and local != receipt:
            stats["receipt_text_changed"] += 1
        elif len(scores) != 1:
            stats["ambiguous_score" if scores else "no_matching_prior_score"] += 1
        else:
            score = next(iter(scores))
            stats["exact_prior_score"] += 1
            if mode == "test" and at < first_public and score > 0:
                calibration.append(score)
            samples[period].append(
                (score, mode == "test" or now - at >= PUBLIC_AGE, value)
            )
    cutoff = median(calibration) if calibration else None
    report = {
        "comparison_threshold": cutoff,
        "qualification_scores_for_median": len(calibration),
        "selection": "Positive qualification scores from exact receipt-text matches before the first confirmed public note. Compare the serving gate (>0) and scores strictly above this median.",
        "endpoint": "Joint three High for test notes and CRH observed at 72–84 hours for mature public submissions. Only confirmed submissions can have an official outcome here.",
    }
    intake = {
        p: (created, seen)
        for p, created, seen in db.execute(
            "SELECT post,created,seen_at FROM public_feed_impressions"
        )
    }
    report["public_delivery_seconds"] = delivery_summary(
        rows, intake, positive_times, start, end
    )
    shadow = {}
    if reference:
        report["qualification_draft_ranker_reference"] = reference
    for (ident, mode), texts in sorted(shadow_texts.items()):
        counts = Counter(post for post, digest in texts)
        item = shadow.setdefault(ident, {"coverage": {}, "official_by_period": {}})
        item["coverage"][mode] = {
            "verified_draft_versions": len(texts),
            "posts": len(counts),
            "posts_with_multiple_versions": sum(n >= 2 for n in counts.values()),
        }
        for period in (
            ("qualification",) if mode == "test" else ("before_scoring", "scoring")
        ):
            references = [("training", "official_by_period")]
            if ident == reference.get("model_id"):
                references.append(
                    ("qualification", "official_after_qualification_freeze")
                )
            for name, section in references:
                groups = {}
                for above, prefix in ((False, "through"), (True, "above")):
                    data = shadow_receipts[ident, period, name, above]
                    groups[f"{prefix}_{name}_median"] = {
                        "exact_submissions": len(data),
                        "too_young": sum(not mature for mature, _ in data),
                        "official_quality": rate(
                            [value for mature, value in data if mature]
                        ),
                    }
                item.setdefault(section, {})[period] = groups
    report["draft_ranker_shadow"] = shadow
    for period in ("qualification", "before_scoring", "scoring"):
        groups = {"nonpositive": [], "positive": []}
        if cutoff is not None:
            groups.update(positive_through_threshold=[], above_comparison_threshold=[])
        for score, mature, value in samples[period]:
            groups["positive" if score > 0 else "nonpositive"].append((mature, value))
            if cutoff is not None and score > 0:
                band = (
                    "above_comparison_threshold"
                    if score > cutoff
                    else "positive_through_threshold"
                )
                groups[band].append((mature, value))
        report[period] = {
            "attribution": dict(attribution[period]),
            "score_groups": {
                group: {
                    "confirmed": len(data),
                    "too_young": sum(not mature for mature, _ in data),
                    "official_quality": rate(
                        [value for mature, value in data if mature]
                    ),
                }
                for group, data in groups.items()
            },
        }
    return report


if __name__ == "__main__":
    from compete import END, START

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    args = parser.parse_args()
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(json.dumps(audit(db, args.log, START, END, time.time()), indent=2))

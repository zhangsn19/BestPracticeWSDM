"""Check a frozen topic ranking on two independent API writers' Notes on the same posts."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import UTC, date, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path

from public_length_pairs import extract, post_age_ms
from public_priority_followup import read_release, state_at
from public_priority_types import RULE, TYPES
from public_rating_landmarks import FIELDS, first_transition
from public_reader_context import contrast
from public_slot_priority import claim_types
from quality import rating_label
from rating_lag import enrolled_writers, tables
from research_plan import save_plan
from source_history import HOUR, periods


def population(notes, writers, bounds, canonical):
    posts = defaultdict(dict)
    for row in notes:
        pid, nid, writer = row["tweetId"], row["noteId"], row["noteAuthorParticipantId"]
        at = int(row["createdAtMillis"])
        if (
            writer not in writers
            or row["classification"] != "MISINFORMED_OR_POTENTIALLY_MISLEADING"
            or not pid.isascii()
            or not pid.isdecimal()
            or not bounds[0] <= at < bounds[-1]
            or not 0 <= post_age_ms(pid, at) < 8 * HOUR
        ):
            continue
        length, urls = extract(row["summary"])
        if not length or not urls:
            continue
        note = {"note": nid, "writer": writer, "at": at}
        value = (note, sha256(row["summary"].strip().encode()).digest(), urls)
        if nid in posts[pid] and posts[pid][nid] != value:
            raise ValueError("Conflicting Note records in the same release")
        posts[pid][nid] = value
    counts = Counter()
    rows = []
    for pid, values in posts.items():
        ordered = sorted(values.values(), key=lambda n: (n[0]["at"], n[0]["note"]))
        first = ordered[0]
        if first[0]["at"] < bounds[2]:
            continue
        counts["holdout"] += 1
        if pid in canonical:
            if (first[0]["at"], first[0]["note"]) != (
                canonical[pid]["at"],
                canonical[pid]["note"],
            ):
                raise ValueError("First Note differs from the frozen cohort")
            counts["canonical_first"] += 1
        second = next(
            (x for x in ordered if x[0]["writer"] != first[0]["writer"]), None
        )
        if second is None:
            continue
        counts["multi"] += 1
        counts["canonical_multi"] += pid in canonical
        rows.append(
            {
                "post": pid,
                "notes": [first[0], second[0]],
                "same_text": first[1] == second[1],
                "same_urls": first[2] == second[2],
            }
        )
    if counts["canonical_first"] != len(canonical):
        raise ValueError("Some frozen posts were missing from this release")
    return rows, dict(counts)


def new_sample(rows, middle, excluded, training_hashes, limit):
    eligible = [
        r
        for r in rows
        if r["post"] not in excluded
        and sha256(r["post"].encode()).hexdigest() not in training_hashes
    ]
    ids = []
    for later in (False, True):
        group = [r for r in eligible if (r["notes"][0]["at"] >= middle) == later]
        group.sort(
            key=lambda r: sha256(
                ("writer-replication-v1/" + r["post"]).encode()
            ).digest()
        )
        ids.extend(r["post"] for r in group[:limit])
    return ids, len(eligible)


def freeze(args):
    old = json.loads(args.canonical.read_text())
    fit = json.loads(args.fit.read_text())
    prior = json.loads(args.type_sample.read_text())
    if old["fit"] != fit["reader_fit"] or prior["snapshot"] != old["snapshot"]:
        raise ValueError("Inconsistent frozen inputs")
    canonical = {r["post"]: r for r in old["rows"]}
    bounds = periods(date.fromisoformat(old["snapshot"]))
    rows, coverage = population(
        tables(args.notes, FIELDS), enrolled_writers(args.enrollment), bounds, canonical
    )
    excluded = canonical.keys() | {r[0] for group in prior["groups"] for r in group}
    ids, count = new_sample(
        rows, old["middle"], excluded, set(fit["training_post_hashes"]), args.per_period
    )
    save_plan(
        args.universe,
        {
            "snapshot": old["snapshot"],
            "middle": old["middle"],
            "counts": coverage,
            "rows": rows,
        },
    )
    save_plan(
        args.sample,
        {
            "fit": old["fit"],
            "per_period": args.per_period,
            "available": count,
            "selected": ids,
        },
    )


def writer_outcomes(notes, first_release, latest, horizon):
    labels = {"first_crh_by_72h": [], "at_seven_days": [], "latest": []}
    for note in notes:
        nid, at = note["note"], note["at"]
        first = first_release.get(nid)
        event, hours = first_transition(first, at) if first else ("unknown", None)
        labels["first_crh_by_72h"].append(
            None if event == "unknown" else event == "CRH" and hours <= 72
        )
        row = latest.get(nid)
        week = state_at(row, at + 168 * HOUR, horizon)
        current = rating_label(row["currentStatus"]) if row else None
        for key, label in (("at_seven_days", week), ("latest", current)):
            labels[key].append(None if label is None else label == "CRH")
    return labels


def training_sample(args):
    prior = json.loads(args.type_sample.read_text())
    universe = json.loads(args.universe.read_text())
    fit = json.loads(args.fit.read_text())
    if prior["snapshot"] != universe["snapshot"]:
        raise ValueError("Training and validation releases differ")
    start, end, holdout, _ = periods(date.fromisoformat(universe["snapshot"]))
    rows, _ = population(
        tables(args.notes, FIELDS),
        enrolled_writers(args.enrollment),
        (start, end, start, end),
        {},
    )
    excluded = {r["post"] for r in universe["rows"]} | {
        r[0] for g in prior["groups"] for r in g
    }
    hashes = set(fit["training_post_hashes"])
    rows = [
        r
        for r in rows
        if r["post"] not in excluded
        and sha256(r["post"].encode()).hexdigest() not in hashes
        and r["notes"][1]["at"] + 216 * HOUR < holdout
    ]
    rows.sort(
        key=lambda r: sha256(
            ("reader-replication-fit-v1/" + r["post"]).encode()
        ).digest()
    )
    return {
        "rule": "mean-seven-day-crh-two-writers-v1",
        "model": fit["model"],
        "fit": fit["reader_fit"],
        "snapshot": universe["snapshot"],
        "holdout_start": holdout,
        "training_end": end,
        "available": len(rows),
        "rows": rows[: args.posts],
        "prior_posts": 20,
    }


def calibrate(sample, tags, records):
    seen = set()
    cells = defaultdict(Counter)
    eligible_at = sample["holdout_start"] - 48 * HOUR
    for r in sample["rows"]:
        pid = r["post"]
        a, b = r["notes"]
        if (
            pid in seen
            or a["writer"] == b["writer"]
            or max(a["at"], b["at"]) + 168 * HOUR >= eligible_at
        ):
            raise ValueError("Repeated or immature training example")
        seen.add(pid)
        tag = tags.get(pid)
        if tag not in TYPES:
            continue
        c = cells[tag]
        c["classified"] += 1
        values = [
            state_at(records.get(n["note"]), n["at"] + 168 * HOUR, eligible_at)
            for n in (a, b)
        ]
        if None not in values:
            c["known_posts"] += 1
            c["crh_notes"] += values.count("CRH")
    known = sum(c["known_posts"] for c in cells.values())
    if not known:
        raise ValueError("No training posts with two known outcomes")
    prior = sum(c["crh_notes"] for c in cells.values()) / (2 * known)
    # One post has unit weight even when both of its writers agree.
    weights = {}
    for tag in TYPES:
        c = cells[tag]
        n = c["known_posts"]
        weights[tag] = (
            (c["crh_notes"] / 2 + sample["prior_posts"] * prior)
            / (n + sample["prior_posts"])
            if n >= 30
            else prior
        )
    return {
        "rule": sample["rule"],
        "reader_fit": sample["fit"],
        "release": sample["snapshot"],
        "holdout_start": sample["holdout_start"],
        "model": sample["model"],
        "sampled": len(seen),
        "known_posts": known,
        "pooled": prior,
        "prior_posts": sample["prior_posts"],
        "by_type": cells,
        "weights": weights,
        "training_post_hashes": sorted(sha256(p.encode()).hexdigest() for p in seen),
    }


def before_first_decision(row, latest, horizon):
    first, second = row["notes"]
    return awaiting_first_decision(first, second["at"], latest, horizon)


def awaiting_first_decision(note, at, latest, horizon):
    history = latest.get(note["note"])
    if history is None or at < note["at"] or at > horizon:
        return None
    label, _ = first_transition(history, note["at"])
    if label == "no_recorded_transition":
        return True if state_at(history, at, horizon) == "NMR" else None
    if label in ("CRH", "CRNH"):
        first_at = int(history["timestampMillisOfFirstNonNMRStatus"])
        if at < first_at:
            return True if state_at(history, at, horizon) == "NMR" else None
        if state_at(history, first_at, horizon) == label:
            return False
    return None


def agreement(rows, labels):
    counts = Counter()
    names = {
        (True, True): "both",
        (True, False): "first_only",
        (False, True): "second_only",
        (False, False): "neither",
    }
    for r in rows:
        first, second = labels[r["post"]]["at_seven_days"]
        counts[names.get((first, second), "missing")] += 1
    return dict(counts)


def ranked_second(a, b, tags, weights):
    x, y = tags.get(a["post"]), tags.get(b["post"])
    return x in weights and y in weights and weights[y] > weights[x]


def compare(pairs, scores, tags, labels, alternative=None):
    coverage = Counter()
    endpoints = defaultdict(Counter)
    challenger = defaultdict(lambda: defaultdict(Counter))
    for a, b in pairs:
        switch = ranked_second(a, b, tags, scores)
        other = (
            ranked_second(a, b, tags, alternative) if alternative is not None else None
        )
        coverage.update(
            slots=1,
            ranked_switches=int(switch),
            both_classified=int(all(tags.get(r["post"]) for r in (a, b))),
        )
        for endpoint, left in labels[a["post"]].items():
            right = labels[b["post"]][endpoint]
            c = endpoints[endpoint]
            if other is not None:
                baseline, candidate = (right if s else left for s in (switch, other))
                compare_cells = challenger[endpoint]
                for i, name in enumerate(("first", "second")):
                    contrast(
                        compare_cells[name],
                        baseline[i],
                        candidate[i],
                        same=other == switch,
                    )
                if None not in left and None not in right:
                    paired = compare_cells["four_known"]
                    paired["slots"] += 1
                    paired["changed"] += int(switch != other)
                    for i, name in enumerate(("first", "second")):
                        paired["incumbent_" + name] += int(baseline[i])
                        paired["challenger_" + name] += int(candidate[i])
                    paired["incumbent_both"] += int(all(baseline))
                    paired["challenger_both"] += int(all(candidate))
            # A joint comparison needs known outcomes for both writers on both candidates.
            if None in left or None in right:
                c["missing_four_outcomes"] += 1
            else:
                c["complete_slots"] += 1
                c["complete_switches"] += int(switch)
                selected = right if switch else left
                for idx, writer in enumerate(("first", "second")):
                    c["fifo_" + writer] += int(left[idx])
                    c["ranked_" + writer] += int(selected[idx])
                    c["gain_" + writer] += int(selected[idx] and not left[idx])
                    c["loss_" + writer] += int(left[idx] and not selected[idx])
                c["fifo_both"] += int(all(left))
                c["ranked_both"] += int(all(selected))
                c["fifo_either"] += int(any(left))
                c["ranked_either"] += int(any(selected))
                if left[0] != right[0] and left[1] != right[1]:
                    key = (
                        "writers_favor_same_post"
                        if left[0] == left[1]
                        else "writers_favor_opposite_posts"
                    )
                    c[key] += 1
            # Repeated missing outcomes for an unchanged choice cancel exactly.
            for i, writer in enumerate(("first", "second")):
                c["net_low_" + writer] += int(switch) * (
                    int(right[i] is True) - int(left[i] is not False)
                )
                c["net_high_" + writer] += int(switch) * (
                    int(right[i] is not False) - int(left[i] is True)
                )
    return {
        "coverage": dict(coverage),
        "endpoints": endpoints,
        **({"new_fit_vs_original": challenger} if alternative is not None else {}),
    }


def pair_posts(rows, fixed_writers):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(n["writer"] for n in row["notes"]) if fixed_writers else ()
        groups[key].append(row)
    pairs = []
    for group in groups.values():
        group.sort(key=lambda r: int(r["post"]))
        pairs.extend(zip(group[::2], group[1::2]))
    return pairs


def matched_seven_day_summary(periods):
    """Keep one paired denominator for all policies and account for unobserved ratings."""
    summary = {}
    for period, data in periods.items():
        matched = data["rankings"]["same_ordered_writers"]
        week = matched["endpoints"].get("at_seven_days", {})
        counts = {
            "posts": data["posts"],
            "unpaired_posts": matched["unpaired"],
            "paired_slots": matched["coverage"]["slots"],
            "four_known_slots": week.get("complete_slots", 0),
            "fifo_crh": [
                week.get("fifo_" + writer, 0) for writer in ("first", "second")
            ],
            "reader_ranked_crh": [
                week.get("ranked_" + writer, 0) for writer in ("first", "second")
            ],
            "ranked_minus_fifo_bounds_all_slots": [
                [week.get("net_low_" + writer, 0), week.get("net_high_" + writer, 0)]
                for writer in ("first", "second")
            ],
        }
        if "new_fit_vs_original" in matched:
            new = matched["new_fit_vs_original"].get("at_seven_days", {})
            complete = new.get("four_known", {})
            counts["refit_crh"] = [
                complete.get("challenger_" + w, 0) for w in ("first", "second")
            ]
            counts["refit_minus_ranked_bounds_all_slots"] = [
                [new.get(w, {}).get("net_lower", 0), new.get(w, {}).get("net_upper", 0)]
                for w in ("first", "second")
            ]
        summary[period] = counts
    return summary


def report(args):
    old, pop, sample, fit = (
        json.loads(p.read_text())
        for p in (args.canonical, args.universe, args.sample, args.fit)
    )
    if not (
        old["fit"] == sample["fit"] == fit["reader_fit"]
        and old["snapshot"] == pop["snapshot"]
        and old["middle"] == pop["middle"]
    ):
        raise ValueError("Study dates or frozen rules differ")
    cohort = {r["post"]: r for r in old["rows"]}
    selected = set(sample["selected"])
    if len(selected) != len(sample["selected"]) or selected & cohort.keys():
        raise ValueError("Expected disjoint, unique post IDs")
    rows = [r for r in pop["rows"] if r["post"] in cohort or r["post"] in selected]
    found = {r["post"] for r in rows}
    if not selected <= found or len(rows) != len(found):
        raise ValueError("Repeated post or missing selection")
    incumbent = {t: v["external_crh_score"] for t, v in fit["scores"].items()}
    calibration = json.loads(args.calibration.read_text()) if args.calibration else None
    if calibration:
        hashes = set(calibration["training_post_hashes"])
        if (
            calibration["reader_fit"] != old["fit"]
            or calibration["model"] != fit["model"]
            or calibration["release"] != old["snapshot"]
            or set(calibration["weights"]) != set(TYPES)
            or any(
                r["notes"][0]["at"] < calibration["holdout_start"]
                or sha256(r["post"].encode()).hexdigest() in hashes
                for r in rows
            )
        ):
            raise ValueError("Challenger training overlaps or differs from evaluation")
    with closing(
        sqlite3.connect(args.tags.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        tags = {
            pid: tag
            for pid, tag in db.execute(
                "SELECT post,tag FROM tags WHERE model=? AND rule=?",
                (fit["model"], RULE),
            )
            if pid in selected
        }
    tags.update({pid: r["tag"] for pid, r in cohort.items()})
    dates = date.fromisoformat(old["snapshot"]), args.release
    if dates[1] < dates[0]:
        raise ValueError("Follow-up release predates the cohort")
    notes = [n for r in rows for n in r["notes"]]
    first = read_release(args.archive_root, dates[0], notes)
    latest = (
        first
        if dates[1] == dates[0]
        else read_release(args.archive_root, dates[1], notes)
    )
    horizon = (
        int(datetime.combine(dates[1] - timedelta(days=2), time.min, UTC).timestamp())
        * 1000
    )
    labels = {
        r["post"]: writer_outcomes(r["notes"], first, latest, horizon) for r in rows
    }
    for pid in found & cohort.keys():
        if labels[pid]["first_crh_by_72h"][0] != cohort[pid]["crh"]:
            raise ValueError("Frozen first-writer outcome did not reproduce")
    groups = {}
    for set_name, ids in (
        ("original_multiwriter_subset", cohort.keys()),
        ("fresh_multiwriter_sample", selected),
    ):
        part = {}
        for period in ("earlier", "later"):
            group = [
                r
                for r in rows
                if r["post"] in ids
                and (r["notes"][0]["at"] >= old["middle"]) == (period == "later")
            ]
            rankings = {}
            for name, subset, matched in (
                ("all", group, False),
                ("same_ordered_writers", group, True),
                (
                    "same_writers_within_one_hour",
                    [
                        r
                        for r in group
                        if not r["same_text"]
                        and r["notes"][1]["at"] - r["notes"][0]["at"] <= HOUR
                    ],
                    True,
                ),
            ):
                pairs = pair_posts(subset, matched)
                rankings[name] = {
                    "posts": len(subset),
                    "unpaired": len(subset) - 2 * len(pairs),
                    **compare(
                        pairs,
                        incumbent,
                        tags,
                        labels,
                        calibration["weights"] if calibration else None,
                    ),
                }
            timing = {
                r["post"]: before_first_decision(r, latest, horizon) for r in group
            }
            early = [r for r in group if timing[r["post"]] is True]
            part[period] = {
                "posts": len(group),
                "classified": sum(tags.get(r["post"]) is not None for r in group),
                "same_text": sum(r["same_text"] for r in group),
                "rankings": rankings,
                "seven_day_same_post": agreement(group, labels),
                "first_rating_at_second_publication": {
                    "no_decisive_status_yet": len(early),
                    "had_decisive_status": sum(v is False for v in timing.values()),
                    "unknown": sum(v is None for v in timing.values()),
                    "seven_day_outcomes_before_first_decision": agreement(
                        early, labels
                    ),
                    "before_first_decision_within_one_hour_different_text_and_urls": agreement(
                        [
                            r
                            for r in early
                            if not r["same_text"]
                            and not r["same_urls"]
                            and r["notes"][1]["at"] - r["notes"][0]["at"] <= HOUR
                        ],
                        labels,
                    ),
                },
            }
        groups[set_name] = part
    return {
        "source_release": old["snapshot"],
        "status_release": args.release.isoformat(),
        "model": fit["model"],
        "fit": fit["reader_fit"],
        "archive_counts": pop["counts"],
        "fresh_sampled": len(selected),
        "training": {
            k: v for k, v in calibration.items() if k != "training_post_hashes"
        }
        if calibration
        else None,
        "groups": groups,
        "fresh_matched_at_seven_days": matched_seven_day_summary(
            groups["fresh_multiwriter_sample"]
        ),
        "method": "Select the earliest timely sourced Note and the earliest Note from another API writer on the same post before reading outcomes. Within each time slice pair posts in chronological post order. Same-ordered-writer pairs hold both author IDs and their writing order fixed. The frozen type score selects one post with FIFO on ties and missing classifications.",
        "limits": "Multiple writers chose to annotate these posts. The matched design controls writer identity and order across candidate posts, but does not assign authors, isolate exposure or establish a team submission probability. Conditioning on both outcomes being known can change the sample; marginal net bounds include every paired slot.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    f = sub.add_parser("freeze")
    t = sub.add_parser("training-sample")
    for field in ("notes", "enrollment"):
        for cmd in (f, t):
            cmd.add_argument("--" + field, type=Path, nargs="+", required=True)
    for cmd in (f, t):
        cmd.add_argument("--type-sample", type=Path, required=True)
    t.add_argument(
        "--posts", type=int, choices=range(1, 5001), metavar="1..5000", default=1200
    )
    f.add_argument(
        "--per-period", type=int, choices=range(1, 5001), metavar="1..5000", default=600
    )
    c = sub.add_parser("classify")
    learn = sub.add_parser("train")
    j = sub.add_parser("report")
    for cmd in (f, j):
        cmd.add_argument("--canonical", type=Path, required=True)
    for cmd in (f, t, j):
        cmd.add_argument("--universe", type=Path, required=True)
    for cmd in (f, c, t, j):
        cmd.add_argument("--fit", type=Path, required=True)
    for cmd in (f, c, t, learn, j):
        cmd.add_argument("--sample", type=Path, required=True)
    for cmd in (c, learn, j):
        cmd.add_argument("--tags", type=Path, required=True)
    for cmd in (learn, j):
        cmd.add_argument("--archive-root", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    j.add_argument("--calibration", type=Path)
    j.add_argument("--release", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args)
    elif args.action == "training-sample":
        save_plan(args.sample, training_sample(args))
    elif args.action == "train":
        sample = json.loads(args.sample.read_text())
        cases = [n for r in sample["rows"] for n in r["notes"]]
        records = read_release(
            args.archive_root, date.fromisoformat(sample["snapshot"]), cases
        )
        with closing(
            sqlite3.connect(args.tags.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            tags = dict(
                db.execute(
                    "SELECT post,tag FROM tags WHERE model=? AND rule=?",
                    (sample["model"], RULE),
                )
            )
        save_plan(args.output, calibrate(sample, tags, records))
    elif args.action == "classify":
        selected = json.loads(args.sample.read_text())
        fit = json.loads(args.fit.read_text())
        if selected["fit"] != fit["reader_fit"]:
            parser.error("Sample and fit do not match")
        ids = (
            set(selected["selected"])
            if "selected" in selected
            else {r["post"] for r in selected["rows"]}
        )
        with closing(sqlite3.connect(args.tags)) as cache:
            claim_types(ids, cache, fit["model"])
    else:
        args.output.write_text(json.dumps(report(args), indent=2) + "\n")

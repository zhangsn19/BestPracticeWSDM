"""Compare rating activity and first Helpful status on English and other API-written Notes."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from fractions import Fraction
from hashlib import sha256
from math import prod
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from public_length_pairs import read_notes
from public_note_language import detector, language
from public_rating_landmarks import FIELDS, archived_transitions
from rating_lag import enrolled_writers, statuses, tables
from source_history import HOUR


def observed_raters(archives, selected):
    """Consume the full shards, deduplicating each observed contributor per Note at fixed ages."""
    voters = {nid.encode(): {} for nid in selected}
    inventory = {}
    for path in archives:
        with ZipFile(path) as archive, archive.open(path.stem + ".tsv") as stream:
            header = stream.readline().decode("utf-8-sig").rstrip().split("\t")
            if header[:3] != ["noteId", "raterParticipantId", "createdAtMillis"]:
                raise ValueError("Unexpected public rating schema")
            level_index = header.index("helpfulnessLevel")
            first = last = None
            ordered = True
            scanned = 0
            for line in stream:
                nid, _, tail = line.partition(b"\t")
                number = int(nid)
                if first is None:
                    first = number
                if last is not None and number < last:
                    ordered = False
                last = number
                scanned += 1
                if nid not in voters:
                    continue
                fields = tail.split(b"\t", level_index)
                if fields[level_index - 1] not in (
                    b"HELPFUL",
                    b"SOMEWHAT_HELPFUL",
                    b"NOT_HELPFUL",
                ):
                    continue
                rater = fields[0]
                elapsed = int(fields[1]) - selected[nid.decode()].at
                if rater and 0 <= elapsed <= 72 * HOUR:
                    people = voters[nid]
                    people[rater] = min(people.get(rater, elapsed), elapsed)
            inventory[path.name] = {
                "rows": scanned,
                "first_note_id": str(first),
                "last_note_id": str(last),
                "nondecreasing_note_ids": ordered,
            }
    return {k.decode(): v for k, v in voters.items()}, inventory


def summarize(ids, labels, voters):
    result = {
        "notes": len(ids),
        "known_status": sum(i in labels for i in ids),
        "first_crh_by_72h": sum(labels.get(i, False) for i in ids),
    }
    for h in (8, 72):
        participants = set()
        totals = []
        for nid in ids:
            seen = {v for v, age in voters[nid].items() if age <= h * HOUR}
            participants.update(seen)
            totals.append(len(seen))
        result[f"published_raters_by_{h}h"] = {
            "unique_participants": len(participants),
            "note_rater_pairs": sum(totals),
            "median_per_note": median(totals) if totals else None,
            "mean_per_note": round(sum(totals) / len(totals), 2) if totals else None,
            "notes_with_any": sum(x > 0 for x in totals),
            "notes_with_at_least_5": sum(x >= 5 for x in totals),
        }
    return result


def matched_difference(groups, labels, voters):
    """Use the same distribution of writer and week in both groups, weighting by overlap."""
    strata = []
    for arms in groups.values():
        if not arms["english"] or not arms["other"]:
            continue
        a, b = arms["english"], arms["other"]
        result = {}
        for name, ids in (("english", a), ("other", b)):
            known = [i for i in ids if i in labels]
            result[name] = (
                sum(labels[i] for i in known),
                len(known),
                sum(len(voters[i]) for i in ids),
                len(ids),
            )
        strata.append(result)

    def standardized(count, denom):
        totals = Counter()
        weight = 0
        for row in strata:
            w = min(row[arm][denom] for arm in ("english", "other"))
            if w:
                weight += w
                for arm in row:
                    totals[arm] += w * Fraction(row[arm][count], row[arm][denom])
        return {
            "overlap_weight_per_arm": weight,
            **{
                arm: round(float(totals[arm] / weight), 5) if weight else None
                for arm in ("english", "other")
            },
        }

    return {
        "overlapping_writer_weeks": len(strata),
        "first_crh_fraction_known": standardized(0, 1),
        "mean_published_raters_72h": standardized(2, 3),
    }


def equal_volume_reach(by_week, voters):
    """Expected distinct participants at equal English and non-English Note counts in each week."""
    sizes = {
        w: min(len(arms["english"]), len(arms["other"])) for w, arms in by_week.items()
    }
    result = {}
    for arm in ("english", "other"):
        never_seen = {}
        for w, arms in by_week.items():
            ids = arms[arm]
            counts = Counter(rater for nid in ids for rater in voters[nid])
            n, m = len(ids), sizes[w]
            # Probability of omitting each of k distinct Notes in a sample of m without replacement.
            miss = {
                k: (prod((n - m - i) / (n - i) for i in range(k)) if k <= n - m else 0)
                for k in set(counts.values())
            }
            for rater, k in counts.items():
                never_seen[rater] = never_seen.get(rater, 1) * miss[k]
        result[arm] = round(sum(1 - p for p in never_seen.values()), 1)
    return {
        "notes_per_arm_by_week": sizes,
        "expected_distinct_published_raters_72h": result,
    }


def run(root, snapshot, per_week):
    end = datetime.combine(snapshot - timedelta(days=7), datetime.min.time(), UTC)
    start = end - timedelta(weeks=4)
    start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)

    def files(sub):
        return sorted((root / sub).glob("*.zip"))

    if not all(
        files(sub)
        for sub in ("notes", "userEnrollment", "noteStatusHistory", "noteRatings")
    ):
        raise ValueError(
            "Expected same-release notes, enrollment, status and rating shards"
        )
    writers = enrolled_writers(files("userEnrollment"))
    rows, _, _ = read_notes(
        (
            r
            for r in tables(files("notes"), FIELDS)
            if r["noteAuthorParticipantId"] in writers
        ),
        (),
        start_ms,
        end_ms,
        include_missing=True,
    )
    weeks = defaultdict(list)
    for n in rows:
        weeks[(n.at - start_ms) // (168 * HOUR)].append(n)
    selected = {}
    week_of = {}
    for w, cohort in weeks.items():
        sample = sorted(
            cohort,
            key=lambda n: sha256(
                ("public-language-raters-v1/" + n.note).encode()
            ).digest(),
        )[:per_week]
        for n in sample:
            selected[n.note] = n
            week_of[n.note] = w
    engine = detector()
    languages = {
        nid: language(n.summary, engine) or "unknown" for nid, n in selected.items()
    }
    del engine
    transitions = archived_transitions(
        statuses(files("noteStatusHistory")), {k: n.at for k, n in selected.items()}
    )
    labels = {
        nid: (s == "CRH" and h <= 72)
        for nid, (s, h) in transitions.items()
        if s != "unknown"
    }
    voters, inventory = observed_raters(files("noteRatings"), selected)
    by_lang, by_group, by_week, by_writer_week = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(lambda: defaultdict(list)),
        defaultdict(lambda: defaultdict(list)),
    )
    for nid, lang in languages.items():
        group = (
            "unknown" if lang == "unknown" else "english" if lang == "en" else "other"
        )
        w = week_of[nid]
        by_lang[lang].append(nid)
        by_group[group].append(nid)
        by_week[w][group].append(nid)
        by_writer_week[selected[nid].writer, w][group].append(nid)

    def summaries(groups):
        return {k: summarize(ids, labels, voters) for k, ids in groups.items()}

    raters = {g: {r for nid in ids for r in voters[nid]} for g, ids in by_group.items()}
    return {
        "snapshot": snapshot.isoformat(),
        "start_utc": start.date().isoformat(),
        "end_exclusive_utc": end.date().isoformat(),
        "method": "Fixed hash sample within each of four weeks. Sourced misleading-post Notes published within eight hours of the original by snapshot apiEarnedIn writers. Language detection uses Lingua 2.1.1 on prose after URLs and handles are stripped. Count unique public contributor IDs within each Note and age window. Missing status is unknown. CRH means first decisive status Helpful by age 72h.",
        "rating_scope": "Observed in the supplied shards. Partial inventories give lower bounds on participation. Raters can rate several languages. Public IDs do not identify spoken languages.",
        "eligible_by_week": {w: len(v) for w, v in weeks.items()},
        "sample_cap_per_week": per_week,
        "sampled": len(selected),
        "shards": inventory,
        "sample_ids_inside_verified_ordered_shard": sum(
            any(
                v["nondecreasing_note_ids"]
                and int(v["first_note_id"]) < int(nid) < int(v["last_note_id"])
                for v in inventory.values()
            )
            for nid in selected
        ),
        "groups": summaries(by_group),
        "languages": summaries(by_lang),
        "weeks": {w: summaries(g) for w, g in by_week.items()},
        "participants_on_both_english_and_other_by_72h": len(
            raters.get("english", set()) & raters.get("other", set())
        ),
        "equal_weekly_note_counts": equal_volume_reach(by_week, voters),
        "equal_weekly_notes_english_vs_single_language": {
            lang: equal_volume_reach(
                {
                    w: {
                        "english": arms["english"],
                        "other": [n for n in arms["other"] if languages[n] == lang],
                    }
                    for w, arms in by_week.items()
                },
                voters,
            )
            for lang in ("es", "ja")
        },
        "within_writer_week": matched_difference(by_writer_week, labels, voters),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--snapshot", type=date.fromisoformat, required=True)
    parser.add_argument("--per-week", type=int, default=1500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_week < 1:
        parser.error("--per-week must be positive")
    result = run(args.root, args.snapshot, args.per_week)
    args.output.write_text(json.dumps(result, indent=2) + "\n")

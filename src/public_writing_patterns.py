"""Compare fixed writing and timing groups in two successive two-week API Note cohorts."""

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from itertools import combinations
from pathlib import Path

from public_length_pairs import LINK, post_age_ms, read_notes
from public_note_language import detector, language
from public_rating_landmarks import FIELDS, archived_transitions
from rating_lag import enrolled_writers, statuses, tables
from source_history import HOUR
from writer_crossover import author_blocks

TAGS = {
    "factual_error": "misleadingFactualError",
    "missing_context": "misleadingMissingImportantContext",
    "unverified_claim": "misleadingUnverifiedClaimAsFact",
    "manipulated_media": "misleadingManipulatedMedia",
    "outdated": "misleadingOutdatedInformation",
    "satire": "misleadingSatire",
}
YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


# Keep the cue and its wording controls in one Note language.
WRITING_CUES = {
    "satire": re.compile(r"\b(?:satir(?:e|ic|ical)|parod(?:y|ies|ic|ical))\b", re.IGNORECASE),
    "unverified_claim": re.compile(
        r"\b(?:unconfirmed|unverified|no (?:credible |reliable |official )?(?:evidence|confirmation)|"
        r"(?:has|have) not (?:been )?(?:confirmed|verified))\b", re.IGNORECASE
    ),
    "manipulated_media": re.compile(r"\b(?:19|20)\d{2}\b"),
}


def features(note):
    age = post_age_ms(note.post, note.at) / HOUR
    prose = LINK.sub(" ", note.summary)
    return {
        **{"cue_" + tag: "present" if pattern.search(prose) else "absent" for tag, pattern in WRITING_CUES.items()},
        "age": "0-1h"
        if age < 1
        else "1-2h"
        if age < 2
        else "2-4h"
        if age < 4
        else "4-8h",
        "utc_hour": ("00-06", "06-12", "12-18", "18-24")[
            datetime.fromtimestamp(note.at / 1000, UTC).hour // 6
        ],
        "urls": "one" if len(note.sources) == 1 else "multiple",
        "year": "present" if YEAR.search(LINK.sub(" ", note.summary)) else "absent",
        "length": "under100"
        if note.length < 100
        else "100-179"
        if note.length < 180
        else "180plus",
    }


def counts(rows):
    n = len(rows)
    known = sum(r["y"] is not None for r in rows)
    crh = sum(r["y"] is True for r in rows)
    return {
        "notes": n,
        "known": known,
        "crh": crh,
        "fraction_known": crh / known if known else None,
        "missing": n - known,
        "all_note_bounds": [crh / n, (crh + n - known) / n] if n else None,
    }


def compare(rows, feature, a, b):
    # Match weights to the smaller known group in each common stratum.
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r[feature] in (a, b) and r["y"] is not None:
            stratum = (
                r["writer"],
                r["lang"],
                r["week"],
                None if feature == "age" else r["age"],
            )
            grouped[stratum][r[feature]].append(r["y"])
    weight = 0
    rates = {a: 0.0, b: 0.0}
    strata = 0
    for arms in grouped.values():
        w = min(len(arms[a]), len(arms[b]))
        if w:
            strata += 1
            weight += w
            for k in rates:
                rates[k] += w * sum(arms[k]) / len(arms[k])
    return {
        "raw": {k: counts([r for r in rows if r[feature] == k]) for k in (a, b)},
        "common_strata": strata,
        "overlap_weight_per_side": weight,
        "standardized_known_rates": {
            k: v / weight if weight else None for k, v in rates.items()
        },
    }


def same_post(rows):
    """Select the closest eligible pair per original and comparison before inspecting outcomes."""
    by_post = defaultdict(list)
    for row in rows:
        by_post[row["post"]].append(row)
    pairs = defaultdict(list)
    for group in by_post.values():
        closest = {}
        for a, b in combinations(group, 2):
            gap = abs(a["at"] - b["at"])
            if (
                gap > HOUR
                or a["writer"] == b["writer"]
                or a["lang"] != b["lang"]
                or a["lang"] == "unknown"
            ):
                continue
            shared = a["sources"] & b["sources"]
            if not shared:
                continue
            common = a["sources"] == b["sources"]
            options = []
            if a["lang"] == "en":
                for tag in WRITING_CUES:
                    cue = "cue_" + tag
                    if tag in a["tags"] and tag in b["tags"] and a[cue] != b[cue]:
                        options.append((cue + "_shared_source", a[cue] == "present"))
            if a["urls"] != b["urls"]:
                options.append(("multiple_urls_shared_source", a["urls"] == "multiple"))
            if common and a["year"] != b["year"]:
                options.append(("explicit_year_same_urls", a["year"] == "present"))
                if "outdated" in a["tags"] and "outdated" in b["tags"]:
                    options.append(
                        (
                            "explicit_year_same_urls_both_outdated",
                            a["year"] == "present",
                        )
                    )
            if common and abs(a["characters"] - b["characters"]) >= 20:
                options.append(
                    ("longer_by_20_same_urls", a["characters"] > b["characters"])
                )
            if common and gap >= 10 * 60_000:
                options.append(("earlier_by_10_to_60min_same_urls", a["at"] < b["at"]))
            for key, choose_a in options:
                order = (gap, *sorted((a["id"], b["id"])))
                if key not in closest or order < closest[key][0]:
                    closest[key] = (order, a if choose_a else b, b if choose_a else a)
        for key, (_, a, b) in closest.items():
            pairs[key].append((a, b))

    def paired_counts(selected):
        c = Counter()
        for a, b in selected:
            c["pairs"] += 1
            if a["y"] is None or b["y"] is None:
                c["missing_one_or_both"] += 1
            else:
                c["both_known"] += 1
                c["first_choice_crh"] += a["y"]
                c["alternative_crh"] += b["y"]
                c["only_first_choice_crh"] += a["y"] and not b["y"]
                c["only_alternative_crh"] += b["y"] and not a["y"]
        return c

    results = {}
    by_id = {r["id"]: r for r in rows}
    for key, selected in pairs.items():
        blocks = author_blocks(
            [(a["note"], b["note"]) for a, b in selected], "writing-patterns-v1/" + key
        )
        balanced = [
            (by_id[a.note], by_id[b.note]) for block in blocks for a, b in block
        ]
        results[key] = {
            "overall": paired_counts(selected),
            "writer_balanced": paired_counts(balanced),
        }
    return results


def cohort(rows):
    groups = {"same_post": same_post(rows)}
    for key in ("age", "utc_hour", "urls", "year", "length"):
        groups[key] = {
            v: counts([r for r in rows if r[key] == v])
            for v in sorted({r[key] for r in rows})
        }
    groups["comparisons_by_tag_age"] = {
        tag: {
            band: counts([r for r in rows if tag in r["tags"] and r["age"] == band])
            for band in ("0-1h", "1-2h", "2-4h", "4-8h")
        }
        for tag in TAGS
    }
    groups["tags"] = {k: counts([r for r in rows if k in r["tags"]]) for k in TAGS}
    groups["comparisons"] = {
        "first_vs_last_age_band": compare(rows, "age", "0-1h", "4-8h"),
        "two_to_four_vs_first_hour": compare(rows, "age", "2-4h", "0-1h"),
        "multiple_vs_one_url": compare(rows, "urls", "multiple", "one"),
        "long_vs_short": compare(rows, "length", "180plus", "under100"),
        "utc_12_18_vs_00_06": compare(rows, "utc_hour", "12-18", "00-06"),
        "utc_18_24_vs_06_12": compare(rows, "utc_hour", "18-24", "06-12"),
    }
    groups["by_tag"] = {}
    for tag in TAGS:
        within = [r for r in rows if tag in r["tags"]]
        groups["by_tag"][tag] = {
            "with_vs_without_year": compare(within, "year", "present", "absent"),
            "multiple_vs_one_url": compare(within, "urls", "multiple", "one"),
            "first_vs_last_age_band": compare(within, "age", "0-1h", "4-8h"),
        }
    groups["english_writing_cues_by_tag"] = {
        tag: compare([r for r in rows if r["lang"] == "en" and tag in r["tags"]], "cue_" + tag, "present", "absent")
        for tag in WRITING_CUES
    }
    return groups


def run(root, snapshot):
    end = datetime.combine(snapshot - timedelta(days=7), datetime.min.time(), UTC)
    stop = int(end.timestamp() * 1000)
    start = stop - 4 * 168 * HOUR
    writers = enrolled_writers(sorted((root / "userEnrollment").glob("*.zip")))
    tags = {}

    def originals():
        for row in tables(
            sorted((root / "notes").glob("*.zip")), FIELDS | set(TAGS.values())
        ):
            if (
                row["noteAuthorParticipantId"] in writers
                and start <= int(row["createdAtMillis"]) < stop
            ):
                tags[row["noteId"]] = [k for k, col in TAGS.items() if row[col] == "1"]
                yield row

    notes, _, _ = read_notes(originals(), (), start, stop, include_missing=True)
    history = archived_transitions(
        statuses(sorted((root / "noteStatusHistory").glob("*.zip"))),
        {n.note: n.at for n in notes},
    )
    engine = detector()
    rows = []
    for n in notes:
        outcome, hour = history.get(n.note, ("unknown", None))
        y = None if outcome == "unknown" else outcome == "CRH" and hour <= 72
        rows.append(
            {
                **features(n),
                "tags": tags[n.note],
                "lang": language(n.summary, engine) or "unknown",
                "week": (n.at - start) // (168 * HOUR),
                "writer": n.writer,
                "sources": set(n.sources),
                "post": n.post,
                "id": n.note,
                "note": n,
                "at": n.at,
                "characters": n.length,
                "y": y,
            }
        )
    return {
        "snapshot": snapshot.isoformat(),
        "interval_utc": [
            datetime.fromtimestamp(start / 1000, UTC).isoformat(),
            end.isoformat(),
        ],
        "all": cohort(rows),
        "first_two_weeks": cohort([r for r in rows if r["week"] < 2]),
        "last_two_weeks": cohort([r for r in rows if r["week"] >= 2]),
        "total": counts(rows),
        "english_cue_definitions": {tag: pattern.pattern for tag, pattern in WRITING_CUES.items()},
        "method": "Source-linked misleading-post Notes from snapshot apiEarnedIn writers, written within eight hours of the original. Endpoint is first decisive status CRH by 72 hours. Tags are selected by writers and may overlap. English cue comparisons use detected English only, with URL text removed. They measure phrase presence, including quotations and negations. A year is an explicit 19xx or 20xx numeral outside URLs. Length is normalized prose characters excluding URLs. Matched rates use common writer, inferred Note language and week, and original age band for non-age comparisons. Missing status is excluded from matched rates and bounded in raw results. UTC bins use Note creation. Post exposure, topic and reader local time are unavailable. Observational comparisons measure associations.",
    }


def reflection(study):
    result = {}
    for period in ("first_two_weeks", "last_two_weeks"):
        group = study[period]
        year = group["by_tag"]["outdated"]["with_vs_without_year"]
        result[period] = {
            "outdated_explicit_year": {
                k: year[k]
                for k in ("raw", "standardized_known_rates", "overlap_weight_per_side")
            },
            "one_vs_multiple_urls_same_post": group["same_post"].get(
                "multiple_urls_shared_source", {}
            ),
            "clock_time_matched": {
                k: v["standardized_known_rates"]
                for k, v in group["comparisons"].items()
                if k.startswith("utc_")
            },
            "original_age": group["age"],
            "english_writing_cues_by_tag": group.get("english_writing_cues_by_tag", {}),
            "english_cues_same_post_shared_source": {
                tag: group["same_post"].get("cue_" + tag + "_shared_source", {}) for tag in WRITING_CUES
            },
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--snapshot", required=True, type=date.fromisoformat)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    study = run(args.root, args.snapshot)
    study["rsi_evidence"] = reflection(study)
    args.output.write_text(json.dumps(study, indent=2) + "\n")

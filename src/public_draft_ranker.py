"""Fit a wording and citation comparator on earlier public notes and test it on later posts."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

from public_length_pairs import LINK, extract, read_notes
from quality import rate
from rating_lag import enrolled_writers, statuses, tables
from source_history import HOUR, periods
from writer_crossover import author_blocks

FEATURES = (
    "prose_characters",
    "ending_punctuation_groups",
    "digit_groups",
    "has_quotation",
    "distinct_urls",
    "distinct_hosts",
    "citation_before_more_prose",
    "nonempty_prose_lines",
)
SCHEMA = "public-draft-structure-v1"


def prose(note):
    return " ".join(LINK.sub(" ", note.summary).split())


def features(summary, sources):
    text = " ".join(LINK.sub(" ", summary).split())
    first = LINK.search(summary)
    later_text = LINK.sub(" ", summary[first.end() :]).strip() if first else ""
    hosts = {
        (urlsplit(url).hostname or "").lower().removeprefix("www.") for url in sources
    }
    return (
        math.log1p(len(text)),
        math.log1p(
            len(re.findall(r"[.!?。！？]+", re.sub(r"(?<=\d)\.(?=\d)", "", text)))
        ),
        math.log1p(len(re.findall(r"\d+", text))),
        int(bool(re.search('[“”"«»「」]', text))),
        math.log1p(len(sources)),
        math.log1p(len(hosts)),
        int(len(later_text) >= 15),
        math.log1p(
            sum(bool(LINK.sub("", line).strip()) for line in summary.splitlines())
        ),
    )


def select_pairs(rows, *, different_text=True, minimum_gap_ms=0):
    by_post = defaultdict(list)
    for note in rows:
        by_post[note.post].append(note)
    selected = []
    for notes in by_post.values():
        candidates = (
            (a, b)
            for a, b in combinations(sorted(notes, key=lambda n: (n.at, n.note)), 2)
            if a.writer != b.writer
            and minimum_gap_ms <= b.at - a.at <= HOUR
            and (not different_text or a.summary != b.summary)
        )
        closest = min(
            candidates,
            key=lambda pair: (pair[1].at - pair[0].at, pair[0].note, pair[1].note),
            default=None,
        )
        if closest:
            selected.append(closest)
    return selected


def difference(a, b):
    return [
        x - y
        for x, y in zip(
            features(a.summary, a.sources), features(b.summary, b.sources), strict=True
        )
    ]


def score(summary, sources, coefficients):
    return sum(
        v * w for v, w in zip(features(summary, sources), coefficients, strict=True)
    )


def model_id(weights, cutoff):
    body = json.dumps([SCHEMA, FEATURES, weights, cutoff], allow_nan=False)
    return sha256(body.encode()).hexdigest()[:16]


@lru_cache(maxsize=4)
def load_shadow(report_path):
    try:
        report = json.loads(report_path.read_text())
        if report["feature_schema"] != SCHEMA:
            return None
        weights = tuple(report["coefficients"][f] for f in FEATURES)
        cutoff = report["training_note_median_score"]
        if not all(
            type(v) in (int, float) and math.isfinite(v) for v in (*weights, cutoff)
        ):
            return None
        ident = model_id(weights, cutoff)
        if ident == report["model_id"]:
            return ident, weights, cutoff
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        pass
    return None


def shadow_prediction(report_path, summary):
    model = load_shadow(report_path)
    if model is None:
        return None
    length, sources = extract(summary)
    if not length or not sources:
        return None
    ident, weights, cutoff = model
    value = score(summary, sources, weights)
    return {"model_id": ident, "value": value, "above_training_median": value > cutoff}


def fit(pairs):
    # Each post has one pair. Orient the feature differences toward the observed winner.
    examples = [
        difference(a, b) if a.helpful else difference(b, a)
        for a, b in pairs
        if a.helpful != b.helpful
    ]
    if not examples:
        raise ValueError("At least one outcome-discordant training pair is needed")
    scale = [
        max(0.1, math.sqrt(sum(row[i] ** 2 for row in examples) / len(examples)))
        for i in range(len(FEATURES))
    ]
    normalized = [[v / s for v, s in zip(row, scale, strict=True)] for row in examples]
    w = [0.0] * len(FEATURES)
    for _ in range(160):
        gradient = [0.0] * len(w)
        for row in normalized:
            margin = sum(a * b for a, b in zip(row, w, strict=True))
            miss = 1 / (1 + math.exp(max(-30.0, min(30.0, margin))))
            for i, v in enumerate(row):
                gradient[i] += v * miss
        w = [
            v + 0.2 * (g / len(normalized) - 0.1 * v)
            for v, g in zip(w, gradient, strict=True)
        ]
    return [v / s for v, s in zip(w, scale, strict=True)]


def evaluate(pairs, coefficients):
    counts = Counter()
    for a, b in pairs:
        delta = sum(v * w for v, w in zip(difference(a, b), coefficients, strict=True))
        selection = (
            "tie" if abs(delta) < 1e-9 else ("earlier" if delta > 0 else "later")
        )
        counts["posts"] += 1
        counts["earlier_crh"] += a.helpful
        counts["later_crh"] += b.helpful
        counts["both_crh"] += a.helpful and b.helpful
        if a.helpful != b.helpful:
            counts["discordant"] += 1
            counts["selected_" + selection] += 1
            if selection != "tie":
                counts["correct_" + selection] += int(
                    a.helpful if selection == "earlier" else b.helpful
                )
    correct = counts["correct_earlier"] + counts["correct_later"]
    informative = counts["discordant"] - counts["selected_tie"]
    accuracy = rate([1] * correct + [0] * (informative - correct))
    return {
        "posts": counts["posts"],
        "discordant": counts["discordant"],
        "both_crh": counts["both_crh"],
        "earlier_note_crh": counts["earlier_crh"],
        "later_note_crh": counts["later_crh"],
        "expected_selected_crh_with_random_ties": counts["both_crh"]
        + correct
        + 0.5 * counts["selected_tie"],
        "expected_crh_uniform_choice": (counts["earlier_crh"] + counts["later_crh"])
        / 2,
        "score_ties_among_discordant": counts["selected_tie"],
        "accuracy_among_nontied_discordant": {
            "pairs": informative,
            "correct": correct,
            "fraction": accuracy["rate"],
            "wilson95": accuracy["wilson95"],
        },
        "by_selected_order": {
            s: {"posts": counts["selected_" + s], "correct": counts["correct_" + s]}
            for s in ("earlier", "later")
        },
    }


def writer_baseline(history, pairs, coefficients):
    # Compare rankings only. Author identity is unavailable as a distinguishing feature
    # for two drafts from our single writer and is never used in its shadow prediction.
    totals = Counter(n.writer for n in history)
    wins = Counter(n.writer for n in history if n.helpful)
    counts = Counter()
    for a, b in pairs:
        if min(totals[a.writer], totals[b.writer]) < 20:
            continue
        counts["posts"] += 1
        if a.helpful == b.helpful:
            continue
        counts["discordant"] += 1
        author_delta = (wins[a.writer] + 1) * (totals[b.writer] + 2) - (
            wins[b.writer] + 1
        ) * (totals[a.writer] + 2)
        structure_delta = sum(
            v * w for v, w in zip(difference(a, b), coefficients, strict=True)
        )
        if not author_delta or abs(structure_delta) < 1e-9:
            counts["at_least_one_ranking_tied"] += 1
            continue
        author_correct = (author_delta > 0) == a.helpful
        structure_correct = (structure_delta > 0) == a.helpful
        counts["both_ranked"] += 1
        counts["history_correct"] += author_correct
        counts["structure_correct"] += structure_correct
        if author_correct != structure_correct:
            counts["disagreements"] += 1
            counts["structure_correct_on_disagreements"] += structure_correct
    return {
        "method": "Post-hoc sensitivity comparison. For both authors require at least 20 earlier eligible notes. Order authors by (training CRH + 1)/(training notes + 2). Compare both orders only on held-out pairs with discordant outcomes and two non-tied predictions.",
        "counts": {
            key: counts[key]
            for key in (
                "posts",
                "discordant",
                "at_least_one_ranking_tied",
                "both_ranked",
                "history_correct",
                "structure_correct",
                "disagreements",
                "structure_correct_on_disagreements",
            )
        },
    }


def balanced_ranking(pairs, coefficients):
    ranked = []
    for a, b in pairs:
        delta = score(a.summary, a.sources, coefficients) - score(
            b.summary, b.sources, coefficients
        )
        if abs(delta) >= 1e-9:
            ranked.append((a, b) if delta > 0 else (b, a))
    blocks = list(author_blocks(ranked, "public-ranker-crossover-v1"))
    balanced = [pair for block in blocks for pair in block]
    higher = sum(a.helpful for a, b in balanced)
    lower = sum(b.helpful for a, b in balanced)
    return {
        "candidate_posts": len(pairs),
        "score_ties": len(pairs) - len(ranked),
        "matched_posts": len(balanced),
        "unmatched_ranked_posts": len(ranked) - len(balanced),
        "author_pairs": len({(x[0].writer, y[0].writer) for x, y in blocks}),
        "higher_scored_crh": higher,
        "lower_scored_crh": lower,
        "only_higher_crh": sum(a.helpful and not b.helpful for a, b in balanced),
        "only_lower_crh": sum(b.helpful and not a.helpful for a, b in balanced),
    }


def compare(rows, bounds):
    start, train_stop, split, stop = bounds
    history = [n for n in rows if start <= n.at < train_stop]
    old_posts = {n.post for n in history}
    old_texts = {prose(n).casefold() for n in history}
    old_writers = {n.writer for n in history}
    validation = [
        n
        for n in rows
        if split <= n.at < stop
        and n.post not in old_posts
        and prose(n).casefold() not in old_texts
    ]
    train = select_pairs(history)
    holdout = select_pairs(validation)
    coef = fit(train)
    cutoff = median(score(n.summary, n.sources, coef) for n in history)
    midpoint = (split + stop) // 2
    digest = sha256("\n".join(sorted(a.post for a, b in train)).encode()).hexdigest()
    return {
        "cohort_bounds_ms": bounds,
        "training_note_count": len(history),
        "training_pairs": len(train),
        "training_outcome_discordant": sum(a.helpful != b.helpful for a, b in train),
        "training_post_set_sha256": digest,
        "holdout_note_count": len(validation),
        "coefficients": dict(zip(FEATURES, coef, strict=True)),
        "feature_schema": SCHEMA,
        "model_id": model_id(coef, cutoff),
        "training_note_median_score": cutoff,
        "holdout": {
            **evaluate(holdout, coef),
            "writer_history_sensitivity": writer_baseline(history, holdout, coef),
            "author_balanced_score": {
                "method": "Match two held-out posts by the same two writers where the higher-scored author reverses. Match without replacement by post hash before reading outcomes. Repeat the matching within each subset.",
                "all": balanced_ranking(holdout, coef),
                "same_url_set": balanced_ranking(
                    [(a, b) for a, b in holdout if set(a.sources) == set(b.sources)],
                    coef,
                ),
                "first_two_weeks": balanced_ranking(
                    [(a, b) for a, b in holdout if a.at < midpoint], coef
                ),
                "last_two_weeks": balanced_ranking(
                    [(a, b) for a, b in holdout if a.at >= midpoint], coef
                ),
            },
        },
        "first_two_weeks": evaluate(
            [(a, b) for a, b in holdout if a.at < midpoint], coef
        ),
        "last_two_weeks": evaluate(
            [(a, b) for a, b in holdout if a.at >= midpoint], coef
        ),
        "within_five_minutes": evaluate(
            [(a, b) for a, b in holdout if b.at - a.at <= 5 * 60_000], coef
        ),
        "shared_url": evaluate(
            [(a, b) for a, b in holdout if set(a.sources) & set(b.sources)], coef
        ),
        "same_url_set": evaluate(
            [(a, b) for a, b in holdout if set(a.sources) == set(b.sources)], coef
        ),
        "at_least_one_unseen_writer": evaluate(
            [
                (a, b)
                for a, b in holdout
                if a.writer not in old_writers or b.writer not in old_writers
            ],
            coef,
        ),
        "endpoint": "First non-NMR status is CRH within 72 hours. One closest-in-time pair of different API writers on each post, posted within one hour of one another and under eight hours after the post.",
        "limits": "The paired score orders two drafts. Topics are matched. Author, wording, evidence, exposure and posting order can differ. Training precedes validation by 72 hours. Earlier posts and repeated training prose are excluded from validation. No public submissions or policy changes are made by this analysis.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=date.fromisoformat, required=True)
    for key in ("notes", "status", "enrollment"):
        parser.add_argument("--" + key, type=Path, nargs="+", required=True)
    args = parser.parse_args()
    bounds = periods(args.snapshot)
    writers = enrolled_writers(args.enrollment)
    rows, missing, invalid = read_notes(
        tables(
            args.notes,
            {
                "noteId",
                "tweetId",
                "summary",
                "classification",
                "createdAtMillis",
                "noteAuthorParticipantId",
            },
        ),
        statuses(args.status),
        bounds[0],
        bounds[-1],
    )
    report = compare([n for n in rows if n.writer in writers], bounds)
    report.update(
        snapshot=args.snapshot.isoformat(),
        eligible_all_writer_notes_without_status=missing,
        all_writer_status_rows_with_invalid_first_crh_time=invalid,
    )
    print(json.dumps(report, indent=2))

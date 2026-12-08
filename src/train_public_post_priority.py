"""Fit a pre-draft priority rule on older API writers and evaluate later, disjoint posts."""

import argparse
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode

import requests

from cnapi.xurl_util import check_xurl_ready, run_xurl
from public_length_pairs import LINK, read_notes
from public_post_priority import PRIORITY_RULE, original_input, triage
from public_priority_ties import compare as compare_ties
from rating_lag import enrolled_writers, statuses, tables
from source_history import periods

FEATURES = (
    "attachment",
    "quote_post",
    "reply",
    "number",
    "quotation",
    "question",
    "record_terms",
    "media_provenance_terms",
    "short_text",
)
RECORD = re.compile(
    r"\b(report|study|data|court|law|bill|ruling|official|announced|según|informe|loi|étude)\b"
    r"|調査|判決|発表|报告|公布|法院|統計",
    re.IGNORECASE,
)
PROVENANCE = re.compile(
    r"\b(photo|video|footage|image|clip|depicts|pictured|foto|vídeo|vidéo|imagen)\b"
    r"|映像|写真|画像|画像生成|影片|照片|视频",
    re.IGNORECASE,
)


def features(text, attachment, quoted, reply):
    prose = LINK.sub(" ", text).strip()
    return tuple(
        map(
            int,
            (
                attachment,
                quoted,
                reply,
                bool(re.search(r"\d", prose)),
                any(mark in prose for mark in '"“”«»「」'),
                any(mark in prose for mark in "?？"),
                bool(RECORD.search(prose)),
                bool(PROVENANCE.search(prose)),
                len(prose) < 45,
            ),
        )
    )


def score(values, weights):
    return sum(x * w for x, w in zip(values, weights, strict=True))


def sample(rows, bounds, limit):
    first = {}
    for r in rows:
        if r.post not in first or (r.at, r.note) < (
            first[r.post].at,
            first[r.post].note,
        ):
            first[r.post] = r
    groups = []
    for start, end in (bounds[:2], bounds[2:]):
        eligible = [r for r in first.values() if start <= r.at < end]
        ordered = sorted(
            eligible,
            key=lambda r: sha256(("post-priority-v1/" + r.post).encode()).digest(),
        )
        groups.append(ordered[:limit])
    return groups


def archive_sample(note_paths, status_paths, enrollment_paths, bounds, limit):
    writers = enrolled_writers(enrollment_paths)
    fields = {
        "classification",
        "noteId",
        "tweetId",
        "createdAtMillis",
        "noteAuthorParticipantId",
        "summary",
    }
    notes = (
        r for r in tables(note_paths, fields) if r["noteAuthorParticipantId"] in writers
    )
    rows, _, _ = read_notes(
        notes, statuses(status_paths), bounds[0], bounds[-1], include_missing=True
    )
    return sample(rows, bounds, limit)


def original_inputs(
    ids,
    *,
    include_reference_ids=False,
    include_quote_text=False,
    include_language=False,
):
    inputs = {}
    for offset in range(0, len(ids), 100):
        batch = ids[offset : offset + 100]
        params = {
            "ids": ",".join(batch),
            "tweet.fields": "attachments,referenced_tweets,note_tweet,edit_history_tweet_ids,withheld",
        }
        if include_language:
            params["tweet.fields"] += ",lang"
        if include_quote_text:
            params["expansions"] = "referenced_tweets.id"
        query = urlencode(params)
        page = run_xurl(["xurl", "/2/tweets?" + query])
        if not (page.get("data") or page.get("errors")):
            raise ValueError("Unexpected response to X post lookup")
        parents = {r["id"]: r for r in (page.get("includes") or {}).get("tweets", [])}
        for post in page.get("data", []):
            pid = post["id"]
            if pid not in batch or pid in inputs:
                raise ValueError("Unexpected or duplicate post in X response")
            if post.get("withheld") or post.get("edit_history_tweet_ids") != [pid]:
                continue
            text = (post.get("note_tweet") or {}).get("text") or post.get("text")
            if not text:
                continue
            refs = {r["type"] for r in post.get("referenced_tweets", [])}
            inputs[pid] = original_input(
                text,
                bool((post.get("attachments") or {}).get("media_keys")),
                "quoted" in refs,
                "replied_to" in refs,
            )
            if include_language:
                inputs[pid]["x_language"] = post.get("lang")
            if include_quote_text and "quoted" in refs:
                quotes = [
                    r["id"] for r in post["referenced_tweets"] if r["type"] == "quoted"
                ]
                parent = parents.get(quotes[0]) if len(quotes) == 1 else None
                if (
                    parent
                    and int(parent["id"]) < int(pid)
                    and not parent.get("withheld")
                    and parent.get("edit_history_tweet_ids") == [parent["id"]]
                ):
                    quote = (parent.get("note_tweet") or {}).get("text") or parent.get(
                        "text"
                    )
                    if quote:
                        inputs[pid]["quoted_post_text"] = quote[:3000]
            if include_reference_ids:
                inputs[pid]["reference_ids"] = [
                    ref["id"] for ref in post.get("referenced_tweets", [])
                ]
    return inputs


def fit(rows):
    if {y for _, y in rows} != {False, True}:
        raise ValueError("Need both historical outcomes to fit priority weights")
    # Ridge logistic regression. The bias captures the historical base rate and drops out of ranking.
    bias = 0.0
    weights = [0.0] * len(FEATURES)
    for _ in range(180):
        grad = [0.0] * len(weights)
        total = 0.0
        for x, y in rows:
            error = y - 1 / (1 + math.exp(-bias - score(x, weights)))
            total += error
            for j, val in enumerate(x):
                grad[j] += val * error
        bias += 0.5 * total / len(rows)
        weights = [
            w + 0.5 * (g / len(rows) - 0.02 * w)
            for w, g in zip(weights, grad, strict=True)
        ]
    return [round(w, 6) for w in weights]


def compare_pairs(rows, vectors, weights):
    # Pair consecutive observed posts by original creation (snowflake), keeping train/test disjoint.
    ordered = sorted(
        (r for r in rows if r.post in vectors and r.helpful is not None),
        key=lambda r: int(r.post),
    )
    counts = Counter()
    for first, second in zip(ordered[::2], ordered[1::2]):
        a, b = (score(vectors[r.post], weights) for r in (first, second))
        pick = second if b > a else first
        counts.update(
            pairs=1,
            first_crh=int(first.helpful),
            ranked_crh=int(pick.helpful),
            changed=int(b > a),
            ranked_only=int(pick.helpful and not first.helpful),
            first_only=int(first.helpful and not pick.helpful),
            ties=int(a == b),
        )
    return dict(counts)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=date.fromisoformat, required=True)
    for name in ("notes", "status", "enrollment"):
        cli.add_argument("--" + name, type=Path, nargs="+", required=True)
    cli.add_argument("--per-period", type=int, default=600)
    cli.add_argument(
        "--semantic-model",
        help="Evaluate the frozen semantic rule on additional held-out posts",
    )
    cli.add_argument("--semantic-posts", type=int, default=200)
    cli.add_argument(
        "--compare-ties",
        action="store_true",
        help="Check a two-order tie-breaker on unseen posts from each date range",
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.per_period < 2 or args.semantic_posts < 2:
        cli.error("Need at least two posts per period")
    if args.compare_ties and not args.semantic_model:
        cli.error("--compare-ties requires --semantic-model")
    if issue := check_xurl_ready():
        cli.error(issue)
    bounds = periods(args.snapshot)
    count = args.per_period + (args.semantic_posts if args.semantic_model else 0)
    groups = archive_sample(args.notes, args.status, args.enrollment, bounds, count)
    if args.compare_ties:
        result = {
            "rule": PRIORITY_RULE,
            "model": args.semantic_model,
            "release": args.snapshot.isoformat(),
            "offset_in_each_period": args.per_period,
            "period_bounds_ms": bounds,
            "groups": {},
            "endpoint": "First non-NMR of the earliest eligible sourced API Note per post was CRH by 72 hours.",
            "method": "Choose one post per pair. Freeze pairs by original post creation before scoring or inspecting ratings. Switch a tied pair only on agreement in both presentation orders.",
            "limits": "Other API writers previously selected these posts. Original text is available only for accessible unedited versions. The measured historical outcome is conditional on someone having written a Note.",
        }
        for name, group in zip(("earlier", "later"), groups, strict=True):
            selected = group[args.per_period :]
            result["groups"][name] = compare_ties(
                selected,
                original_inputs([r.post for r in selected]),
                args.semantic_model,
            )
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["groups"]))
        return
    train, holdout = (group[: args.per_period] for group in groups)
    if args.semantic_model:
        extra = groups[1][args.per_period :]
        inputs = original_inputs([r.post for r in extra])
        ids = [r.post for r in extra if r.post in inputs]

        def assess_batch(batch):
            try:
                levels = triage([inputs[p] for p in batch], args.semantic_model)
            except (
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                requests.RequestException,
            ):
                return {}
            return {p: (v,) for p, v in zip(batch, levels, strict=True)}

        scores = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            for result in pool.map(
                assess_batch, [ids[i : i + 8] for i in range(0, len(ids), 8)]
            ):
                scores.update(result)
        data = {
            "release": args.snapshot.isoformat(),
            "model": args.semantic_model,
            "sample": len(extra),
            "sample_offset": args.per_period,
            "rule": PRIORITY_RULE,
            "readable": len(inputs),
            "scored": len(scores),
            "with_status": sum(
                r.post in scores and r.helpful is not None for r in extra
            ),
            "holdout": compare_pairs(extra, scores, [1]),
        }
        args.output.write_text(json.dumps(data, indent=2) + "\n")
        print(json.dumps(data))
        return
    inputs = original_inputs([r.post for r in train + holdout])
    vectors = {
        p: features(
            x["text"],
            x["has_original_media"],
            x["quotes_a_post"],
            x["replies_to_a_post"],
        )
        for p, x in inputs.items()
    }
    weights = fit(
        [
            (vectors[r.post], r.helpful)
            for r in train
            if r.post in vectors and r.helpful is not None
        ]
    )
    data = {
        "schema": "original-post-v1",
        "weights": dict(zip(FEATURES, weights, strict=True)),
        "snapshot_utc": args.snapshot.isoformat(),
        "split_ms": bounds,
        "endpoint": "First non-NMR of the earliest eligible sourced API note on a post was CRH by 72 hours.",
        "sample": {},
    }
    for name, group in (("training", train), ("holdout", holdout)):
        data["sample"][name] = {
            "sampled_posts": len(group),
            "original_features_available": sum(r.post in vectors for r in group),
            "missing_status_with_features": sum(
                r.post in vectors and r.helpful is None for r in group
            ),
            **compare_pairs(group, vectors, weights),
        }
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data["sample"]))


if __name__ == "__main__":
    main()

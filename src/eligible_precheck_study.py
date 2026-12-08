"""Compare X draft scores with archived reader outcomes on posts still eligible for evaluation."""

import argparse
import json
import math
import os
import sqlite3
import subprocess
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from hashlib import sha256
from itertools import product
from pathlib import Path
from urllib.parse import urlencode

from dotenv import load_dotenv

from cnapi.legacy_auth import INELIGIBLE_DETAIL, IneligibleEvaluationError
from cnapi.xurl_util import run_xurl
from compete import http_status
from iterate import claim_opinion_score
from public_length_pairs import extract, post_age_ms
from public_rating_landmarks import archived_transitions
from quality import rate
from rating_lag import statuses, tables
from source_history import HOUR

SEED = "eligible-archive-precheck-v1"


@dataclass(frozen=True)
class Example:
    post: str
    note: str
    at: int
    text: str
    urls: tuple
    outcome: str | None


def reader_labels(history, creation):
    transitions = archived_transitions(history, creation)
    return {
        n: None
        if label == "unknown"
        else ("early_" + label.lower() if hour is not None and hour <= 72 else "other")
        for n, (label, hour) in transitions.items()
    }


def cutoff_ms(day):
    return int(datetime.combine(day, time.min, UTC).timestamp() * 1000) - 120 * HOUR


def cohort(ids, notes, history, day):
    """Require a complete 72h plus a conservative 48h archive lag before choosing any class."""
    cutoff = cutoff_ms(day)
    matched = {}
    young = []
    totals = Counter()
    for row in notes:
        p, n = row["tweetId"], row["noteId"]
        if (
            p not in ids
            or row["classification"] != "MISINFORMED_OR_POTENTIALLY_MISLEADING"
        ):
            continue
        at = int(row["createdAtMillis"])
        size, urls = extract(row["summary"])
        if not (0 <= post_age_ms(p, at) < 8 * HOUR and size > 0 and urls):
            continue
        totals["timely_sourced_notes"] += 1
        if at > cutoff:
            totals["not_mature"] += 1
            young.append(Example(p, n, at, row["summary"], urls, "awaiting_release"))
            continue
        if n in matched:
            raise ValueError("Duplicate mature Note ID in archive")
        matched[n] = (p, n, at, row["summary"], urls)
    labels = reader_labels(history, {n: r[2] for n, r in matched.items()})
    rows = [Example(*source, labels.get(n)) for n, source in matched.items()]
    totals.update(
        mature_notes=len(rows),
        mature_posts=len({r.post for r in rows}),
        missing_history=len(matched.keys() - labels.keys()),
        unresolved_history=sum(v is None for v in labels.values()),
    )
    return rows, young, dict(totals)


def key(scope, identifier):
    return sha256(f"{SEED}/{scope}/{identifier}".encode()).digest()


def select(rows, per_class):
    posts = defaultdict(list)
    for row in rows:
        posts[row.post].append(row)
    by_class = defaultdict(list)
    pairs = []
    for group in posts.values():
        rep = min(group, key=lambda r: key("representative", r.note))
        by_class[rep.outcome].append(rep)
        good = [r for r in group if r.outcome == "early_crh"]
        other = [r for r in group if r.outcome in {"other", "early_crnh"}]
        near = [(g, b) for g, b in product(good, other) if abs(g.at - b.at) <= HOUR]
        if near:
            pairs.append(
                min(
                    near,
                    key=lambda pair: (
                        abs(pair[0].at - pair[1].at),
                        pair[0].note,
                        pair[1].note,
                    ),
                )
            )
    selected = {
        label: sorted(by_class[label], key=lambda r: key("stratum", r.post))[:per_class]
        for label in ("early_crh", "early_crnh", "other")
    }
    return (
        selected,
        sorted(pairs, key=lambda pair: key("pair", pair[0].post))[:per_class],
        {
            "representatives": {
                str(k) if k is not None else "unknown": len(v)
                for k, v in by_class.items()
            },
            "eligible_same_post_pairs": len(pairs),
        },
    )


def evaluate(rows, path, budget, day):
    scored = {}
    calls = 0
    stopped = None
    with closing(sqlite3.connect(path)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS evaluated(day TEXT,post TEXT,digest TEXT,
            score REAL,status TEXT NOT NULL,PRIMARY KEY(day,post,digest))""")
        ineligible = {
            p
            for (p,) in db.execute(
                "SELECT DISTINCT post FROM evaluated WHERE day=? AND status='post_ineligible'",
                (day,),
            )
        }
        for r in sorted(set(rows), key=lambda r: key("score", r.note)):
            ident = (day, r.post, sha256(r.text.encode()).hexdigest())
            result = db.execute(
                "SELECT score,status FROM evaluated WHERE day=? AND post=? AND digest=?",
                ident,
            ).fetchone()
            if result is None and r.post in ineligible:
                result = (None, "post_ineligible")
            if result is None and calls < budget and stopped is None:
                calls += 1
                try:
                    value = claim_opinion_score(r.post, r.text)
                    if type(value) not in (int, float) or not math.isfinite(value):
                        raise ValueError("Expected a finite score")
                    result = (value, "scored")
                except Exception as exc:  # noqa: BLE001 -- stop the benchmark on provider failures
                    if isinstance(exc, IneligibleEvaluationError) or (
                        isinstance(exc, subprocess.CalledProcessError)
                        and INELIGIBLE_DETAIL in str(exc.stdout)
                    ):
                        result = (None, "post_ineligible")
                        ineligible.add(r.post)
                    else:
                        code = http_status(exc)
                        result = (None, str(code) if code else type(exc).__name__)
                        stopped = result[1]
                if stopped is None:
                    with db:
                        db.execute(
                            "INSERT INTO evaluated VALUES(?,?,?,?,?)", (*ident, *result)
                        )
            scored[r.note] = result or (None, "unchecked")
    return scored, calls, stopped


def summarize(selected, pairs, scores):
    bands = {}
    for label, group in selected.items():
        checked = [scores[r.note][0] for r in group]
        available = [s for s in checked if s is not None]
        unknown = len(checked) - len(available)
        positives = sum(s > 0 for s in available)
        bands[label] = {
            "outcomes": dict(Counter(scores[r.note][1] for r in group)),
            "nonpositive": rate([None if s is None else int(s <= 0) for s in checked]),
            "positive": positives,
            "within_quarter_below_or_at_zero": sum(-0.25 <= s <= 0 for s in available),
            "between_minus_half_and_minus_quarter": sum(
                -0.5 <= s < -0.25 for s in available
            ),
            "below_minus_half": sum(s < -0.5 for s in available),
            "nonpositive_fraction_bounds": [
                (len(available) - positives) / len(checked),
                (len(available) - positives + unknown) / len(checked),
            ]
            if checked
            else None,
        }
    counts = Counter(
        selected=len(pairs),
        scored_both=0,
        crh_scored_higher=0,
        crh_scored_lower=0,
        tied=0,
    )
    for g, b in pairs:
        a, c = scores[g.note][0], scores[b.note][0]
        if a is None or c is None:
            continue
        counts.update(
            scored_both=1,
            crh_scored_higher=int(a > c),
            crh_scored_lower=int(a < c),
            tied=int(a == c),
            only_crh_positive=int(a > 0 >= c),
            only_other_positive=int(c > 0 >= a),
            both_positive=int(min(a, c) > 0),
            both_nonpositive=int(max(a, c) <= 0),
            identical_url_sets=int(g.urls == b.urls),
        )
    return {"by_reader_outcome": bands, "same_post_within_hour": dict(counts)}


def load_roster(path, pages):
    if path.is_file():
        return json.loads(path.read_text())
    roster = {"at": datetime.now(UTC).isoformat()}
    for mode in ("True", "False"):
        ids = {}
        token = None
        seen = set()
        for i in range(pages):
            params = {
                "test_mode": mode.lower(),
                "max_results": 100,
                "tweet.fields": "created_at",
            }
            if token:
                params["pagination_token"] = token
            page = run_xurl(
                [
                    "xurl",
                    "/2/notes/search/posts_eligible_for_notes?" + urlencode(params),
                ]
            )
            if page.get("errors") or (
                "data" not in page and page.get("meta", {}).get("result_count") != 0
            ):
                raise ValueError("Unusable eligibility page")
            ids.update({r["id"]: r["created_at"] for r in page.get("data", [])})
            token = (page.get("meta") or {}).get("next_token")
            if not token or token in seen:
                break
            seen.add(token)
        roster[mode] = {"ids": ids, "pages": i + 1, "more": bool(token)}
    roster["last_public_refresh_at"] = datetime.now(UTC).isoformat()
    with path.open("x") as f:
        json.dump(roster, f)
    return roster


def followup(frozen, day, notes, history):
    source = json.loads(frozen.read_text())
    if day < date.fromisoformat(source["snapshot"]):
        raise ValueError("Follow-up archive predates the sample")
    rows = {r["note"]: r for r in source["notes"]}
    if len(rows) != len(source["notes"]):
        raise ValueError("Duplicate Note ID in frozen cohort")
    exact = {}
    for n in notes:
        r = rows.get(n["noteId"])
        if (
            r
            and n["tweetId"] == r["post"]
            and int(n["createdAtMillis"]) == r["created_ms"]
            and sha256(n["summary"].encode()).hexdigest() == r["digest"]
        ):
            exact[r["note"]] = r["created_ms"]
    labels = reader_labels(history, exact)
    cells = defaultdict(Counter)
    for nid, r in rows.items():
        score = r["score"]
        band = (
            "score_unavailable"
            if score is None
            else ("positive" if score > 0 else "nonpositive")
        )
        cell = cells[band]
        cell["selected"] += 1
        if r["created_ms"] > cutoff_ms(day):
            cell["awaiting_maturity"] += 1
        elif nid not in exact:
            cell["missing_exact_note"] += 1
        else:
            cell[labels.get(nid) or "unknown_history"] += 1
    return {
        "cohort": frozen.name,
        "snapshot": day.isoformat(),
        "date_evaluated": source["date_evaluated"],
        "per_score_band": dict(cells),
        "selected": len(rows),
        "endpoint": "First decisive status by 72h on the same Note ID, original post and unchanged text.",
    }


def run(args):
    roster = load_roster(args.roster, args.pages)
    feed_keys = {"both": ("True", "False"), "test": ("True",), "public": ("False",)}[
        args.feed
    ]
    ids = {p for mode in feed_keys for p in roster[mode]["ids"]}
    fields = {"noteId", "tweetId", "summary", "classification", "createdAtMillis"}
    rows, young, coverage = cohort(
        ids, tables(args.notes, fields), statuses(args.status), args.snapshot
    )
    selected, pairs, counts = select(rows, args.per_class)
    seen_posts = {r.post for r in rows}
    young_rep = {}
    for r in sorted(young, key=lambda r: key("representative", r.note)):
        if r.post not in seen_posts:
            young_rep.setdefault(r.post, r)
    selected["awaiting_release"] = sorted(
        young_rep.values(), key=lambda r: key("stratum", r.post)
    )[: args.per_class]
    check = [r for group in selected.values() for r in group] + [
        r for pair in pairs for r in pair
    ]
    now = datetime.now(UTC)
    scores, calls, stopped = evaluate(
        check, args.cache, args.max_calls, now.date().isoformat()
    )
    pending = [
        {
            "post": r.post,
            "note": r.note,
            "created_ms": r.at,
            "digest": sha256(r.text.encode()).hexdigest(),
            "score": scores[r.note][0],
            "response": scores[r.note][1],
        }
        for r in selected["awaiting_release"]
    ]
    body = (
        json.dumps(
            {
                "snapshot": args.snapshot.isoformat(),
                "date_evaluated": now.date().isoformat(),
                "feed": args.feed,
                "roster": args.roster.name,
                "notes": pending,
            },
            indent=2,
        )
        + "\n"
    )
    frozen = args.cache.parent / (
        "eligible-precheck-cohort-" + sha256(body.encode()).hexdigest()[:16] + ".json"
    )
    if not frozen.exists():
        with frozen.open("x") as handle:
            handle.write(body)
    report = {
        "snapshot": args.snapshot.isoformat(),
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "roster_observed": {
            mode: {
                "pages": roster[mode]["pages"],
                "more": roster[mode]["more"],
                "posts": len(roster[mode]["ids"]),
            }
            for mode in ("True", "False")
        },
        "roster_first_checked": roster["at"],
        "roster_public_checked": roster.get("last_public_refresh_at", roster["at"]),
        "feed": args.feed,
        "frozen_followup": frozen.name,
        "unique_feed_posts": len(ids),
        "note_shards": len(args.notes),
        "status_shards": len(args.status),
        "new_calls": calls,
        "stopped_on": stopped,
        "seed": SEED,
        "per_class": args.per_class,
        "unique_selected_notes": len(scores),
        **coverage,
        **counts,
        **summarize(selected, pairs, scores),
        "endpoint": "First non-NMR status by 72 hours for sourced Notes written within eight hours of the original post. Only Notes at least 120 hours old at release midnight enter the comparison.",
        "method": "One hash-selected Note per post before stratifying by reader outcome. Separately select one discordant pair per post written within one hour. Score the archived body on the original post with the X evaluation endpoint.",
        "limits": "Retrospective scores on posts still returned by the API. Scoring eligibility is checked separately by X for each original post. Human and API writers can contribute. Outcome strata have different sampling fractions. CRH per team submission requires prospective team receipts.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--roster",
        type=Path,
        help="Reuse this eligibility roster or create one by reading the current X feeds",
    )
    inputs.add_argument(
        "--followup",
        type=Path,
        help="Join one frozen cohort to a later archive without calling X",
    )
    parser.add_argument("--feed", choices=("both", "test", "public"), default="both")
    parser.add_argument("--pages", type=int, default=16)
    for name in ("notes", "status"):
        parser.add_argument("--" + name, type=Path, nargs="+", required=True)
    parser.add_argument("--snapshot", type=date.fromisoformat, required=True)
    parser.add_argument("--per-class", type=int, default=32)
    parser.add_argument("--max-calls", type=int, default=128)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.per_class < 1
        or args.max_calls < 0
        or args.pages < 1
        or (args.roster and not args.cache)
    ):
        parser.error("Invalid sample size or call budget")
    os.umask(0o077)
    if not args.followup:
        load_dotenv()
    if args.followup:
        data = followup(
            args.followup,
            args.snapshot,
            tables(args.notes, {"noteId", "tweetId", "createdAtMillis", "summary"}),
            statuses(args.status),
        )
        args.output.write_text(json.dumps(data, indent=2) + "\n")
    else:
        data = run(args)
    print(json.dumps(data))

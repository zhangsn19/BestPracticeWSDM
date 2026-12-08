"""Estimate research-slot yield from qualification submissions and archived reader outcomes."""

import argparse
import json
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from dotenv import load_dotenv

from public_post_priority import crh_bounds
from public_priority_types import ERRORS, RULE, TYPES, classify
from public_type_shadow import load_fit
from quality import PUBLIC_AGE, rate
from research_plan import save_plan
from retry_yield import read_events
from train_public_post_priority import original_inputs


def claim_types(ids, db, model):
    db.execute("""CREATE TABLE IF NOT EXISTS tags(
        model TEXT, rule TEXT, post TEXT, tag TEXT NOT NULL, PRIMARY KEY(model,rule,post))""")
    tags = {
        p: t
        for p, t in db.execute(
            "SELECT post,tag FROM tags WHERE model=? AND rule=?", (model, RULE)
        )
        if p in ids
    }
    inputs = original_inputs(sorted(ids - tags.keys()))
    remaining = list(inputs)

    def label(batch):
        try:
            return list(
                zip(batch, classify([inputs[p] for p in batch], model), strict=True)
            )
        except ERRORS:
            return []

    with ThreadPoolExecutor(max_workers=3) as pool:
        for rows in pool.map(
            label, [remaining[i : i + 12] for i in range(0, len(remaining), 12)]
        ):
            with db:
                db.executemany(
                    "INSERT OR IGNORE INTO tags VALUES(?,?,?,?)",
                    [(model, RULE, p, t) for p, t in rows],
                )
    return {
        p: t
        for p, t in db.execute(
            "SELECT post,tag FROM tags WHERE model=? AND rule=?", (model, RULE)
        )
        if p in ids
    }


def read_cohorts(db, log):
    attempted = {
        str(r["post_id"])
        for r in read_events(log)
        if r.get("event") == "draft_attempt"
        and r.get("mode") == "test"
        and r.get("post_id")
    }
    # Read both phases and all public stages from one snapshot of the single writer.
    db.execute("BEGIN")
    now = time.time()
    test_stages = dict(
        db.execute("SELECT post,stage FROM submissions WHERE mode='test'")
    )
    training = {
        p: (
            None
            if test_stages.get(p) in {"ready", "sending"}
            else test_stages.get(p) == "confirmed"
        )
        for p in attempted
    }
    db.row_factory = sqlite3.Row
    public = [
        dict(row)
        for row in db.execute("""
        SELECT i.post,i.seen_at,i.created,a.drafted,s.stage,s.at AS submitted,q.rating
        FROM public_feed_impressions i JOIN (
            SELECT post,max(drafted) drafted FROM public_attempts GROUP BY post
        ) a USING(post)
        LEFT JOIN submissions s ON s.mode='public' AND s.post=i.post
        LEFT JOIN official_quality q ON q.mode='public' AND q.post=i.post
        ORDER BY i.seen_at,i.rowid""")
    ]
    overlap = set(training) & {r["post"] for r in public}
    for pid in overlap:
        del training[pid]
    return training, public, now, len(overlap)


def fit(training, tags, quality):
    cells = defaultdict(list)
    for post, label in training.items():
        if post in tags:
            cells[tags[post]].append(label)
    prior = rate([v for group in cells.values() for v in group])
    if prior["rate"] is None:
        raise ValueError("Need known qualification outcomes on readable original posts")
    scores = {}
    for tag in TYPES:
        cell = rate(cells[tag])
        submit = (cell["successful"] + 20 * prior["rate"]) / (cell["resolved"] + 20)
        scores[tag] = {
            "training": cell,
            "submission_score": submit,
            "external_crh_score": quality[tag],
            "slot_score": submit * quality[tag],
        }
    return prior, scores


def evaluate(public, tags, scores, pooled, now, end):
    fields = {
        "fifo": None,
        "reader_only": "external_crh_score",
        "two_stage": "slot_score",
    }
    arms = {arm: Counter() for arm in fields}
    paired_submissions = {arm: Counter() for arm in fields if arm != "fifo"}
    coverage = Counter(
        posts=len(public),
        classified=sum(r["post"] in tags for r in public),
        pairs=len(public) // 2,
        unpaired=len(public) % 2,
    )
    errors = []
    for r in public:
        tag = tags.get(r["post"])
        if (
            tag
            and r["drafted"] is not None
            and now >= min(end, r["created"] + 8 * 3600)
            and r["stage"] not in ("sending", "ready")
        ):
            submitted = r["stage"] == "confirmed"
            errors.append(
                (
                    (scores[tag]["submission_score"] - submitted) ** 2,
                    (pooled - submitted) ** 2,
                )
            )
    for a, b in zip(public[::2], public[1::2]):
        first, second = (tags.get(r["post"]) for r in (a, b))
        deadline = min(end, min(a["created"], b["created"]) + 8 * 3600)
        compare_at = max(b["seen_at"], a.get("judged") or 0, b.get("judged") or 0)
        if b["seen_at"] >= deadline:
            reason = "nonoverlapping_windows"
        elif compare_at >= deadline:
            reason = "late_forecasts"
        elif any(
            r["stage"] is not None
            and (r["submitted"] is None or r["submitted"] <= compare_at)
            for r in (a, b)
        ):
            reason = "earlier_submission_or_unknown_time"
        elif first is None or second is None:
            reason = "missing_original_or_type"
        else:
            reason = "comparable"
        coverage[reason] += 1
        pair_close = min(end, max(a["created"], b["created"]) + 8 * 3600)
        closed = now >= pair_close
        mature = now >= pair_close + PUBLIC_AGE + 12 * 3600
        for arm, field in fields.items():
            switched = bool(
                field
                and reason == "comparable"
                and scores[second][field] > scores[first][field]
            )
            r = b if switched else a
            confirmed = r["stage"] == "confirmed"
            unresolved = r["stage"] in ("ready", "sending")
            c = arms[arm]
            c.update(
                slots=1,
                switched=int(switched),
                attempted=int(r["drafted"] is not None),
                drafted=int(bool(r["drafted"])),
                confirmed=int(confirmed),
                mature_slots=int(mature),
                awaiting_maturity=int(not mature),
            )
            if mature:
                unknown = unresolved or (
                    confirmed and r["rating"] not in {"CRH", "NMR", "CRNH"}
                )
                c.update(
                    mature_crh=int(confirmed and r["rating"] == "CRH"),
                    mature_unknown=int(unknown),
                    mature_drafted=int(bool(r["drafted"])),
                    mature_confirmed=int(confirmed),
                    mature_drafted_crh=int(
                        bool(r["drafted"]) and confirmed and r["rating"] == "CRH"
                    ),
                    mature_drafted_unknown=int(bool(r["drafted"]) and unknown),
                    mature_confirmed_unknown=int(confirmed and unknown),
                )
            if (
                field
                and closed
                and not unresolved
                and a["stage"] not in ("ready", "sending")
            ):
                base = a["stage"] == "confirmed"
                paired_submissions[arm].update(
                    closed_known_pairs=1,
                    fifo_confirmed=int(base),
                    selected_confirmed=int(confirmed),
                    gains=int(confirmed and not base),
                    losses=int(base and not confirmed),
                )

    summaries = {}
    for arm, c in arms.items():
        summaries[arm] = dict(c)
        for unit, denom, good, unknown in (
            ("slot", "mature_slots", "mature_crh", "mature_unknown"),
            (
                "drafted_post",
                "mature_drafted",
                "mature_drafted_crh",
                "mature_drafted_unknown",
            ),
            (
                "confirmed_note",
                "mature_confirmed",
                "mature_crh",
                "mature_confirmed_unknown",
            ),
        ):
            summaries[arm]["crh_per_mature_" + unit + "_bounds"] = crh_bounds(
                c[good], c[unknown], c[denom]
            )
    return {
        "coverage": dict(coverage),
        "selections": summaries,
        "closed_submission_pairs": paired_submissions,
        "submission_brier": {
            "closed_classified_posts": len(errors),
            "qualification_by_type": sum(v[0] for v in errors) / len(errors)
            if errors
            else None,
            "constant_qualification_prior": sum(v[1] for v in errors) / len(errors)
            if errors
            else None,
        },
    }


def prospective(db, plan, start, end, now):
    """Follow untouched arrivals that received the matching original-post type forecast."""
    scores = plan["scores"]
    trained = set(plan["training_post_hashes"])
    groups = defaultdict(list)
    tags = {}
    excluded = Counter()
    cursor = db.execute(
        """
        SELECT t.post,t.tag,t.status,t.judged,i.seen_at,i.created,a.drafted,s.stage,s.at AS submitted,q.rating
        FROM public_type_shadow t JOIN public_feed_impressions i USING(post)
        LEFT JOIN (SELECT post,max(drafted) AS drafted FROM public_attempts GROUP BY post) a USING(post)
        LEFT JOIN submissions s ON s.mode='public' AND s.post=t.post
        LEFT JOIN official_quality q ON q.mode='public' AND q.post=t.post
        WHERE t.fit=? AND i.seen_at>=? ORDER BY i.seen_at,t.seq""",
        (plan["reader_fit"], plan["frozen_at"]),
    )
    names = [col[0] for col in cursor.description]
    for values in cursor:
        row = dict(zip(names, values, strict=True))
        if row["seen_at"] >= end:
            continue
        period = "before_scoring" if row["seen_at"] < start else "scoring_window"
        pid = row["post"]
        if sha256(pid.encode()).hexdigest() in trained:
            excluded[period] += 1
            continue
        if row["status"] == "scored" and row["judged"] is not None:
            tags[pid] = row["tag"]
        groups[period].append(row)
    return {
        "model": plan["model"],
        "frozen_at": plan["frozen_at"],
        "excluded_qualification_overlaps": dict(excluded),
        "periods": {
            period: evaluate(rows, tags, scores, plan["prior"], now, end)
            for period, rows in groups.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    parser.add_argument("--type-study", type=Path, required=True)
    parser.add_argument("--tag-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--freeze",
        type=Path,
        help="Create the one-time prospective fit for future arrivals.",
    )
    args = parser.parse_args()
    from compete import END

    load_dotenv()
    model = json.loads(args.type_study.read_text())["model"]
    fit_id, _, weights = load_fit(args.type_study, model)
    with closing(
        sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        training, public, now, overlap = read_cohorts(db, args.log)
    with closing(sqlite3.connect(args.tag_cache)) as cache:
        tags = claim_types(set(training) | {r["post"] for r in public}, cache, model)
    prior, scores = fit(training, tags, json.loads(weights))
    report = {
        "checked_at": datetime.fromtimestamp(now, UTC).isoformat(),
        "model": model,
        "reader_fit": fit_id,
        "training_attempted": len(training),
        "training_confirmed": sum(v is True for v in training.values()),
        "overlap_removed_from_training": overlap,
        "training_classified": prior,
        "scores": scores,
        "public": evaluate(public, tags, scores, prior["rate"], now, END),
        "method": "Shrink each claim type's qualification submission frequency toward the pooled frequency with 20 prior attempts. Multiply by the frozen external reader score. Replay one research slot per consecutive pair of formal attempts. Keep the earlier arrival for ties, missing originals, or pairs that could not compete.",
        "limits": "Originals are read retrospectively. Both posts received research and can receive later retries. The two-stage score combines different populations. It ranks candidates without estimating a calibrated team CRH probability. Mature team quality uses status observed at 72–84h.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.freeze:
        save_plan(
            args.freeze,
            {
                "frozen_at": time.time(),
                "model": model,
                "reader_fit": fit_id,
                "prior": prior["rate"],
                "scores": scores,
                "training_post_hashes": sorted(
                    sha256(p.encode()).hexdigest() for p in training
                ),
            },
        )


if __name__ == "__main__":
    main()
